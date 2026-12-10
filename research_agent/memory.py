
"""
长期记忆管理模块。

只保存用户明确表达、适合长期保留的信息。
文档内容不得作为记忆来源。

主要功能：
1. remember_explicit：验证并保存候选长期记忆
2. consolidate_memories：使用 LLM 判断重复记忆并进行合并
"""

import json
import re
from bisect import bisect_left
from uuid import uuid4

from sqlalchemy import select

from research_agent.models import Memory, MemoryProvenance

MIN_USEFUL_SCORE = 70
_SENSITIVE = re.compile(r"密码|密钥|身份证|住址|手机号|病史|我患|secret|api.?key|password", re.I)
_TEMPORARY = re.compile(
    r"本[轮次]|这[轮次回]|这一次|仅此一次|(?:本|这个|这段)(?:对话|会话)"
    r"|\b(?:this (?:time|task|turn|reply|answer|request|conversation|chat)"
    r"|for now|today|one[- ]off)\b",
    re.I,
)
_STANDING_PREFERENCE = re.compile(
    r"长期|一直|一律|以后|今后|每次|默认|通常|习惯|偏好|倾向|总是|始终|固定|记住"
    r"|\b(?:always|usually|prefer|by default|from now on|in future|remember)\b",
    re.I,
)
_CLAUSE_BREAK = re.compile(r"[，。！？；,!?;\n]|\.(?=\s|$)")


def _fingerprint(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def _has_durable_evidence(user_text: str, evidence: str) -> bool:
    # Check the surrounding clause as well as the exact quote so trimming the phrase
    # "this time" from the model's evidence cannot promote a temporary request.
    boundaries = [match.start() for match in _CLAUSE_BREAK.finditer(user_text)]
    for match in re.finditer(re.escape(evidence), user_text):
        left = bisect_left(boundaries, match.start())
        right = bisect_left(boundaries, match.end())
        start = boundaries[left - 1] + 1 if left else 0
        end = boundaries[right] if right < len(boundaries) else len(user_text)
        if not _TEMPORARY.search(user_text[start:end]):
            return True
    return False


def remember_explicit(sessions, user_id: str, user_text: str, items: list[dict]) -> int:
    """Persist scored candidates backed by explicit, durable user evidence."""
    saved = 0
    with sessions() as db:
        existing = db.execute(
            select(Memory, MemoryProvenance)
            .outerjoin(MemoryProvenance, Memory.id == MemoryProvenance.memory_id)
            .where(Memory.user_id == user_id)
        ).all()
        normalized = {_fingerprint(row.content) for row, _ in existing}
        evidence_keys = {
            (row.kind, _fingerprint(provenance.evidence))
            for row, provenance in existing if provenance
        }
        for item in items[:3]:
            kind, content, evidence = (item.get(key) for key in ("kind", "content", "evidence"))
            score = item.get("useful_score")
            if (
                item.get("scope") != "long_term"
                or type(score) is not int
                or not MIN_USEFUL_SCORE <= score <= 100
                or kind not in ("preference", "project", "direction")
                or not isinstance(content, str)
                or not isinstance(evidence, str)
                or not 1 <= len(content.strip()) <= 500
                or not 4 <= len(evidence) <= 1000
                or len(existing) + saved >= 30
                or _SENSITIVE.search(content + evidence)
                or _TEMPORARY.search(evidence)
                or (kind == "preference" and not _STANDING_PREFERENCE.search(evidence))
                or not _has_durable_evidence(user_text, evidence)
            ):
                continue
            fingerprint = _fingerprint(content)
            evidence_key = (kind, _fingerprint(evidence))
            if fingerprint in normalized or evidence_key in evidence_keys:
                continue

            row = Memory(user_id=user_id, kind=kind, content=content.strip())
            db.add(row)
            db.flush()
            db.add(MemoryProvenance(memory_id=row.id, source="automatic", evidence=evidence))
            normalized.add(fingerprint)
            evidence_keys.add(evidence_key)
            saved += 1
        db.commit()
    return saved


async def consolidate_memories(sessions, request) -> int:
    """
    整理当前用户的长期记忆。

    使用 LLM 判断哪些记忆表达完全相同的事实，
    只允许删除符合条件的自动记忆。

    删除前记录审计日志。

    注意：这里的合并实际是保留一条、删除重复项，
    不会把多条内容重新改写为一条。
    """

    # 延迟导入 Agent 角色调用函数
    # 减少模块之间潜在的循环依赖
    from research_agent.agent.runtime import call_role

    # ========== 1. 获取当前用户的长期记忆 ==========

    with sessions() as db:

        # 查询该用户全部长期记忆
        rows = db.scalars(
            select(Memory).where(
                Memory.user_id == request.user_id
            )
        ).all()

        # 创建记忆快照 snapshot
        #
        # 快照记录：
        # id：记忆唯一标识
        # kind：记忆类别
        # content：记忆内容
        # automatic：来源是否明确标记为自动记忆
        snapshot = {
            m.id: {
                "id": m.id,
                "kind": m.kind,
                "content": m.content,

                "automatic": (
                    (provenance := db.get(MemoryProvenance, m.id)) is not None
                    and provenance.source == "automatic"
                )
            }
            for m in rows
        }

    # 少于两条记忆时，不需要去重
    if len(snapshot) < 2:
        return 0

    # ========== 2. 请求 LLM 识别重复记忆 ==========

    # 调用 Agent 中的指定角色
    # 将全部记忆快照提供给模型
    raw = await call_role(
        request,

        # 系统任务指令
        (
            "比较长期记忆，只合并含义完全相同的事实，"
            "不合并相似主题、不同项目、相反或更新的偏好。"
            '只输出JSON {"groups":[{"keep":"id","remove":["id"]}]}。'
            "有人工记录时保留人工记录；不得删除人工记录。"
            "不能改写内容，保留信息最完整的一条。"
        ),

        # 将记忆快照序列化为 JSON
        # ensure_ascii=False 保留中文字符
        json.dumps(
            list(snapshot.values()),
            ensure_ascii=False
        ),

        # call_role 的第四个参数
        # 具体含义取决于该函数的定义
        2
    )

    # 解析模型输出
    # 预期为：
    # {
    #   "groups": [
    #       {
    #           "keep": "id1",
    #           "remove": ["id2", "id3"]
    #       }
    #   ]
    # }
    groups = json.loads(raw).get("groups", [])

    # 检查 groups 是否为列表
    if not isinstance(groups, list):
        return 0

    # ========== 3. 根据 LLM 建议执行去重 ==========

    with sessions() as db:

        # 记录本次已经删除的记忆 ID
        removed = set()

        # 最多处理前 30 个去重分组
        for group in groups[:30]:

            # 跳过格式不正确的分组
            if not isinstance(group, dict):
                continue

            # 需要保留的记忆 ID
            keep = group.get("keep")

            # 建议删除的记忆 ID 列表
            candidates = group.get("remove", [])

            # 检查：
            # 1. 保留 ID 是否存在于原始快照
            # 2. 是否已经被删除
            # 3. 待删除列表格式是否正确
            if (
                not isinstance(keep, str)
                or keep not in snapshot
                or keep in removed
                or not isinstance(candidates, list)
            ):
                continue

            # 重新读取需要保留的记忆
            kept = db.get(Memory, keep)

            # 检查记录是否仍然存在
            # 且内容是否和 LLM 分析时一致
            #
            # 防止模型分析期间记录被其他请求修改
            if (
                not kept
                or kept.content != snapshot[keep]["content"]
            ):
                continue

            # 逐条处理建议删除的记忆
            for identifier in candidates:

                # 验证待删除 ID
                if (
                    not isinstance(identifier, str)
                    or identifier == keep
                    or identifier not in snapshot
                ):
                    continue

                # 重新查询数据库中的记忆
                row = db.get(Memory, identifier)

                # 查询对应的来源记录
                provenance = db.get(
                    MemoryProvenance,
                    identifier
                )

                # ========== 4. 删除前安全校验 ==========

                if (
                    # 记忆不存在
                    not row

                    # 来源记录不存在
                    or not provenance
                    or provenance.source != "automatic"

                    # 不属于当前用户
                    or row.user_id != request.user_id

                    # 记忆类型与保留项不同
                    or row.kind != kept.kind

                    # 内容相对快照已经发生变化
                    or row.content != snapshot[identifier]["content"]
                ):
                    continue

                # ========== 5. 保存删除审计日志 ==========

                # 审计日志目录
                audit = (
                    request.settings.data_dir
                    / "memory-audit"
                    / request.user_id
                )

                # 递归创建目录
                audit.mkdir(
                    parents=True,
                    exist_ok=True
                )

                # 使用 UUID 生成唯一日志文件名
                log_path = audit / f"{uuid4()}.json"

                # 写入审计信息
                log_path.write_text(
                    json.dumps(
                        {
                            # 保留的记忆
                            "kept": snapshot[keep],

                            # 被删除的记忆
                            "removed": snapshot[identifier],

                            # 被删除记忆的原始证据
                            "evidence": provenance.evidence
                        },
                        ensure_ascii=False
                    ),
                    encoding="utf-8"
                )

                # ========== 6. 删除重复记忆 ==========

                # 先删除来源记录
                db.delete(provenance)

                # 将删除操作刷入数据库事务
                db.flush()

                # 再删除记忆本体
                db.delete(row)

                # 将该 ID 标记为已删除
                removed.add(identifier)

        # 提交所有删除操作
        db.commit()
    return len(removed)
