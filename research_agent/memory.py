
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
from uuid import uuid4

# SQLAlchemy 查询构造函数
from sqlalchemy import select

# 长期记忆表和记忆来源表
from research_agent.models import Memory, MemoryProvenance


def remember_explicit(
    sessions,
    user_id: str,
    user_text: str,
    items: list[dict]
) -> int:
    """
    验证候选长期记忆，并保存到数据库。

    Args:
        sessions: SQLAlchemy Session 工厂
        user_id: 当前用户 ID
        user_text: 用户本次输入的原始文本
        items: 上游提取出来的候选记忆列表

    Returns:
        int: 本次成功新增的记忆数量
    """

    # 记录本次新增的记忆数量
    saved = 0

    # 创建数据库会话
    # with 退出时会关闭 Session
    with sessions() as db:

        # 查询当前用户已有的全部长期记忆
        existing = db.scalars(
            select(Memory).where(
                Memory.user_id == user_id
            )
        ).all()

        # 构建已有记忆内容的指纹集合
        #
        # re.sub(r"\s+", "", ...)：
        # 删除所有空白字符，包括空格、换行、制表符
        #
        # casefold()：
        # 统一大小写，便于不区分大小写比较
        #
        # 例如：
        # "I Like Python" -> "ilikepython"
        # "I like python" -> "ilikepython"
        normalized = {
            re.sub(r"\s+", "", m.content).casefold()
            for m in existing
        }

        # 查询已经保存的记忆来源证据
        #
        # 使用 JOIN 关联 Memory 和 MemoryProvenance
        # 只提取当前用户的记忆类别及其来源文本
        evidence_keys = {
            (
                kind,
                re.sub(r"\s+", "", evidence).casefold()
            )
            for kind, evidence in db.execute(
                select(
                    Memory.kind,
                    MemoryProvenance.evidence
                )
                .join(
                    MemoryProvenance,
                    Memory.id == MemoryProvenance.memory_id
                )
                .where(
                    Memory.user_id == user_id
                )
            )
        }

        # 每次最多处理 3 条候选记忆
        for item in items[:3]:

            # 从候选记忆中提取三个字段
            #
            # kind：记忆类型
            # content：整理后的记忆内容
            # evidence：用户原话中的证据
            #
            # 如果字段不存在，默认返回空字符串
            kind, content, evidence = (
                item.get(k, "")
                for k in ("kind", "content", "evidence")
            )

            # ========== 第一层：规则校验 ==========

            if (
                # 只允许保存三种长期记忆
                kind not in {
                    "preference",
                    "project",
                    "direction"
                }

                # content 和 evidence 必须是字符串
                or not all(
                    isinstance(v, str)
                    for v in (content, evidence)
                )

                # 证据长度必须在 4~1000 字符之间
                or not 4 <= len(evidence) <= 1000

                # 证据必须原样出现在用户输入中
                # 防止 LLM 生成无法溯源的证据
                or evidence not in user_text

                # 记忆内容去除首尾空白后
                # 长度必须在 1~500 字符之间
                or not 1 <= len(content.strip()) <= 500

                # 每个用户最多保存 30 条记忆
                or len(existing) + saved >= 30

                # 使用正则表达式过滤敏感信息
                # 包含密码、密钥、身份证、住址、
                # 手机号、病史等关键词
                or re.search(
                    r"密码|密钥|身份证|住址|手机号|病史|我患|secret|api.?key|password",
                    content + evidence,
                    re.I
                )
            ):
                # 任意规则不满足，就跳过当前记忆
                continue

            # ========== 第二层：重复记忆检测 ==========

            # 对候选记忆内容做标准化
            fingerprint = re.sub(
                r"\s+", "", content
            ).casefold()

            # 对记忆类别和来源证据做标准化
            evidence_key = (
                kind,
                re.sub(r"\s+", "", evidence).casefold()
            )

            # 两种去重规则：
            #
            # 1. 记忆内容已经存在
            # 2. 相同类别下，来源证据已经存在
            #
            # 满足任意一种，都跳过当前候选
            if (
                fingerprint in normalized
                or evidence_key in evidence_keys
            ):
                continue

            # ========== 第三层：保存记忆 ==========

            # 创建 Memory 数据库记录
            row = Memory(
                user_id=user_id,
                kind=kind,
                content=content.strip()
            )

            # 添加到当前数据库 Session
            db.add(row)

            # 将待处理的 INSERT 刷入数据库事务
            # 使 row.id 等数据库生成字段可用
            # 但此时还没有 commit
            db.flush()

            # 创建记忆来源记录
            db.add(
                MemoryProvenance(
                    # 关联刚刚创建的记忆
                    memory_id=row.id,

                    # 标记为自动生成的记忆
                    source="automatic",

                    # 记录用户原话中的证据
                    evidence=evidence
                )
            )

            # 更新本次操作中的去重集合
            # 防止同一批次内出现重复记忆
            normalized.add(fingerprint)
            evidence_keys.add(evidence_key)

            # 新增数量加 1
            saved += 1

        # 提交当前事务，将新增数据持久化
        db.commit()

    # 返回实际新增的记忆数量
    return saved


async def consolidate_memories(sessions, request):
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
        # automatic：是否存在对应的来源记录
        #
        # 注意：
        # 这里用 provenance 是否存在判断 automatic，
        # 并未检查 source 是否真的等于 automatic
        snapshot = {
            m.id: {
                "id": m.id,
                "kind": m.kind,
                "content": m.content,

                "automatic": (
                    db.get(MemoryProvenance, m.id)
                    is not None
                )
            }
            for m in rows
        }

    # 少于两条记忆时，不需要去重
    if len(snapshot) < 2:
        return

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
        return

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
                keep not in snapshot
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
