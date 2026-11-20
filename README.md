# ResearchAgent

面向文献深度调研的多用户网页 Agent，同时支持代码生成、公式推导、思路整理和 SVG 模型图。
主要业务使用 Python。提供本地运行版本及单机服务器部署模板，尚未在你的服务器上部署。

服务器部署说明与可复用配置见 [部署指南](docs/deployment.md)、`deploy/nginx.conf`、
`deploy/research-agent.service`。支持 Git 发布、Nginx 按 IP 反向代理；当前仍只运行一个 API worker。

2026-11-15 更新：配置 OSS 后，新上传的文档和技能原件仅保存到私有 OSS。解析与下载直接读取对象，数据库仍存放索引所需的提取文本及元数据。
内置技能使用固定版本的上游原版；用户技能按原文与目录读取。
绘图始终交付 SVG，配置官方自托管 draw.io MCP 时附带可编辑 .drawio，页面预览并可在编辑器导出 SVG。
回答完成后执行后台记忆提取和语义去重，保留人工记录，删除前保存 `data/memory-audit/` 审计副本。
后台任务目前随 API 进程运行，重启可能中断整理，下一轮回复会重新检查；多实例需外部队列。
任务先分流：日常问答按需联网，科研任务交给「研究主管」Agent 自主规划执行，可按需委托子智能体；证据深度分析使用 DeepSeek 思考模式。

技术组合：**FastAPI + OpenAI Agents SDK + DeepSeek + SQLAlchemy/SQLite + Qdrant Cloud + React/TypeScript**。
SDK 通过 `OpenAIChatCompletionsModel` 调用 DeepSeek 的 OpenAI 兼容接口，不需要 OpenAI 模型密钥。

## 本地启动

需要 Python 3.11+、Node.js 20.19+。Windows PowerShell：

```powershell
# 首次安装与构建
./scripts/start.ps1 -Install

# 以后启动（同一终端 Ctrl+C 停止）
./scripts/start.ps1
```

打开 <http://127.0.0.1:8000>，先注册自己的账号。API 文档：<http://127.0.0.1:8000/docs>。
账号密码使用 Argon2 哈希；认证使用可撤销的 HttpOnly Cookie。
本地模式不要同时启动多个 API worker。

手动启动及开发：

```powershell
python -m venv .venv
./.venv/Scripts/python -m pip install -e '.[dev]'
# 若已有 .env，不要覆盖；首次可复制 .env.example
./.venv/Scripts/python -m uvicorn research_agent.main:app --reload --host 127.0.0.1 --port 8000

# 另一个终端
cd frontend
npm ci
npm run dev
```

前端开发服务将 `/api` 代理到 8000。构建后 FastAPI 直接提供 `frontend/dist`，不需要两个服务。
`requirements.lock` 记录本次 Windows/Python 3.13 验证环境；其他系统使用 `pyproject.toml` 安装
（其中 `pywin32` 是 Windows 依赖，不应将该锁文件直接当作跨平台锁文件）。

## 配置

实际凭据保存在 `.env`，已被 `.gitignore` 排除。程序不会向浏览器返回配置密钥。

| 配置 | 用途 |
| --- | --- |
| `DEEPSEEK_API_KEY` | 对话模型及 DeepSeek Search/Fetch |
| `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL` | 默认 `https://api.deepseek.com` / `deepseek-flash` |
| `TAVILY_API_KEY` | 可选的额外交叉检索来源 |
| `QDRANT_URL` / `QDRANT_API_KEY` | 用户私有知识库的云端向量存储 |
| `EMBEDDING_BASE_URL` | 独立嵌入服务的 OpenAI 兼容基址，通常包含 `/v1` |
| `EMBEDDING_API_KEY` / `EMBEDDING_MODEL` | 嵌入服务密钥和模型 |
| `EMBEDDING_DIMENSIONS` | 必须与模型实际输出及 Qdrant 集合维度一致 |
| `EMBEDDING_BATCH_SIZE` | 每批嵌入条数，默认 10；兼容常见服务的批量限制 |
| `AGENT_TIMEOUT_SECONDS` | 检索软预算，默认 600 秒；达到后停止新检索并收尾，等待用户回答不占预算 |
| `AGENT_MAX_TURNS` | 研究主管每轮任务的模型轮次预算，默认 30 |
| `AGENT_SEARCH_CALL_LIMIT` | 每轮基础网络搜索次数，默认 6 |
| `AGENT_SEARCH_RESERVE` | 研究任务的额外搜索上限，默认 4，需要上一轮新增来源及未解决的证据缺口 |
| `AGENT_TEMPERATURE` | 非思考模式采样温度，默认 0；准备与检索更稳定，但实时来源与模型输出仍可能变化 |
| `AGENT_TOOL_CALL_LIMIT` | 每轮工具调用总次数上限，默认 90 |
| `AGENT_DELEGATION_LIMIT` | 每轮委派子智能体的次数上限，默认 6 |
| `READ_WINDOW_CHARS` | `read_document` 单次读取的字符窗口，默认 18000 |
| `CLARIFICATION_TIMEOUT_SECONDS` | 等待用户补充的最长时间，默认一天 |

缺少模型配置时，注册、文档解析和资源管理仍可使用；不会生成假的研究回答。
缺少知识库配置或云服务不可达时，文件仍保留，显示失败原因，支持重试入库。
`/api/health` 的服务标志表示配置是否存在，**不是实时网络连通性检查**。

## 使用方式

1. 注册并登录后新建研究，输入问题，也可使用页面中的示例问题。
2. 「上传文档」将 PDF、Markdown、TXT 作为附件保存。只有本轮勾选的附件会提供给 Agent；
   下一轮可重新选择。页面中的「我的知识库」支持批量上传，处理完成后可自动检索。
3. 「我的 Skills」支持 Markdown 和 ZIP 技能包（单包 5 MB），ZIP 中有唯一 `SKILL.md` 入口，
   可带 `references/` 等参考文件。先读取名称、说明和目录，按任务读取入口与相关文件，长文本分页读取。
   自定义技能可在提问前选择；文献综述、科学批判性思考和 draw.io 内置技能按任务自动选择。
   上游版本、文件校验值与许可保存在 `research_agent/builtin_skills/`。
4. 「长期记忆」支持新增、编辑、删除，标记自动或手动来源。Agent 从用户本轮明确表达中提取长期偏好、
   项目和方向，核对原话证据并去重；不会将论文内容当成用户信息。自动记忆失败不影响研究回复。
5. 若缺少关键对象或存在无法自行消解的实质歧义，Agent 会提出必要问题，给出 2–3 个候选项，
   也允许自由输入。回答后继续当前调用；不会因一般不确定性反复打断。
6. 「执行轨迹」展示规划、工具调用、相关性评估、综合和复核的结果；可以查看参数、结果、
   Schema、耗时并筛选记录。历史任务可切换和回放。仅展示工作产出，不展示模型内部推理。
7. 代码和 SVG 集中在右侧「研究产物」，可折叠、预览、放大和下载；右侧栏与对话独立滚动，
   小屏使用抽屉。SVG 支持并行分支、带标签连线、训练反馈及节点说明；公式使用 KaTeX。

## 代码结构

```text
research_agent/
  main.py          应用生命周期、来源校验、错误边界、静态站点
  auth.py          注册登录、会话撤销、登录频率限制
  api.py           资源权限、对话、上传、SSE、交互回答接口
  models.py/db.py   SQLAlchemy 模型与数据库连接
  jobs.py          本地任务队列、取消、重启恢复、入库任务
  documents.py     PDF/文本解析、分块与页码元数据
  retrieval.py     嵌入服务与 Qdrant 租户隔离
  skills.py        MD/ZIP 验证、资源目录和分页读取
  builtin_skills/  内置技能、来源与许可
  memory.py        自动记忆证据校验与去重
  diagrams.py      分支、阶段、标注连线的 SVG 渲染
  maintenance.py   旧上传文件后缀修复
  agent/           多 Agent 编排、系统提示词、函数工具
  providers/       DeepSeek / arXiv / Tavily 检索适配
frontend/src/      工作台、资源管理、轨迹、人机交互
migrations/        Alembic 数据库迁移
tests/             行为测试与独立适配器测试
```

依赖方向是 API → 服务/Agent → provider；工具通过请求绑定的回调获得用户知识库访问权，
不从模型输入读取用户身份。原始文件使用 UUID 加经验证的扩展名，旧无后缀文件会安全改名并更新引用。

## 多 Agent 与相关性

科研任务由单个「研究主管」Agent 自主完成：它根据任务类型指南自行规划并选择步骤
（单篇精读、文献检索、公式推导、代码、架构图、对比等），直接使用工具收集证据，
交付前必须自查复核；复杂子任务可通过 `delegate_task` 委托给专职子智能体
（调查 / 独立复核 / 深度分析 / 综合），返回结果后由主管整合。流程不再写死。
主管在每一轮模型调用中都会看到剩余轮次、剩余搜索次数和剩余工具调用次数，据此
合理规划检索范围；达到检索轮次预算时，保留已完成调用的证据，转入无工具的有限
收尾调用；整个任务仍受活跃执行时间限制。失败原因会保存到任务状态与对话，刷新后
仍能看到。
调查按不同概念、领域和官方来源搜索；对缩写、年份、会议接收状态进行核实。
`assess_source` 记录 `direct / partial / excluded / uncertain`、匹配条件、未满足条件和原因。
存在未满足硬条件的候选不能记录为直接相关。交付前自查复核，宁缺毋滥。
相关性判断仍属于模型评估，不能保证绝对正确；不要把预印本记录当作会议接收证明。

## 记忆、上下文与知识库

- 短期记忆：完整对话保存在数据库；超预算时滚动生成摘要，保留目标、约束、引用、页码和未完成事项。
- 会话上下文落盘：每轮完成后，把目标、关键结论与数字、来源页码、未解决项连同原文证据
  写入 `data/workspaces/<用户>/<会话>/context-notes.jsonl`；下一轮按当前提问的相关性选择性加载
  （关键词排序，配置嵌入服务时叠加向量相似度），不只依赖压缩摘要，避免信息丢失。
- 长期记忆：自动提取及手动管理，用户可见、可编辑、可删除；按最新顺序在 6000 字符预算内选取。
  自动提取每轮最多 3 条、总数上限 30，不覆盖手动记录；按内容和原话证据去重，不保证所有改写的语义去重。
- 大型 Agent 间交接同样进行语义压缩；工具分页读取长文本。压缩可能丢失细节，原始消息和文档仍保存。
- 文档按页保留元数据，以段落/句子边界切分，默认每块最多 1600 字符，重叠 200 字符。
- Qdrant 的查询、删除均强制 `user_id` 条件；向量包含文件、页码、章节、嵌入模型和就绪状态。
  批次全部写入后才激活，失败的部分数据不会被检索。删除文件前先清理远程向量。

## 附件的使用与绘图交付

- 附件 PDF/Markdown/TXT 在任务开始时列出（含字符数）；Agent 用 `read_document` 按 offset
  分页读取并可用关键词定位，要求读到 `has_more=false` 才算读全，表格与数字必须读完整张表。
- 用户提供附件且问题针对附件时，Agent 不联网搜索；首次在未读附件时发起搜索会收到提醒。
- 要求画图时始终交付 SVG 附件；配置了自托管 draw.io MCP 时额外交付可编辑 `.drawio`
  （页面预览并可在编辑器导出 SVG），MCP 失败自动回退 SVG，不影响研究结论。

## 测试和数据库演进

```powershell
./.venv/Scripts/python -m pytest -q
./.venv/Scripts/python -m ruff check research_agent tests scripts migrations
cd frontend
npm run build
```

可选真实服务小范围验证（会消耗少量 API 配额，仅发送合成测试内容，并删除测试向量）：

```powershell
./.venv/Scripts/python scripts/check_providers.py
```

应用首次启动会建表。已有未登记的完整初始库，核对结构后执行 `alembic stamp d2fa354459a7`
登记初始基线，再执行 `alembic upgrade head`；已登记或全新空库直接执行 `alembic upgrade head`。
修改模型后创建新迁移，不要用 `stamp` 跳过实际结构变更。
迁移前备份 SQLite 文件；生成的初始迁移已在独立空库执行并用 `alembic check` 验证。

## 当前边界

这是具有分层、权限隔离、错误恢复和测试的本地基础版本，尚不应直接作为公网多租户生产服务。
按本次要求未实现部署。服务器版本仍需独立任务队列、资源配额、账号恢复、邮件验证、监控及隔离执行环境。

- PDF 支持可选中文本；纯扫描 PDF 需先 OCR，混合 PDF 会标记无文本页。公式/复杂表格提取有格式损失。
- Skills 支持 MD 和 ZIP 中的 UTF-8 文本资源；二进制资源只保留目录元数据，暂不能读取内容。
  上传包不解压到主机，不执行其中脚本；生成代码也不会在主机执行。
- 当前是受限工具工作空间，尚未接入真正的云电脑、浏览器操作或任意代码沙箱。
- 后端重启会将运行/等待任务标记中断，保留记录供重新提交；浏览器刷新可恢复同一运行任务。
- 原始文件与数据库在本地 `data/`，需要一起备份。向量模型变化应使用新集合并重新入库。
- 用户上传的 `.env` 已验证 DeepSeek 四阶段调用、Search/Fetch、arXiv 和嵌入输出。
  2026-11-13 网络恢复后的复测已通过 Qdrant Cloud 写入、检索、用户隔离和测试向量清理。
  之前因网络失败的文档仍需在知识库中点击重试入库。

官方接口依据：[OpenAI Agents SDK](https://developers.openai.com/api/docs/guides/agents/models)、
[DeepSeek Chat](https://api-docs.deepseek.com/quick_start)、
[Search](https://api-docs.deepseek.com/api/search/)、[Fetch](https://api-docs.deepseek.com/api/fetch/)、
[Qdrant 多租户](https://qdrant.tech/documentation/guides/multiple-partitions/)、
[阿里云嵌入接口](https://help.aliyun.com/en/model-studio/embedding-interfaces-compatible-with-openai)。


### 2026-11-15：任务范围与收尾

- 科研流程改为研究主管自主决策：每个角色仅接收必要指令；本轮原始问题在每次角色调用和压缩后重新附上。单篇精读不强制进行多来源综述；主智能体可直接完成调查与自查复核，也可按需委托子智能体。
- 主管每轮可见剩余模型轮次；网络搜索最多6次，默认每次5条候选（工具参数 `count` 可选1–10）。证据足够或连续两次无新增时应提前结束；重复调用复用缓存。
- `AGENT_TIMEOUT_SECONDS` 现在是停止扩展检索的软预算，不取消整轮任务；单次模型HTTP超时60秒、不自动重试；检索单次20秒、最多重试1次。总耗时仍受服务响应、附件阅读和用户交互影响。
- 轮次耗尽仅做一次无工具收尾，不再递归压缩全部调用记录；后续失败会交付已有草稿或明确标注的阶段结果。复核不发起搜索，由主管自查或委托独立复核完成。
- 两个内置技能使用上游原版，固定版本及校验值见 `research_agent/builtin_skills/upstream.json`。右栏取消勾选可禁止本轮自动启用；API字段为 `disabled_builtin_skill_ids`。


启用 OSS 后，旧本地原件可先用 `python -m scripts.sync_originals --apply` 同步，再用 `python -m scripts.sync_originals --prune-verified` 清理。清理只删除与云端逐字节一致的本地副本，远端缺失或内容不同的文件会保留。未配置 OSS 时，本地开发仍可使用磁盘存储。

绘图任务自动读取内置的 draw.io 官方技能（可在研究侧栏关闭）。模型设计节点、分支、连接和标签，程序校验结构并生成 SVG。配置 draw.io MCP 后还会提供可编辑的 draw.io 文件。
