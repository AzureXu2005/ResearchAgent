# ResearchAgent

ResearchAgent 是面向科研工作的网页助手。你可以从一个研究问题开始，检索文献、核对来源、精读上传的论文，并在同一个工作台整理结论和产物。每个账户拥有独立的对话、文档、技能和长期记忆。

## 可以做什么

- **查找和理解文献**。从多个来源检索，按问题筛选论文并核对发表信息。上传 PDF、Markdown 或 TXT 后，可以直接追问方法、实验和评测指标。
- **继续研究和通用问答**。支持推导、代码示例和研究构想。需要补充关键信息时，助手会给出候选项，也接受自由输入。
- **管理研究资料**。文档可用于本轮对话，也可加入个人知识库。支持上传 Markdown 或 ZIP 技能包，技能的 `description` 最长 1000 个字符。
- **处理少量研究数据**。助手可以在会话临时目录中筛选题录、去重和统计。核心证据已覆盖或多次搜索无新增时，结束候选检索并核查关键原文。
- **查看计划、轨迹和产物**。研究任务先制定计划，每步根据工具结果调整执行，随后按已取得的证据更新后续步骤。在「执行轨迹」可查看计划、搜索、来源核查和工具结果。「研究产物」提供文件下载。明确要求 Word 时，本地 DOCX MCP 会将回答导出为 `.docx`。
- **接续研究**。每个对话保存最近一次研究的目标、用户约束、已执行事项、证据和待办。中断后，在原对话发送「继续」，已完成步骤和来源可复用，执行中的步骤会重新开始。用户改动硬条件时，旧结论进入待复核状态。
- **延续个人偏好**。系统按对未来任务的帮助程度筛选明确的长期偏好、项目或研究方向，按本轮问题的相似度读取相关记忆。用户可以在「长期记忆」中新增、编辑或删除条目。

## 快速开始

准备 **Python 3.11+** 和 **Node.js 20.19+**（含 npm）。以下命令在仓库根目录执行。

### Windows

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

编辑 `.env`，填入 `DEEPSEEK_API_KEY`，然后安装依赖并启动。

```powershell
.\scripts\start.ps1 -Install
```

之后可用 `.\scripts\start.ps1` 启动已构建的应用。

### Linux 或 macOS

```bash
test -f .env || cp .env.example .env
python3 -m venv .venv
.venv/bin/python -m pip install -e .
npm --prefix frontend ci
npm --prefix frontend run build
```

编辑 `.env`，填入 `DEEPSEEK_API_KEY`，然后启动。

```bash
.venv/bin/python -m uvicorn research_agent.main:app --host 127.0.0.1 --port 8000
```

打开 [研究工作台](http://127.0.0.1:8000)，注册并登录。可以从「请帮我查找近年关于大模型推理加速的代表性论文」开始。上传一篇论文后，可以试试「请解释这篇论文的核心方法，并整理成 Word 文档」。

## 配置

本地默认使用 SQLite 和 `data/` 目录。配置项以 [环境变量模板](.env.example) 为准，真实密钥保存在自己的 `.env` 中。

| 功能 | 配置 |
| --- | --- |
| 模型与检索 | `DEEPSEEK_API_KEY` 为必填。可通过 `DEEPSEEK_BASE_URL` 和 `DEEPSEEK_MODEL` 指定模型，并通过 `TAVILY_API_KEY` 增加检索来源。 |
| 个人知识库 | 设置 `QDRANT_URL`、`QDRANT_API_KEY`、`EMBEDDING_BASE_URL`、`EMBEDDING_API_KEY` 和 `EMBEDDING_MODEL`。将 `EMBEDDING_DIMENSIONS` 设为嵌入模型的输出维度。 |
| 长期记忆 | 复用上面的 Qdrant 和嵌入服务配置，使用独立的 `QDRANT_MEMORY_COLLECTION`（默认 `research_memories`）。已有记忆从 SQL 同步，无需手工导入。`MEMORY_SIMILARITY_THRESHOLD` 默认 0.35。服务未配置或暂时不可用时，按关键词相似度读取。 |
| 阿里云 OSS | 填写 `OSS_*` 配置后，上传的文档和技能原件存入私有 Bucket。 |
| draw.io 预览 | 安装 draw.io MCP 并设置 `DRAWIO_MCP_ENTRY`。如果服务找不到 Node.js，将 `DRAWIO_MCP_NODE` 设为可执行文件绝对路径。详见[部署指南](docs/deployment.md#自托管-drawio-mcp)。 |
| Word 导出 | DOCX MCP 随 Python 依赖安装，在本机按需启动。 |
| 临时工作区 | `SCRATCH_RETENTION_DAYS` 默认 7 天。服务启动后定时清理闲置会话的临时文件，图形、Word 等正式产物保存在数据库中。 |
| 检索预算 | `AGENT_SEARCH_CALL_LIMIT` 限制单次 Agent 调用的基础查询次数。主管跨计划步骤累计用量，每次委派有自己的搜索额度。单项任务最多 3 次、普通主题最多 6 次，大范围调研可用完整基础额度。额外查询由 `AGENT_SEARCH_RESERVE` 限制，需要说明证据缺口。 |

在「执行轨迹 → API 用量」可以查看本轮各供应商的 HTTP 请求次数、模型输入与输出 token、缓存命中及搜索和抓取符合计费条件的次数。背景记忆和笔记操作单独记录，完成后可刷新轨迹查看。旧任务没有 token 用量记录。

登录后可通过 `GET /api/conversations/{conversation_id}/task` 查看该对话的研究状态。集成方也可在提交任务时设置 `resume_task: true` 显式接续。

DeepSeek 对模型 token 和客户端直接搜索、网页抓取分别计费。搜索和抓取只有 HTTP 200 且返回有效结果时计费。Tavily 默认使用单积分的 basic，关键证据仍有缺口时可以用 advanced。以供应商账单为准。 [DeepSeek 模型定价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing) · [搜索与抓取定价](https://api-docs.deepseek.com/zh-cn/guides/search/#计费) · [Tavily 积分](https://docs.tavily.com/documentation/api-credits)

## 开发与部署

后端使用 FastAPI 和 OpenAI Agents SDK，通过 DeepSeek 提供模型能力。前端使用 React、TypeScript 和 Vite。

- `research_agent/agent/` 包含 Agent 分工、工具和上下文管理。
- `research_agent/` 包含 API、任务管理、知识库和附件服务。
- `frontend/` 包含研究工作台、知识库、技能和记忆界面。
- `migrations/` 包含 Alembic 数据库迁移。

本地 [API 文档](http://127.0.0.1:8000/docs) 和 [健康检查](http://127.0.0.1:8000/api/health) 可在服务启动后访问。使用 Linux 服务器和 Nginx 时，请参阅[部署指南](docs/deployment.md)。
