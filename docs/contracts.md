# Internal contracts

Backend package: `research_agent`. Settings lives in `research_agent.config`.
SQLAlchemy synchronous sessions. Services must NOT import API routes.

Agent service contract (owned by agent runtime contributor):
`async def run_agent(request: AgentRequest) -> AsyncIterator[dict]`.
AgentRequest dataclass fields: `user_id: str`, `conversation_id: str`, `prompt: str`,
`history: list[dict]` (role/content), `summary: str`, `memories: list[dict]` (kind/content),
`skills: list[dict]` (name/description/content), `documents: list[dict]` (id/name/text),
`workspace: Path`, `settings: Settings`, `knowledge_search: Callable[[str], Awaitable[list[dict]]]`.
Events: `{"type":"status","stage":"...","message":"..."}`, `{"type":"delta","text":"..."}`,
`{"type":"artifact","id":"uuid","name":"...svg","content":"<svg...>","media_type":"image/svg+xml"}`,
`{"type":"error","message":"..."}`, `{"type":"done"}`.
Each request uses fresh OpenAI Agents SDK run plus explicitly scoped context (no shared global resume).

Document services contract (owned by document contributor):
`extract_document(data: bytes, filename: str) -> list[Page]` (Page.text, Page.number).
`chunk_pages(pages: list[Page]) -> list[Chunk]` (Chunk.text, Chunk.page, Chunk.index).
`KnowledgeStore(settings)`: async `upsert(user_id, document_id, name, chunks)`,
`search(user_id, query, limit=8) -> list[dict]`, `delete(user_id, document_id)`.
Every vector operation enforces tenant filters. Unconfigured providers raise actionable ValueError.
`parse_skill(data: bytes, filename: str) -> dict` (name/description/content); markdown only.

HTTP API (root-owned): all paths under `/api`, JSON unless specified. Cookie auth.
POST `/auth/register` {email,password,name}; POST `/auth/login` {email,password}; GET `/auth/me`; POST `/auth/logout`.
GET `/health` public readiness {status,services:{model:boolean,knowledge:boolean}}.
GET/POST `/conversations`; POST body {title?}; GET `/conversations/{id}` returns {id,title,messages:[{id,role,content,created_at}],artifacts:[{id,name,media_type,url}],active_run:object|null}.
DELETE `/conversations/{id}`.
GET `/conversations/{id}/task` returns the latest saved research task or null. The
snapshot includes goal, requirements, constraints, step reports, active step, pending
steps, sources with stable identifiers, artifacts, and status.
Each active or pending step contains `task` and `assignee`.
POST `/conversations/{id}/runs` {message,document_ids:[],skill_ids:[],resume_task?:boolean} -> {id,status}.
GET `/runs/{id}/events?after=0` SSE. data: event JSON with type and seq, replayable. GET `/runs/{id}` -> {id,status,error}. POST `/runs/{id}/cancel`.
GET `/documents` -> array {id,name,scope,status,error,created_at,chunk_count}; POST multipart `/documents` fields files (multiple), scope (knowledge|attachment); result array.
POST `/documents/{id}/index` retries indexing; DELETE `/documents/{id}`; GET `/documents/{id}/download`.
GET `/skills` -> array {id,name,description,created_at}; POST multipart `/skills` file; DELETE `/skills/{id}`.
GET `/memories` -> array {id,kind,content}; POST `/memories` {kind,content}; DELETE `/memories/{id}`.
GET `/artifacts/{id}` authorized SVG/image or file, preview using img; GET `/artifacts/{id}?download=true`.
Auth responses {id,email,name}; errors {detail:string}. No mock successful AI output.

Revision: OpenAI Agents SDK + DeepSeek OpenAI-compatible Chat Completions.
Trace events step_start/step_end (id, kind agent|tool, name, input, schema, output, status, duration_ms, timestamp).
GET /runs/{id}/trace yields persisted events. Conversation detail includes runs newest first.
Human clarification: event clarification {id,question,reason,options}; POST /runs/{id}/answers {question_id,answer}.
Run status waiting remains active. clarification_answered event clears pending question.
