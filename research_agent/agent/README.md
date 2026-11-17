# Agent runtime

This module uses **OpenAI Agents SDK** (`openai-agents`) with an explicit
`OpenAIChatCompletionsModel` and request-scoped `AsyncOpenAI` client targeting DeepSeek.
No OpenAI model key, Claude CLI, or Anthropic endpoint is required.
OpenAI trace export is disabled; authenticated local trace events are stored in SQLite.

There is no hardcoded stage pipeline. A single **supervisor agent (研究主管)** decides
its own steps from task-type guidance in its instructions (single-paper reading, literature
search, derivation, code, architecture diagram, comparison, general Q&A). It plans first,
collects evidence directly through the scoped tools, and must self-review numbers and
claims against the evidence before delivering the final answer. Only the supervisor's
output becomes the assistant message; every tool call and delegated sub-task stays
available in the execution trace.

Specialist roles remain as optional, bounded delegations via the `delegate_task` tool:
`investigate` (文献搜寻与证据检索, search plus document reading), `review` (独立复核,
may read attached originals but never searches), `deep_analysis` (研读论文与方法论述,
reads attached documents and may search when the task requires it), and `synthesize`
(整理资料, artifact creation only). Each delegation is a fresh SDK session with its own
turn budget and cannot delegate further. Unexpected sub-agent failures are converted
into actionable messages that name the specialist and the exception type, and are
logged server-side for diagnosis.

Budget awareness: the supervisor's instructions are re-rendered on every model call and
include the live remaining model turns, search calls and tool calls, so it can plan how
to spend them (Codex-style budgeted autonomy). Exhausting the turn budget triggers one
tool-free finalization call over the evidence collected so far; the search budget stops
new retrieval and asks the agent to conclude from existing evidence.

Tools are explicit function tools: public search/fetch, scoped document reading,
Qdrant retrieval, selected skill reading, source relevance assessment, necessary user
questions, SVG/draw.io diagram creation, text/code artifacts, and sub-task delegation.
No tool executes host commands. User skills and external documents are untrusted data,
not server configuration.

Document discipline: attached documents are listed with their sizes and read via
`read_document` (offset paging plus keyword find). The first web search while an
attachment has not been read yet returns a notice reminding the agent that the paper
may already answer the question. Prompts require reading until `has_more=false` and
never reporting a partially read table as a conclusion. Diagram requests always
deliver an SVG artifact; when the self-hosted draw.io MCP is configured an editable
`.drawio` file is added as an optional enhancement, and MCP failures fall back to SVG.

`ask_user` pauses the current SDK function call and preserves its context. The user
chooses 2–3 suggested options or types a freeform reply. Only material blockers justify
a question; maximum three per run. Waiting time does not consume the active execution
budget. A server restart interrupts a waiting run explicitly; it does not pretend to
resume an in-memory model call. Original questions, answers, and trace remain persisted.

Search candidates receive a source ID. `assess_source` records direct, partial, excluded,
or uncertain relevance, matched/unmet constraints and reason. Direct relevance cannot
be recorded with unmet hard criteria. These judgments remain model-based and require
live evaluation; they are not a proof that every recommendation will be relevant.

Durable context: after a completed run, stable facts (goals, conclusions, key numbers,
sources with pages, open questions) are extracted with verbatim evidence and appended to
`data/workspaces/<user>/<conversation>/context-notes.jsonl`. On the next run only notes
relevant to the current question are loaded (keyword ranking, combined with embedding
similarity when an embedding service is configured), so long conversations no longer
depend solely on lossy summarization. Recent exchanges are still kept verbatim and older
ones are semantically compacted in bounded batches; original messages remain in the
database. Long-term memory is user-managed, scoped and budgeted (latest entries, 6000
characters).

Each role has bounded turns; tools have 90 calls per run, providers retry transient
errors at most three times, model requests retry twice. Active workflow timeout is
configurable. Failures do not discard the conversation or crash the API.

Verified reference pages:
- https://developers.openai.com/api/docs/guides/agents/models
- https://developers.openai.com/api/docs/guides/agents/running-agents
- https://api-docs.deepseek.com/quick_start
- https://api-docs.deepseek.com/api/search/
- https://api-docs.deepseek.com/api/fetch/
- https://info.arxiv.org/help/api/user-manual.html
- https://qdrant.tech/documentation/guides/multiple-partitions/
