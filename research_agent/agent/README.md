# Agent runtime

This module uses **OpenAI Agents SDK** (`openai-agents`) with an explicit
`OpenAIChatCompletionsModel` and request-scoped `AsyncOpenAI` client targeting DeepSeek.
No OpenAI model key, Claude CLI, or Anthropic endpoint is required.
OpenAI trace export is disabled; authenticated local trace events are stored in SQLite.

The workflow always runs independent planner, investigator, synthesizer, and reviewer
agents. It passes explicit task context and evidence between roles. Only the reviewed
answer becomes the final assistant message; intermediate deliverables remain available
in the execution trace. General coding and math use the same workflow without forced search.

Tools are explicit function tools: public search/fetch, scoped document reading,
Qdrant retrieval, selected skill reading, source relevance assessment, necessary user
questions, SVG creation, and text/code artifacts. No tool executes host commands.
User skills and external documents are untrusted data, not server configuration.

`ask_user` pauses the current SDK function call and preserves its context. The user
chooses 2–3 suggested options or types a freeform reply. Only material blockers justify
a question; maximum three per run. Waiting time does not consume the active execution
budget. A server restart interrupts a waiting run explicitly; it does not pretend to
resume an in-memory model call. Original questions, answers, and trace remain persisted.

Search candidates receive a source ID. `assess_source` records direct, partial, excluded,
or uncertain relevance, matched/unmet constraints and reason. Direct relevance cannot
be recorded with unmet hard criteria. The independent reviewer checks these decisions.
These judgments remain model-based and require live evaluation; they are not a proof
that every recommendation will be relevant.

Long history and role handoffs are semantically compacted in bounded batches. Goals,
constraints, evidence links, page numbers and unresolved items are explicitly retained.
Original messages remain in the database. Tools page long text through offsets.
Long-term memory is user-managed, scoped and budgeted (latest entries, 6000 characters).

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
