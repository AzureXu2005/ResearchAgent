# Agent runtime

This module uses **OpenAI Agents SDK** (`openai-agents`) with an explicit
`OpenAIChatCompletionsModel` subclass and request-scoped `AsyncOpenAI` client targeting DeepSeek.
No OpenAI model key, Claude CLI, or Anthropic endpoint is required.
OpenAI trace export is disabled; authenticated local trace events are stored in SQLite.

Research tasks use **Plan-and-Execute**. The planner proposes an ordered set of steps
from the user request and available context. The runtime executes one step at a time in
the Agents SDK. Within each step, the supervisor observes tool results and can change
queries, read sources, delegate, or stop. Each step returns its report and revised
pending steps together. If the step does not return a valid update, the planner can
recover the remaining plan from the report and source excerpts.

Each step records its assignee. Multi-paper analysis starts with `deep_analysis`
and complex evidence discovery starts with `investigate` when the router selects
that work. The runtime dispatches assigned steps directly and passes their findings
to the next planning or synthesis call. Simple lookups and the final answer remain
with the supervisor. Saved string-only steps are read as supervisor steps.
Steps, planning updates, and tool calls appear in the execution trace. The supervisor
delivers the final answer from the reports, sources, and artifact references. Everyday
questions use a shorter tool-capable flow.

Recommendation tasks start with one focused research step. Additional steps are
available when a source or constraint could materially change the recommendation.
User history and memory help interpret relevant context. The current request defines
which topics to investigate. Systematic reviews keep the full planning workflow.

Linked-clue identification starts with an entity lookup and an independent lookup
of the other clues, then cross-checks their candidate years, places, or people.
The opening steps share the supervisor's search allowance and reserve room for
verification. Later steps can be added by the same replanning mechanism.
Clue reports distinguish matching evidence, conflicts, and gaps, tied to sources
already retrieved in the run.

Specialist roles remain as optional, bounded delegations via the `delegate_task` tool:
`investigate` (文献搜寻与证据检索, search plus document reading), `review` (独立复核,
may read attached originals but never searches), `deep_analysis` (研读论文与方法论述,
reads attached documents and may search when the task requires it), and `synthesize`
(整理资料, artifact creation only). Each delegation is a fresh SDK session with its own
turn and search budgets and cannot delegate further. Unexpected sub-agent failures are converted
into actionable messages that name the specialist and the exception type, and are
logged server-side for diagnosis.
Review requires one to three specific claims with their impact on the conclusion.
Synthesis requires a named independent deliverable and produces that artifact.

The supervisor's search and tool usage accumulates across plan steps. Each delegation
starts with fresh search, reserve, fetch, and tool-call counters. The run shares its
source ledger, artifacts, cache, time limit, and delegation limit. A cached result
uses no search quota. The initial input carries the starting budget and each tool
result carries the updated budget, so model requests retain a stable message prefix. An
executor that reaches its turn limit gets one tool-free pass over the evidence.
Before every non-streaming model request, `RuntimeContextModel` estimates the
length of instructions, tool schemas, and accumulated SDK input. It uses
`RUNTIME_CONTEXT_BUDGET_CHARS` (default 240000) and
`RUNTIME_CONTEXT_BUDGET_TOKENS` (default 100000 estimated input tokens) as soft
limits. Old tool results are shortened first, retaining their source information,
call IDs, and budget. The latest two results are retained when space permits.
The original SDK history and source ledger remain intact, and compressed
results can be read locally with `read_tool_result` in the same agent scope.
Compaction uses deterministic excerpts without an additional LLM call.
A provider context-limit rejection triggers at most one smaller retry of that
model request, not a replay of the research tools. If it still fails, the agent
can finalize from the source ledger. The estimate is not a provider tokenizer,
and protected inputs can exceed the soft limits.
Search candidates expose up to 1000 characters each. Use `read_source` to read
the rest of the cached source, and fetch the original page when the evidence is incomplete.
The web search tool accepts one query or a batch of up to three complementary
queries in one ReAct turn. Each uncached query uses its own search allotment.
The batch returns up to eight distinct candidates, interleaved by rank across queries.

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

When the reader closes, `read_document` stays registered for the SDK session and
returns `reading_closed` and `unread_content`. An extra call returns the same
closure status without exposing another window. The model can finish from the
already-read excerpts and report uncovered sections.

`ask_user` pauses the current SDK function call and preserves its context. The user
chooses 2–3 suggested options or types a freeform reply. Only material blockers justify
a question; maximum three per run. Waiting time does not consume the active execution
budget. A server restart marks the run interrupted. A subsequent message such as
「继续」 starts a fresh SDK run from the saved task, including completed steps,
pending work, user constraints, references and excerpts, and saved artifacts. An
interrupted step starts again from its beginning. Long-history compaction leaves
the task snapshot available separately from the conversation summary.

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
database. Cross-conversation memory is stored in SQL for management and synchronized
to a separate tenant-filtered Qdrant collection for cosine similarity retrieval.
Automatic candidates require verifiable user evidence, a cross-task scope, and a
future-utility score of at least 70. Retrieval injects at most eight matching records
within 6000 content characters. A keyword similarity fallback handles missing or
unavailable vector services.

Each role has bounded turns. Tool calls default to 90 per agent scope. Providers retry transient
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
