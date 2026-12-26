"""Small paired QASPER v0.3 experiment. Run with python -m scripts.eval_qasper."""

import asyncio
import json
import random
import re
import string
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, RunConfig, Runner
from openai import AsyncOpenAI

from research_agent.agent import runtime
from research_agent.agent.tools import RunTools
from research_agent.api_usage import chat_usage_hooks, collect_api_usage
from research_agent.config import Settings

ARCHIVE = Path("data/qasper-test.tgz")
RESULTS = Path("data/qasper-results.jsonl")


class PaperTools(RunTools):
    def definitions(self, allow_artifacts=True):
        return [
            spec
            for spec in super().definitions(False)
            if spec[0] in {"read_document", "list_documents", "read_source", "read_tool_result"}
        ]


def sample():
    initial = list(select({"boolean": 2, "extractive": 2, "abstractive": 2}))
    yield from initial
    yield from select(
        {"boolean": 15, "extractive": 15, "abstractive": 14},
        {row[0] for row in initial},
    )


def select(quotas, excluded=()):
    with tarfile.open(ARCHIVE) as archive:
        data = json.load(archive.extractfile("qasper-test-v0.3.json"))
    rng = random.Random(42)
    papers = sorted(data)
    rng.shuffle(papers)
    for pid in papers:
        if pid in excluded:
            continue
        paper = data[pid]
        paragraphs = [p for section in paper["full_text"] for p in section["paragraphs"] if p]
        if not 12000 <= sum(map(len, paragraphs)) <= 48000:
            continue
        for qa in paper["qas"]:
            refs = []
            for a in qa["answers"]:
                ans = a["answer"]
                if ans["unanswerable"]:
                    continue
                if ans["extractive_spans"]:
                    kind, value = "extractive", ", ".join(ans["extractive_spans"])
                elif ans["free_form_answer"]:
                    kind, value = "abstractive", ans["free_form_answer"]
                else:
                    kind, value = "boolean", "Yes" if ans["yes_no"] else "No"
                evidence = ans["evidence"]
                if evidence and all(p in paragraphs for p in evidence):
                    refs.append({"type": kind, "answer": value, "evidence": evidence})
            if not refs or not quotas[refs[0]["type"]]:
                continue
            quotas[refs[0]["type"]] -= 1
            yield pid, qa, paragraphs, refs
            break
        if not any(quotas.values()):
            break


async def baseline(req):
    tools = PaperTools(req, asyncio.Queue())
    async with AsyncOpenAI(
        api_key=req.settings.deepseek_api_key,
        base_url=req.settings.deepseek_base_url,
        http_client=httpx.AsyncClient(trust_env=False, event_hooks=chat_usage_hooks("baseline")),
        timeout=60,
        max_retries=2,
    ) as client:
        agent = Agent(
            name="General assistant",
            instructions="Answer the user using the provided tools.",
            model=OpenAIChatCompletionsModel(
                model=req.settings.deepseek_model, openai_client=client
            ),
            tools=tools.functions(False, max_turns=12),
            model_settings=ModelSettings(
                temperature=0,
                parallel_tool_calls=False,
                extra_body={"thinking": {"type": "disabled"}},
            ),
        )
        result = await Runner.run(
            agent,
            req.prompt,
            max_turns=12,
            run_config=RunConfig(tracing_disabled=True),
        )
    return result.final_output, tools.calls


async def research(req):
    events = [event async for event in runtime.run_agent(req)]
    if any(e["type"] == "error" for e in events):
        raise RuntimeError("research failed")
    return (
        "".join(e["text"] for e in events if e["type"] == "delta"),
        sum(e["type"] == "step_start" and e["kind"] == "tool" for e in events),
    )


async def main():
    runtime.RunTools = PaperTools
    settings = Settings(agent_temperature=0)
    out = Path("data/qasper-checked.jsonl") if "--checked" in sys.argv else RESULTS
    if "--revised" in sys.argv:
        out = Path("data/qasper-revised.jsonl")
    done = (
        {(r["id"], r["agent"]) for r in map(json.loads, out.read_text("utf8").splitlines())}
        if out.exists()
        else set()
    )
    jobs = asyncio.Queue()
    for i, item in enumerate(sample()):
        jobs.put_nowait((i, item))

    async def worker():
        while not jobs.empty():
            i, item = jobs.get_nowait()
            await run_pair(i, item, settings, done, out)

    await asyncio.gather(*(worker() for _ in range(3)))


async def run_pair(i, item, settings, done, out):
    pid, qa, paragraphs, refs = item
    text = "\n\n".join(f"[P{j}] {p}" for j, p in enumerate(paragraphs, 1))
    prompt = (
        "Use only the attached paper (document_id=paper). Read it with read_document. "
        "Give a short English answer, using exact wording when possible. For yes/no questions "
        "answer only Yes or No. On a separate final line write Evidence: P1, P2 etc. "
        "Use only the paragraph IDs that directly support the answer.\nQuestion: " + qa["question"]
    )
    for fn in [research, baseline] if i % 2 == 0 else [baseline, research]:
        if ("--revised" in sys.argv or "--checked" in sys.argv) and fn is baseline:
            continue
        if (qa["question_id"], fn.__name__) in done:
            continue
        with TemporaryDirectory() as tmp, collect_api_usage() as usage:
            req = runtime.AgentRequest(
                "eval",
                "eval",
                prompt,
                [],
                "",
                [],
                [],
                [{"id": "paper", "name": "paper.txt", "text": text}],
                Path(tmp),
                settings,
                None,
            )
            start = time.perf_counter()
            try:
                answer, calls = await fn(req)
            except Exception as exc:
                print(i + 1, fn.__name__, type(exc).__name__, flush=True)
                continue
            sec = time.perf_counter() - start
        ids = sorted(set(map(int, re.findall(r"\bP(\d+)\b", answer))))
        prediction = re.split(r"(?i)\bEvidence\s*[:：]", answer)[0].strip()
        prediction = re.sub(r"(?i)^\s*(?:answer\s*[:：])?", "", prediction).strip()
        row = {
            "id": qa["question_id"],
            "paper": pid,
            "question": qa["question"],
            "agent": fn.__name__,
            "refs": refs,
            "raw": answer,
            "answer": prediction,
            "evidence": [paragraphs[j - 1] for j in ids if 1 <= j <= len(paragraphs)],
            "ids": ids,
            "calls": calls,
            "seconds": sec,
            "usage": usage,
        }
        with out.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(i + 1, fn.__name__, round(sec, 1), answer[:90], flush=True)


def tokens(answer):
    text = answer.lower().translate(str.maketrans("", "", string.punctuation))
    return Counter(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(row):
    answer = tokens(row["answer"])
    evidence = set(row["evidence"])

    def answer_f1(ref):
        gold = tokens(ref["answer"])
        return 2 * sum((gold & answer).values()) / max(1, gold.total() + answer.total())

    def evidence_f1(ref):
        gold = set(ref["evidence"])
        return 2 * len(gold & evidence) / max(1, len(gold) + len(evidence))

    refs = row["refs"]
    best = max(refs, key=evidence_f1)
    gold = set(best["evidence"])
    overlap = len(gold & evidence)
    format_ok = bool(
        re.search(r"(?im)^Evidence\s*[:：]\s*P\d+(?:\s*,\s*P\d+)*\s*$", row["raw"].strip())
    )
    if refs[0]["type"] == "boolean":
        format_ok = format_ok and normalize_boolean(row["answer"])
    counts = sum((Counter(x) for x in row["usage"].values()), Counter())
    return {
        "answer_f1": max(map(answer_f1, refs)),
        "evidence_f1": max(map(evidence_f1, refs)),
        "recall": overlap / len(gold),
        "precision": overlap / max(1, len(row["ids"])),
        "full_coverage": int(gold <= evidence),
        "format": int(format_ok),
        "exact": int(any(answer == tokens(ref["answer"]) for ref in refs)),
        "evidence_hit": int(any(evidence.intersection(ref["evidence"]) for ref in refs)),
        "valid_ids": len(row["evidence"]),
        "ids": len(row["ids"]),
        "seconds": row["seconds"],
        "tools": row["calls"],
        "requests": counts["attempts"],
        "input": counts["input_tokens"],
        "output": counts["output_tokens"],
        "cached": counts["cached_input_tokens"],
    }


def normalize_boolean(answer):
    return answer.strip().lower().rstrip(".") in {"yes", "no"}


def report():
    rows = list(map(json.loads, RESULTS.read_text("utf8").splitlines()))
    for name in ("research", "baseline"):
        results = [score(row) for row in rows if row["agent"] == name]
        print(
            name, len(results), {key: round(sum(r[key] for r in results), 3) for key in results[0]}
        )
    for row in rows:
        scores = score(row)
        print(
            row["paper"],
            row["agent"],
            round(scores["answer_f1"], 3),
            round(scores["evidence_f1"], 3),
            row["answer"][:60],
        )


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        asyncio.run(main())
