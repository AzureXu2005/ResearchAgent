"""Validate source excerpts and align experiments without inferring missing conditions."""

import re
from urllib.parse import quote, urlsplit

_CITATION = re.compile(r"\[\[(S\d+)\|([^\n]{1,360}?)\]\]")
_NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?")
_CITED_VALUE = re.compile(r"(?<![\d.])([+-]?(?:\d+\.\d+%?|\d+%))\s*$")
_CONDITIONS = ("dataset", "split", "protocol", "metric", "unit")


def _plain(text: str) -> str:
    return " ".join(text.split())


def _contains_number(text: str, value: str) -> bool:
    return value in _NUMBER.findall(re.sub(r"\s+%", "%", text))


def _md(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]<>|~$])", r"\\\1", _plain(text))


def _source(tools, source_id):
    return next((
        item for item in tools.sources.values()
        if item.get("source_id") == source_id
        and item.get("assessment", {}).get("relevance") != "excluded"
    ), None)


def _match(source, excerpt):
    if not source or not isinstance(excerpt, str) or not 4 <= len(excerpt.strip()) <= 360:
        return None
    pattern = r"\s+".join(map(re.escape, excerpt.split()))
    return re.search(pattern, str(source.get("text", "")))


def _citation(tools, source_id, excerpt):
    source = _source(tools, source_id)
    match = _match(source, excerpt)
    if not match:
        return f"（{source_id} 引文未核实）"
    page = source.get("page")
    doc_id = source.get("document_id")
    if doc_id and isinstance(page, str) and page.startswith("offset:"):
        doc = next((d for d in tools.request.documents if d["id"] == doc_id), {})
        offset = int(page.split(":")[1])
        page = next((
            number for start, end, number in doc.get("page_ranges", [])
            if start <= offset + match.start() and offset + match.end() <= end
        ), None)
    label = source_id
    url = ""
    if doc_id and isinstance(page, int) and page > 0:
        label += f" · 第 {page} 页"
        url = f"/api/documents/{quote(doc_id, safe='')}/pages/{page}"
    elif not doc_id:
        candidate = source.get("url", "")
        try:
            parsed = urlsplit(candidate)
            if parsed.scheme in {"http", "https"} and parsed.hostname:
                url = quote(candidate, safe=":/?#%&=+@,;")
        except ValueError:
            pass
    if url:
        if "#" not in url:
            fragment = quote(_plain(match.group()), safe="").replace("-", "%2D")
            url += "#:~:text=" + fragment
        label = f"[{label}]({url})"
    return f"{label}「{_md(match.group())}」"


def validate_findings(items, tools):
    rows = []
    if not isinstance(items, list):
        return rows
    for item in items[:16]:
        if not isinstance(item, dict):
            continue
        dimension, source_id = item.get("dimension"), item.get("source_id")
        if not isinstance(dimension, str) or not 1 <= len(dimension.strip()) <= 40:
            continue
        if not isinstance(source_id, str) or not re.fullmatch(r"S\d+", source_id):
            continue
        match = _match(_source(tools, source_id), item.get("quote"))
        if match:
            row = {"dimension": _plain(dimension), "source_id": source_id, "quote": _plain(match.group())}
            if row not in rows:
                rows.append(row)
    return rows


def validate_experiments(items, tools):
    """Accept only reported values and conditions found in the retrieved material."""
    rows = []
    if not isinstance(items, list):
        return rows
    for item in items[:16]:
        if not isinstance(item, dict):
            continue
        source_id = item.get("source_id")
        if not isinstance(source_id, str) or not re.fullmatch(r"S\d+", source_id):
            continue
        source = _source(tools, source_id)
        excerpt = item.get("quote")
        match = _match(source, excerpt)
        value = item.get("value")
        if not match or not isinstance(value, str) or not _NUMBER.fullmatch(value):
            continue
        if not _contains_number(match.group(), value):
            continue
        text = _plain(source["text"])
        row = {"source_id": source_id, "quote": _plain(excerpt), "value": value}
        for field in _CONDITIONS:
            raw = item.get(field)
            condition = _plain(raw) if isinstance(raw, str) else ""
            if not 0 < len(condition) <= 100:
                row[field] = ""
                continue
            # Avoid treating a substring such as "test" in "pretest" as a split.
            pattern = r"(?<![a-zA-Z0-9])" + re.escape(condition) + r"(?![a-zA-Z0-9])"
            row[field] = condition if re.search(pattern, text) else ""
        if not row["metric"] or row["metric"] not in _plain(match.group()):
            continue
        if value.endswith("%"):
            row["unit"] = "%"
        elif not row["unit"] and row["metric"].casefold() in {"auroc", "auc", "f1", "auprc"}:
            row["unit"] = "原值"
        if row not in rows:
            rows.append(row)
    return rows


def _findings_table(reports, tools):
    dimensions = {}
    for report in reports:
        for row in validate_findings(report.get("findings"), tools):
            group = dimensions.setdefault(row["dimension"], [])
            if row not in group:
                group.append(row)
    if not dimensions:
        return ""
    table = ["### 关键差异与原文", "", "| 维度 | 来源 | 原文 |", "| --- | --- | --- |"]
    for dimension, group in dimensions.items():
        for row in group:
            source = _source(tools, row["source_id"])
            title = source.get("title") or source.get("name") or row["source_id"]
            citation = _citation(tools, row["source_id"], row["quote"])
            table.append(f"| {_md(dimension)} | {_md(title[:100])} | {citation} |")
    return "\n\n" + "\n".join(table)


def _comparison_table(reports, tools):
    rows = []
    for report in reports:
        for row in validate_experiments(report.get("experiments"), tools):
            if row not in rows:
                rows.append(row)
    if not rows:
        return ""
    conditions = {tuple(row[field] for field in _CONDITIONS) for row in rows}
    table = [
        "### 实验对照",
        "",
        "| 来源 | 数据集 | 划分 | 评测协议 | 指标 | 单位 | 数值 | 原文 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        key = tuple(row[field] for field in _CONDITIONS)
        source = _source(tools, row["source_id"])
        title = source.get("title") or source.get("name") or row["source_id"]
        cells = [_md(title[:100]), *(_md(v) or "—" for v in key), row["value"]]
        cells.append(_citation(tools, row["source_id"], row["quote"]))
        table.append("| " + " | ".join(cells) + " |")
    if len(rows) > 1 and (len(conditions) > 1 or any("" in key for key in conditions)):
        table.extend(["", "部分实验的评测条件不同或信息不完整，数值不宜直接比较。"])
    return "\n\n" + "\n".join(table)


def _render_citations(answer, tools):
    parts = []
    start = 0
    for marker in _CITATION.finditer(answer):
        source_id, excerpt = marker.groups()
        claim = answer[start:marker.start()]
        value = _CITED_VALUE.search(claim)
        if value:
            match = _match(_source(tools, source_id), excerpt)
            if not match or not _contains_number(match.group(), value[1]):
                claim = claim[:value.start()] + "（数值待核实）"
        parts.extend([claim, _citation(tools, source_id, excerpt)])
        start = marker.end()
    return "".join(parts) + answer[start:]


def render_evidence(answer, tools):
    answer = _render_citations(answer, tools)
    if tools.request.task:
        reports = [r for r in tools.request.task.reports if r.get("status") != "needs_review"]
        answer += _findings_table(reports, tools)
        answer += _comparison_table(reports, tools)
    return answer
