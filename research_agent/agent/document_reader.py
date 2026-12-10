"""Track the document windows a single agent role has already received."""

import re


class DocumentReader:
    def __init__(self, max_windows: int | None = None):
        self.max_windows = max_windows
        self.ranges: dict[str, list[tuple[int, int]]] = {}
        self.empty_reads = 0

    @property
    def limit_reached(self) -> bool:
        return self.max_windows is not None and (
            sum(len(ranges) for ranges in self.ranges.values()) >= self.max_windows
        )

    def next_unread(self, document_id: str, offset: int) -> int:
        for start, end in self.ranges.get(document_id, ()):
            if start > offset:
                break
            offset = max(offset, end)
        return offset

    def closed(self, documents: list[dict]) -> bool:
        return self.closure_reason(documents) is not None

    def closure_reason(self, documents: list[dict]) -> str | None:
        if documents and all(self.next_unread(d["id"], 0) >= len(d["text"]) for d in documents):
            return "all_read"
        if self.limit_reached:
            return "window_limit"
        if self.empty_reads >= 3:
            return "no_progress"
        return None

    def read(self, document: dict, args: dict, window: int) -> dict:
        document_id, text = document["id"], document["text"]
        total = len(text)
        offset = min(total, max(0, args.get("offset", 0)))
        query = args.get("find", "")
        anchor = None
        if query:
            match = re.compile(re.escape(query), re.IGNORECASE).search(text, offset)
            if match is not None:
                anchor = match.start()
                offset = max(0, anchor - min(window // 3, 1000))

        ranges = self.ranges.setdefault(document_id, [])
        if anchor is not None:
            offset = max(offset, max((end for _, end in ranges if end <= anchor), default=0))
        start = self.next_unread(document_id, offset)
        end = min(start + window, total)
        # Leave already-read ranges out of the next excerpt, including overlapping reads.
        end = min(end, next((left for left, _ in ranges if left >= start), end))
        result = {
            "document_id": document_id,
            "name": document["name"],
            "total_characters": total,
        }
        if query and anchor is None:
            self.empty_reads += 1
            return {
                **result,
                "found": False,
                "notice": "未找到关键词，可换一个关键词或基于已有内容作答。",
            }
        if (anchor is not None and self.next_unread(document_id, anchor) > anchor) or start >= end:
            self.empty_reads += 1
            return {
                **result,
                "notice": "该位置没有新正文。优先使用已读片段；确有缺口时再续读。",
                "next_offset": start if start < total else None,
                "has_more": start < total,
            }

        self.empty_reads = 0
        ranges.append((start, end))
        ranges.sort()
        next_offset = self.next_unread(document_id, end)
        return {
            **result,
            "text": text[start:end],
            "offset": start,
            "next_offset": next_offset if next_offset < total else None,
            "has_more": next_offset < total,
        }
