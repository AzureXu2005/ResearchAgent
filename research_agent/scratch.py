"""Bounded, portable text workspace. Commands are implemented without a shell."""

import os
import re
import stat
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

SCRATCH_TOOLS = {"read_file", "write_file", "bash"}
COMMANDS = ("ls", "head", "tail", "grep", "wc", "sort", "uniq")
MAX_FILE_BYTES = 64 * 1024
MAX_FILES = 16
MAX_CALLS = 12
_WINDOW = 8000
_FILENAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\.(txt|md|csv|tsv|json|jsonl|bib)", re.I)
_DEVICE = re.compile(r"con|prn|aux|nul|(?:com|lpt)[0-9]", re.I)
_ID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")


def _is_kind(path: Path, predicate) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return (
        predicate(info.st_mode)
        and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        and (not stat.S_ISREG(info.st_mode) or info.st_nlink == 1)
    )


def _filename_ok(name: str) -> bool:
    return bool(_FILENAME.fullmatch(name) and not _DEVICE.fullmatch(name.split(".")[0]))


class ScratchSpace:
    def __init__(self, workspace: Path):
        self.root = workspace.absolute() / "scratch"

    def exists(self):
        return _is_kind(self.root, stat.S_ISDIR) and self.root.resolve() == self.root

    def touch(self):
        """Keep scratch files while new requests are submitted in this conversation."""
        if self.exists():
            os.utime(self.root, None)

    def files(self):
        if not self.exists():
            return []
        return sorted(
            entry.name
            for entry in self.root.iterdir()
            if _filename_ok(entry.name) and _is_kind(entry, stat.S_ISREG)
        )

    def path(self, name: str):
        if not _filename_ok(name):
            raise ValueError("请使用临时文本文件名，如 papers.tsv。文件名不可包含路径。")
        if self.root.parent.resolve() != self.root.parent:
            raise ValueError("会话临时目录不可用。")
        self.root.mkdir(mode=0o700, exist_ok=True)
        if not self.exists():
            raise ValueError("会话临时目录不可用。")
        path = self.root / name
        if (path.exists() or path.is_symlink()) and not _is_kind(path, stat.S_ISREG):
            raise ValueError("只能访问普通临时文件。")
        return path

    def read(self, name: str):
        path = self.path(name)
        try:
            with path.open("rb") as stream:
                data = stream.read(MAX_FILE_BYTES + 1)
        except FileNotFoundError:
            raise ValueError("临时文件不存在或已过期。") from None
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("临时文件超过 64 KiB。")
        self.touch()
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("只支持 UTF-8 文本。") from None

    def write(self, name: str, content: str):
        if "\x00" in content:
            raise ValueError("只支持文本，不能写入二进制文件。")
        data = content.encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("每个临时文件最多 64 KiB。")
        path = self.path(name)
        if not path.exists() and len(self.files()) >= MAX_FILES:
            raise ValueError("本会话最多保留 16 个临时文件，可以覆盖已有文件。")
        with NamedTemporaryFile(dir=self.root, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(data)
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        self.touch()
        return {"name": name, "bytes_written": len(data)}

    def run(self, operation: str, **args):
        if operation == "write_file":
            return self.write(args["name"], args["content"])
        if operation == "read_file":
            offset = args.get("offset", 0)
            return {
                "name": args["name"],
                "offset": offset,
                **window(self.read(args["name"]), offset),
            }

        command = args["command"]
        if command == "ls":
            return {"files": self.files()}
        if command not in COMMANDS:
            raise ValueError("该命令不可用；允许 ls、head、tail、grep、wc、sort 和 uniq。")
        text = self.read(args.get("name", ""))
        lines = text.splitlines()
        if command == "wc":
            return {"lines": len(lines), "words": len(text.split()), "characters": len(text)}
        if command == "sort":
            lines.sort()
        elif command == "uniq":
            lines = list(dict.fromkeys(lines))
        elif command == "grep":
            query = args.get("query", "").strip().casefold()
            if not query:
                raise ValueError("grep 需要 query，按字面文本匹配。")
            lines = [line for line in lines if query in line.casefold()]
        limit = args.get("limit", 20)
        selected = lines[-limit:] if command == "tail" else lines[:limit]
        if destination := args.get("output"):
            saved = selected if command in {"head", "tail"} else lines
            return {"lines_matched": len(lines), **self.write(destination, "\n".join(saved))}
        output = window("\n".join(selected))
        return {
            **output,
            "lines_matched": len(lines),
            "has_more": len(lines) > len(selected) or output["has_more"],
        }


def window(text: str, offset: int = 0):
    return {
        "text": text[offset : offset + _WINDOW],
        "characters": len(text),
        "has_more": len(text) > offset + _WINDOW,
    }


def prune_scratch(workspaces: Path, retention_days: int, active: set[tuple[str, str]]) -> int:
    """Only remove flat scratch entries under owned conversation directories."""
    cutoff = time.time() - retention_days * 86400
    removed = 0
    if not _is_kind(workspaces, stat.S_ISDIR):
        return removed
    for user in workspaces.iterdir():
        if not _ID.fullmatch(user.name) or not _is_kind(user, stat.S_ISDIR):
            continue
        for conversation in user.iterdir():
            if not _ID.fullmatch(conversation.name) or not _is_kind(conversation, stat.S_ISDIR):
                continue
            scratch = conversation / "scratch"
            if (user.name, conversation.name) in active or not _is_kind(scratch, stat.S_ISDIR):
                continue
            if scratch.stat().st_mtime >= cutoff:
                continue
            # No recursive traversal. Unexpected entries stay for operator inspection.
            for entry in scratch.iterdir():
                if _is_kind(entry, stat.S_ISREG) and (
                    _filename_ok(entry.name)
                    or (entry.name.startswith("tmp") and entry.suffix == ".tmp")
                ):
                    entry.unlink()
                    removed += 1
            if not any(scratch.iterdir()):
                scratch.rmdir()
    return removed
