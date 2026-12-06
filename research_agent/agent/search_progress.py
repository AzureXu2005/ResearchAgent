"""Identify the same paper returned by different queries or providers."""

import re
from urllib.parse import parse_qsl, urlencode, urlsplit


def source_keys(source: dict) -> set[str]:
    keys = set()
    url = str(source.get("url") or "")
    try:
        parts = urlsplit(url)
    except ValueError:
        parts = urlsplit("")
    host = parts.netloc.casefold().removeprefix("www.")
    if host:
        query = urlencode(
            sorted(
                (key, value)
                for key, value in parse_qsl(parts.query, keep_blank_values=True)
                if not key.casefold().startswith("utm_") and key not in {"fbclid", "gclid"}
            )
        )
        keys.add(f"url:{host}{parts.path.rstrip('/')}?{query}")
    doi = str(source.get("doi") or (parts.path.lstrip("/") if host == "doi.org" else ""))
    if doi:
        keys.add("doi:" + doi.casefold().removeprefix("https://doi.org/").strip())
    if host == "arxiv.org":
        match = re.fullmatch(r"/(?:abs|pdf)/(.+?)(?:v\d+)?(?:\.pdf)?/?", parts.path)
        if match:
            keys.add("arxiv:" + match[1].casefold())
    title = "".join(c for c in str(source.get("title") or "").casefold() if c.isalnum())
    if len(title) >= 12:
        keys.add("title:" + title)
    return keys
