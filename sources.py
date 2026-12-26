"""Sources and citations: rank search results, number them for the prompt,
and check the [n] markers that come back in the report."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

# [3] or [3, 7], but not a markdown link such as [3](https://...)
MARKER = re.compile(r"(?P<space>[ \t]*)\[(?P<numbers>\d+(?:\s*,\s*\d+)*)\](?!\()")


class Source(BaseModel):
    query: str  # the search that found it
    title: str
    url: str
    text: str


def is_web_link(url: str) -> bool:
    """False for partial links such as /go/v1/..., which the search library sometimes returns."""
    parts = urlparse(url)
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def rank_sources(sources: list[Source], embed, k: int = 4) -> list[Source]:
    """Keep the k results closest in meaning to the search that found them.

    Ranking happens within each search, so one topic can't crowd out the others.
    `embed` maps a list of strings to a list of vectors.
    """
    ranked, seen = [], set()
    for query in dict.fromkeys(s.query for s in sources):
        group = []
        for s in sources:
            if s.query == query and (s.url, s.text) not in seen:
                seen.add((s.url, s.text))
                group.append(s)
        if not group:
            continue
        scores = cosine_similarity(embed([query]), embed([s.text for s in group]))[0]
        best = sorted(zip(scores, group), key=lambda pair: pair[0], reverse=True)
        ranked += [s for _, s in best[:k]]
    return ranked


def format_sources(sources: list[Source]) -> str:
    """Number the sources from 1 for the prompt. Claude sees the site, not the full link."""
    return "\n\n".join(
        f"[{n}] {s.title} ({urlparse(s.url).netloc})\n{s.text}"
        for n, s in enumerate(sources, start=1)
    )


def clean_citations(report: str, n_sources: int) -> tuple[str, int]:
    """Remove markers that point to no source. Returns (report, number removed)."""
    removed = 0

    def fix(match: re.Match) -> str:
        nonlocal removed
        numbers = [int(n) for n in match["numbers"].split(",")]
        valid = [n for n in numbers if 1 <= n <= n_sources]
        removed += len(numbers) - len(valid)
        return f"{match['space']}[{', '.join(map(str, valid))}]" if valid else ""

    return MARKER.sub(fix, report), removed


def cited_numbers(report: str) -> list[int]:
    return sorted({int(n) for m in MARKER.finditer(report) for n in m["numbers"].split(",")})


def reference_list(report: str, sources: list[Source]) -> str:
    """Build the references from our own data, so a link can't be made up."""
    lines = []
    for n in cited_numbers(report):
        title = re.sub(r"[\[\]\s]+", " ", sources[n - 1].title).strip() or sources[n - 1].url
        lines.append(f"- [{n}] [{title}](<{sources[n - 1].url}>)")
    return "## References\n\n" + "\n".join(lines) if lines else ""


def save_run(query: str, report: str, sources: list[Source], folder: str = "runs") -> Path:
    """Save what the evaluation needs: the report and the exact sources Claude saw."""
    now = datetime.now(timezone.utc)
    path = Path(folder) / f"{now:%Y%m%d-%H%M%S-%f}.json"
    path.parent.mkdir(exist_ok=True)
    run = {
        "query": query,
        "created_at": now.isoformat(),
        "report": report,
        "sources": [{"id": n, **s.model_dump()} for n, s in enumerate(sources, start=1)],
    }
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
