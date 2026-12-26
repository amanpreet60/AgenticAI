import json

from sources import (
    Source, cited_numbers, clean_citations, format_sources, is_web_link, rank_sources, reference_list, save_run,
)


def make(text, query="revenue", url=None):
    return Source(query=query, title=f"About {text}", url=url or f"https://example.com/{text}", text=text)


def embed(texts):
    """Stand-in for MiniLM: 2-D vectors where 'revenue...' points one way and the rest another."""
    return [[1.0, 0.1 * len(t)] if t.startswith("revenue") else [0.1, 1.0] for t in texts]


def test_only_full_web_links_are_usable():
    assert is_web_link("https://example.com/page")
    for bad in ["/go/v1/AcYCCXzp", "", "javascript:alert(1)", "https://"]:
        assert not is_web_link(bad)


def test_ranking_keeps_best_results_first():
    ranked = rank_sources([make("weather"), make("revenue up")], embed, k=1)
    assert [s.text for s in ranked] == ["revenue up"]


def test_every_search_keeps_its_own_results():
    found = [make(f"revenue {i}") for i in range(5)] + [make("fine", query="regulation")]
    ranked = rank_sources(found, embed, k=2)
    assert [s.query for s in ranked] == ["revenue", "revenue", "regulation"]


def test_same_result_from_two_searches_is_kept_once():
    found = [make("revenue"), make("revenue", query="funding")]
    assert len(rank_sources(found, embed)) == 1


def test_sources_are_numbered_from_one():
    assert format_sources([make("a"), make("b")]).startswith("[1] About a (example.com)\na\n\n[2]")


def test_unknown_citations_are_removed():
    report, removed = clean_citations("Up 5% [2]. Down [9]. Flat [1, 7]. Zero [0].", n_sources=2)
    assert report == "Up 5% [2]. Down. Flat [1]. Zero."
    assert removed == 3


def test_markdown_links_are_not_citations():
    text = "See [3](https://example.com)."
    assert clean_citations(text, n_sources=1) == (text, 0)
    assert cited_numbers(text) == []


def test_references_list_only_cited_sources():
    refs = reference_list("Claim [2].", [make("a"), make("b")])
    assert refs == "## References\n\n- [2] [About b](<https://example.com/b>)"
    assert reference_list("No citations.", [make("a")]) == ""


def test_saved_run_keeps_source_numbers(tmp_path):
    path = save_run("Tesla", "Claim [2].", [make("a"), make("b")], folder=tmp_path / "runs")
    run = json.loads(path.read_text(encoding="utf-8"))
    assert run["report"] == "Claim [2]."
    assert [(s["id"], s["text"]) for s in run["sources"]] == [(1, "a"), (2, "b")]
