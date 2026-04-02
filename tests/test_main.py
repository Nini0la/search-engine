from pathlib import Path

import pytest

from main import AnalyzerConfig, BM25Index, TextAnalyzer, load_documents


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "mini_wiki_subset.jsonl"


def build_index(*, remove_stopwords: bool = True, stem: bool = True, b: float = 0.75) -> BM25Index:
    docs = load_documents(DATA_PATH)
    analyzer = TextAnalyzer(AnalyzerConfig(remove_stopwords=remove_stopwords, stem=stem))
    return BM25Index(docs, analyzer, b=b)


def test_stopwords_removed_when_enabled() -> None:
    analyzer = TextAnalyzer(AnalyzerConfig(remove_stopwords=True, stem=False))
    tokens = analyzer.analyze("the search of index")
    assert tokens == ["search", "index"]


def test_stopwords_kept_when_disabled() -> None:
    analyzer = TextAnalyzer(AnalyzerConfig(remove_stopwords=False, stem=False))
    tokens = analyzer.analyze("the search of index")
    assert tokens == ["the", "search", "of", "index"]


def test_stemming_can_be_disabled() -> None:
    with_stem = TextAnalyzer(AnalyzerConfig(remove_stopwords=True, stem=True))
    without_stem = TextAnalyzer(AnalyzerConfig(remove_stopwords=True, stem=False))

    assert with_stem.analyze("connected connecting") == ["connect", "connect"]
    assert without_stem.analyze("connected connecting") == ["connected", "connecting"]


def test_rare_terms_have_higher_idf() -> None:
    index = build_index()
    assert index.idf("invert") > index.idf("search")


def test_length_normalization_changes_ranking() -> None:
    query = "search index"
    no_len_norm = build_index(b=0.0)
    full_len_norm = build_index(b=1.0)

    top_no_norm = no_len_norm.search(query, top_k=2)
    top_full_norm = full_len_norm.search(query, top_k=2)

    # Long doc D9 can win without length normalization; short D10 wins with strong normalization.
    assert top_no_norm[0].doc_id == "D9"
    assert top_full_norm[0].doc_id == "D10"


def test_explain_score_matches_term_sum() -> None:
    index = build_index()
    doc_id = index.search("inverted index search", top_k=1)[0].doc_id
    expl = index.explain("inverted index search", doc_id)

    assert isinstance(expl["terms"], list)
    term_sum = sum(float(term["term_score"]) for term in expl["terms"])
    assert float(expl["score"]) == pytest.approx(term_sum, rel=1e-9, abs=1e-12)


def test_load_documents_returns_expected_subset_size() -> None:
    docs = load_documents(DATA_PATH)
    assert len(docs) == 12
