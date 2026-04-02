from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "with",
}


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class AnalyzerConfig:
    remove_stopwords: bool = True
    stem: bool = True


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    title: str
    score: float


class TextAnalyzer:
    def __init__(self, config: AnalyzerConfig) -> None:
        self.config = config

    def analyze(self, text: str) -> list[str]:
        tokens = TOKEN_RE.findall(text.lower())
        out: list[str] = []

        for token in tokens:
            if self.config.remove_stopwords and token in STOP_WORDS:
                continue
            if self.config.stem:
                token = self._simple_stem(token)
            if token:
                out.append(token)

        return out

    def _simple_stem(self, token: str) -> str:
        # Lightweight, dependency-free stemming to support A/B experiments.
        rules = [
            ("ingly", ""),
            ("edly", ""),
            ("ies", "y"),
            ("ing", ""),
            ("ed", ""),
            ("es", ""),
            ("s", ""),
        ]
        for suffix, repl in rules:
            if token.endswith(suffix) and len(token) > len(suffix) + 2:
                token = token[: -len(suffix)] + repl
                break
        return token


class BM25Index:
    def __init__(
        self,
        documents: Iterable[Document],
        analyzer: TextAnalyzer,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents: dict[str, Document] = {}
        self.analyzer = analyzer
        self.k1 = k1
        self.b = b

        self.doc_len: dict[str, int] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.term_doc_freq: dict[str, int] = {}
        self.doc_count = 0
        self.avg_doc_len = 0.0

        self._build(documents)

    def _build(self, documents: Iterable[Document]) -> None:
        total_len = 0

        for doc in documents:
            self.documents[doc.doc_id] = doc
            tokens = self.analyzer.analyze(doc.text)
            token_counts = Counter(tokens)

            self.doc_len[doc.doc_id] = len(tokens)
            total_len += len(tokens)

            for term, tf in token_counts.items():
                self.postings[term][doc.doc_id] = tf

        self.doc_count = len(self.documents)
        self.avg_doc_len = (total_len / self.doc_count) if self.doc_count else 0.0
        self.term_doc_freq = {term: len(postings) for term, postings in self.postings.items()}

    def idf(self, term: str) -> float:
        df = self.term_doc_freq.get(term, 0)
        if df == 0:
            return 0.0
        return math.log1p((self.doc_count - df + 0.5) / (df + 0.5))

    def _term_score(self, *, tf: int, df: int, doc_len: int, qtf: int) -> float:
        if tf <= 0 or df <= 0:
            return 0.0

        idf = math.log1p((self.doc_count - df + 0.5) / (df + 0.5))
        norm_base = 1.0 - self.b
        norm_len = self.b * (doc_len / self.avg_doc_len) if self.avg_doc_len else 0.0
        denom = tf + self.k1 * (norm_base + norm_len)
        tf_weight = (tf * (self.k1 + 1.0)) / denom

        return qtf * idf * tf_weight

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        query_terms = self.analyzer.analyze(query)
        query_counts = Counter(query_terms)
        scores: dict[str, float] = defaultdict(float)

        for term, qtf in query_counts.items():
            postings = self.postings.get(term)
            if not postings:
                continue
            df = self.term_doc_freq[term]
            for doc_id, tf in postings.items():
                scores[doc_id] += self._term_score(
                    tf=tf,
                    df=df,
                    doc_len=self.doc_len[doc_id],
                    qtf=qtf,
                )

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [
            SearchResult(doc_id=doc_id, title=self.documents[doc_id].title, score=score)
            for doc_id, score in ranked[:top_k]
        ]

    def explain(self, query: str, doc_id: str) -> dict[str, object]:
        if doc_id not in self.documents:
            raise ValueError(f"Unknown doc_id: {doc_id}")

        query_terms = self.analyzer.analyze(query)
        query_counts = Counter(query_terms)
        breakdown: list[dict[str, float | int | str]] = []
        total = 0.0
        doc_length = self.doc_len[doc_id]

        for term, qtf in sorted(query_counts.items()):
            postings = self.postings.get(term, {})
            tf = postings.get(doc_id, 0)
            df = self.term_doc_freq.get(term, 0)
            idf = self.idf(term)

            if tf > 0 and df > 0:
                norm_base = 1.0 - self.b
                norm_len = self.b * (doc_length / self.avg_doc_len) if self.avg_doc_len else 0.0
                denom = tf + self.k1 * (norm_base + norm_len)
                tf_weight = (tf * (self.k1 + 1.0)) / denom
                term_score = qtf * idf * tf_weight
            else:
                tf_weight = 0.0
                term_score = 0.0

            total += term_score
            breakdown.append(
                {
                    "term": term,
                    "query_tf": qtf,
                    "doc_tf": tf,
                    "doc_freq": df,
                    "idf": idf,
                    "tf_weight": tf_weight,
                    "term_score": term_score,
                }
            )

        return {
            "doc_id": doc_id,
            "title": self.documents[doc_id].title,
            "doc_len": doc_length,
            "score": total,
            "terms": breakdown,
        }


def default_data_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "mini_wiki_subset.jsonl"


def load_documents(path: Path) -> list[Document]:
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}. Provide --data or create the file."
        )

    documents: list[Document] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        clean = line.strip()
        if not clean:
            continue
        try:
            item = json.loads(clean)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc

        if not {"id", "title", "text"}.issubset(item):
            raise ValueError(f"Line {line_number} is missing one of: id, title, text")

        documents.append(
            Document(doc_id=str(item["id"]), title=str(item["title"]), text=str(item["text"]))
        )

    if not documents:
        raise ValueError(f"No documents loaded from {path}")

    return documents


def print_results(results: list[SearchResult]) -> None:
    if not results:
        print("No documents matched the query.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"{rank:>2}. {result.doc_id} | {result.score:.4f} | {result.title}")


def print_explanation(expl: dict[str, object]) -> None:
    print(
        f"Doc {expl['doc_id']} | score={expl['score']:.4f} | len={expl['doc_len']} | {expl['title']}"
    )
    print("term              qtf  tf  df      idf   tf_wt   term_score")
    print("-" * 66)
    for row in expl["terms"]:
        if not isinstance(row, dict):
            continue
        print(
            f"{str(row['term'])[:16]:16} {int(row['query_tf']):>3} {int(row['doc_tf']):>3} "
            f"{int(row['doc_freq']):>3} {float(row['idf']):>8.4f} "
            f"{float(row['tf_weight']):>7.4f} {float(row['term_score']):>11.4f}"
        )


def compare_rankings(
    documents: list[Document],
    data_path: Path,
    query: str,
    *,
    top_k: int,
) -> None:
    print(f"Query: {query!r}")
    print(f"Data:  {data_path}")
    print()

    configs = [
        ("baseline", AnalyzerConfig(remove_stopwords=True, stem=True), 0.75),
        ("keep_stopwords", AnalyzerConfig(remove_stopwords=False, stem=True), 0.75),
        ("no_stemming", AnalyzerConfig(remove_stopwords=True, stem=False), 0.75),
        ("b=0.0_no_len_norm", AnalyzerConfig(remove_stopwords=True, stem=True), 0.0),
        ("b=1.0_full_len_norm", AnalyzerConfig(remove_stopwords=True, stem=True), 1.0),
    ]

    results_by_name: dict[str, list[SearchResult]] = {}
    indices: dict[str, BM25Index] = {}

    for name, analyzer_cfg, b in configs:
        analyzer = TextAnalyzer(analyzer_cfg)
        index = BM25Index(documents, analyzer, b=b)
        indices[name] = index
        results = index.search(query, top_k=top_k)
        results_by_name[name] = results

        print(f"[{name}]")
        print_results(results)
        print()

    baseline = results_by_name["baseline"]
    if len(baseline) >= 2:
        doc_a = baseline[0].doc_id
        doc_b = baseline[1].doc_id
        base_index = indices["baseline"]
        expl_a = base_index.explain(query, doc_a)
        expl_b = base_index.explain(query, doc_b)
        term_scores_a = {
            str(term_row["term"]): float(term_row["term_score"])
            for term_row in expl_a["terms"]
            if isinstance(term_row, dict)
        }
        term_scores_b = {
            str(term_row["term"]): float(term_row["term_score"])
            for term_row in expl_b["terms"]
            if isinstance(term_row, dict)
        }
        winning_terms = sorted(
            (
                (term, term_scores_a.get(term, 0.0) - term_scores_b.get(term, 0.0))
                for term in set(term_scores_a) | set(term_scores_b)
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        print(f"Why BM25 ranks {doc_a} above {doc_b} (baseline):")
        print(
            f"- Score({doc_a})={expl_a['score']:.4f}, Score({doc_b})={expl_b['score']:.4f}."
        )
        if winning_terms:
            top_term, gap = winning_terms[0]
            print(f"- Biggest separator term: '{top_term}' (score gap {gap:.4f}).")
        print()

    baseline_index = indices["baseline"]
    baseline_terms = Counter(baseline_index.analyzer.analyze(query))
    if baseline_terms:
        print("Query-term IDF in baseline (rare terms have higher IDF):")
        idf_rows = sorted(
            (
                (
                    term,
                    baseline_index.idf(term),
                    baseline_index.term_doc_freq.get(term, 0),
                )
                for term in baseline_terms
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        for term, idf, df in idf_rows:
            print(f"- {term}: idf={idf:.4f}, df={df}")
        print()

    def top_doc(name: str) -> str:
        rows = results_by_name[name]
        return rows[0].doc_id if rows else "none"

    print("Effect summaries:")
    print(
        f"- Stop words kept: top-1 {top_doc('baseline')} -> {top_doc('keep_stopwords')}."
    )
    print(f"- No stemming: top-1 {top_doc('baseline')} -> {top_doc('no_stemming')}.")
    print(
        "- Rare terms dominate: highest-IDF query terms above have the strongest per-match impact."
    )
    print(
        f"- Length normalization: top-1 b=0.0 is {top_doc('b=0.0_no_len_norm')}, b=1.0 is {top_doc('b=1.0_full_len_norm')}."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mini BM25 search engine over a small Wikipedia-style dump subset"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_shared_args(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("query", help="query text")
        cmd.add_argument("--data", type=Path, default=default_data_path())
        cmd.add_argument("--top-k", type=int, default=5)
        cmd.add_argument("--k1", type=float, default=1.5)
        cmd.add_argument("--b", type=float, default=0.75)
        cmd.add_argument("--keep-stopwords", action="store_true")
        cmd.add_argument("--no-stem", action="store_true")

    search_cmd = subparsers.add_parser("search", help="Run BM25 search")
    add_shared_args(search_cmd)

    explain_cmd = subparsers.add_parser("explain", help="Explain BM25 score for a document")
    add_shared_args(explain_cmd)
    explain_cmd.add_argument("--doc-id", help="target document id (defaults to top result)")

    compare_cmd = subparsers.add_parser(
        "compare",
        help="Run baseline and experiment variants to study BM25 behavior",
    )
    compare_cmd.add_argument("query", help="query text")
    compare_cmd.add_argument("--data", type=Path, default=default_data_path())
    compare_cmd.add_argument("--top-k", type=int, default=5)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    documents = load_documents(args.data)

    if args.command == "compare":
        compare_rankings(documents, args.data, args.query, top_k=args.top_k)
        return

    analyzer_cfg = AnalyzerConfig(
        remove_stopwords=not args.keep_stopwords,
        stem=not args.no_stem,
    )
    analyzer = TextAnalyzer(analyzer_cfg)
    index = BM25Index(documents, analyzer, k1=args.k1, b=args.b)

    if args.command == "search":
        print_results(index.search(args.query, top_k=args.top_k))
        return

    if args.command == "explain":
        target_doc_id = args.doc_id
        if not target_doc_id:
            results = index.search(args.query, top_k=1)
            if not results:
                print("No documents matched the query.")
                return
            target_doc_id = results[0].doc_id

        explanation = index.explain(args.query, target_doc_id)
        print_explanation(explanation)
        return

    parser.error(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
