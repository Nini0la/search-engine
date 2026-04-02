from __future__ import annotations

import argparse
import html
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from main import AnalyzerConfig, BM25Index, TextAnalyzer, load_documents


def _checked(query: dict[str, str], key: str) -> str:
    return "checked" if query.get(key) == "on" else ""


def _h(value: object) -> str:
    return html.escape(str(value), quote=True)


def _to_float(query: dict[str, str], key: str, default: float) -> float:
    raw = query.get(key, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _to_int(query: dict[str, str], key: str, default: int) -> int:
    raw = query.get(key, "")
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def _compare_sections(documents, query_text: str, top_k: int) -> str:
    configs = [
        ("baseline", AnalyzerConfig(remove_stopwords=True, stem=True), 0.75),
        ("keep_stopwords", AnalyzerConfig(remove_stopwords=False, stem=True), 0.75),
        ("no_stemming", AnalyzerConfig(remove_stopwords=True, stem=False), 0.75),
        ("b=0.0_no_len_norm", AnalyzerConfig(remove_stopwords=True, stem=True), 0.0),
        ("b=1.0_full_len_norm", AnalyzerConfig(remove_stopwords=True, stem=True), 1.0),
    ]

    indices: dict[str, BM25Index] = {}
    tables: list[str] = []
    top_docs: dict[str, str] = {}

    for name, analyzer_cfg, b in configs:
        analyzer = TextAnalyzer(analyzer_cfg)
        index = BM25Index(documents, analyzer, b=b)
        indices[name] = index
        results = index.search(query_text, top_k=top_k)
        top_docs[name] = results[0].doc_id if results else "none"

        rows_html = "".join(
            (
                "<tr>"
                f"<td>{rank}</td>"
                f"<td><code>{_h(item.doc_id)}</code></td>"
                f"<td>{_h(item.title)}</td>"
                f"<td>{item.score:.4f}</td>"
                "</tr>"
            )
            for rank, item in enumerate(results, start=1)
        )
        if not rows_html:
            rows_html = "<tr><td colspan='4'>No results</td></tr>"

        tables.append(
            f"""
            <section class=\"card\">
              <h3>{_h(name)}</h3>
              <table>
                <thead><tr><th>#</th><th>Doc ID</th><th>Title</th><th>Score</th></tr></thead>
                <tbody>{rows_html}</tbody>
              </table>
            </section>
            """
        )

    baseline_index = indices["baseline"]
    baseline_rows = baseline_index.search(query_text, top_k=2)

    why_html = ""
    if len(baseline_rows) >= 2:
        a = baseline_rows[0].doc_id
        b = baseline_rows[1].doc_id
        expl_a = baseline_index.explain(query_text, a)
        expl_b = baseline_index.explain(query_text, b)
        terms_a = {
            str(row["term"]): float(row["term_score"])
            for row in expl_a["terms"]
            if isinstance(row, dict)
        }
        terms_b = {
            str(row["term"]): float(row["term_score"])
            for row in expl_b["terms"]
            if isinstance(row, dict)
        }
        winning = sorted(
            (
                (term, terms_a.get(term, 0.0) - terms_b.get(term, 0.0))
                for term in set(terms_a) | set(terms_b)
            ),
            key=lambda x: x[1],
            reverse=True,
        )
        top_term = winning[0][0] if winning else "n/a"
        gap = winning[0][1] if winning else 0.0
        why_html = (
            "<li>"
            f"Why A > B: <code>{_h(a)}</code> ({float(expl_a['score']):.4f}) outranks "
            f"<code>{_h(b)}</code> ({float(expl_b['score']):.4f}). "
            f"Biggest separator term: <code>{_h(top_term)}</code> ({gap:.4f})."
            "</li>"
        )

    query_terms = Counter(baseline_index.analyzer.analyze(query_text))
    idf_rows = sorted(
        (
            (
                term,
                baseline_index.idf(term),
                baseline_index.term_doc_freq.get(term, 0),
            )
            for term in query_terms
        ),
        key=lambda x: x[1],
        reverse=True,
    )

    idf_html = "".join(
        f"<li><code>{_h(term)}</code> idf={idf:.4f}, df={df}</li>"
        for term, idf, df in idf_rows
    )
    if not idf_html:
        idf_html = "<li>No query terms after analysis.</li>"

    summary = f"""
    <section class=\"card\">
      <h3>Interpretation</h3>
      <ul>
        {why_html}
        <li>Stop words effect: baseline top-1 <code>{_h(top_docs['baseline'])}</code> -> keep_stopwords top-1 <code>{_h(top_docs['keep_stopwords'])}</code>.</li>
        <li>Stemming effect: baseline top-1 <code>{_h(top_docs['baseline'])}</code> -> no_stemming top-1 <code>{_h(top_docs['no_stemming'])}</code>.</li>
        <li>Length normalization effect: b=0.0 top-1 <code>{_h(top_docs['b=0.0_no_len_norm'])}</code> vs b=1.0 top-1 <code>{_h(top_docs['b=1.0_full_len_norm'])}</code>.</li>
        <li>Rare terms dominate via IDF (higher means rarer):</li>
      </ul>
      <ul>{idf_html}</ul>
    </section>
    """

    return summary + "".join(tables)


def _render_page(documents, query: dict[str, str]) -> str:
    query_text = query.get("q", "")
    mode = query.get("mode", "search")
    top_k = _to_int(query, "top_k", 5)

    k1 = _to_float(query, "k1", 1.5)
    b = _to_float(query, "b", 0.75)
    keep_stopwords = query.get("keep_stopwords") == "on"
    no_stem = query.get("no_stem") == "on"

    analyzer_cfg = AnalyzerConfig(remove_stopwords=not keep_stopwords, stem=not no_stem)
    analyzer = TextAnalyzer(analyzer_cfg)
    index = BM25Index(documents, analyzer, k1=k1, b=b)

    results_html = ""
    info = (
        f"<span>{len(documents)} docs loaded</span>"
        f"<span>avg_len={index.avg_doc_len:.2f}</span>"
        f"<span>k1={index.k1:.2f}, b={index.b:.2f}</span>"
    )

    if query_text.strip():
        if mode == "search":
            rows = index.search(query_text, top_k=top_k)
            body = "".join(
                (
                    "<tr>"
                    f"<td>{rank}</td>"
                    f"<td><code>{_h(row.doc_id)}</code></td>"
                    f"<td>{_h(row.title)}</td>"
                    f"<td>{row.score:.4f}</td>"
                    "</tr>"
                )
                for rank, row in enumerate(rows, start=1)
            )
            if not body:
                body = "<tr><td colspan='4'>No results</td></tr>"
            results_html = f"""
            <section class=\"card\">
              <h2>Search Results</h2>
              <table>
                <thead><tr><th>#</th><th>Doc ID</th><th>Title</th><th>Score</th></tr></thead>
                <tbody>{body}</tbody>
              </table>
            </section>
            """

        elif mode == "explain":
            doc_id = query.get("doc_id", "")
            if not doc_id:
                top = index.search(query_text, top_k=1)
                doc_id = top[0].doc_id if top else ""

            if doc_id:
                try:
                    expl = index.explain(query_text, doc_id)
                    rows = "".join(
                        (
                            "<tr>"
                            f"<td><code>{_h(term['term'])}</code></td>"
                            f"<td>{int(term['query_tf'])}</td>"
                            f"<td>{int(term['doc_tf'])}</td>"
                            f"<td>{int(term['doc_freq'])}</td>"
                            f"<td>{float(term['idf']):.4f}</td>"
                            f"<td>{float(term['tf_weight']):.4f}</td>"
                            f"<td>{float(term['term_score']):.4f}</td>"
                            "</tr>"
                        )
                        for term in expl["terms"]
                        if isinstance(term, dict)
                    )
                    results_html = f"""
                    <section class=\"card\">
                      <h2>Explain: <code>{_h(doc_id)}</code> ({_h(expl['title'])})</h2>
                      <p>score={float(expl['score']):.4f}, doc_len={int(expl['doc_len'])}</p>
                      <table>
                        <thead>
                          <tr>
                            <th>Term</th><th>qtf</th><th>tf</th><th>df</th><th>idf</th><th>tf_wt</th><th>term_score</th>
                          </tr>
                        </thead>
                        <tbody>{rows}</tbody>
                      </table>
                    </section>
                    """
                except ValueError as exc:
                    results_html = f"<section class='card'><h2>Explain</h2><p>{_h(exc)}</p></section>"
            else:
                results_html = "<section class='card'><h2>Explain</h2><p>No matching document.</p></section>"

        elif mode == "compare":
            results_html = _compare_sections(documents, query_text, top_k)

    return f"""
<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Mini Wiki BM25 UI</title>
  <style>
    :root {{
      --bg: #f5f2ea;
      --paper: #fffdf8;
      --ink: #212022;
      --muted: #6e665d;
      --accent: #0e6b52;
      --accent-2: #ca7d1f;
      --line: #ddd4c8;
      --shadow: 0 16px 30px rgba(40, 32, 16, 0.08);
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at 10% 10%, #fdf7e8 0%, transparent 35%),
        radial-gradient(circle at 90% 20%, #e9f6f1 0%, transparent 36%),
        linear-gradient(170deg, #f6f1e8 0%, #f1ede4 100%);
      font-family: "Palatino Linotype", "Book Antiqua", Palatino, serif;
      min-height: 100vh;
      animation: pageIn 420ms ease-out;
    }}

    @keyframes pageIn {{
      from {{ opacity: 0; transform: translateY(6px); }}
      to {{ opacity: 1; transform: translateY(0); }}
    }}

    .wrap {{
      max-width: 1040px;
      margin: 0 auto;
      padding: 28px 16px 40px;
    }}

    .hero {{
      background: linear-gradient(135deg, #fff8ee 0%, #f0faf7 100%);
      border: 1px solid #efe5d6;
      border-radius: 18px;
      padding: 20px;
      box-shadow: var(--shadow);
    }}

    h1 {{
      margin: 0 0 8px;
      font-size: clamp(1.7rem, 3vw, 2.3rem);
      letter-spacing: 0.4px;
    }}

    .sub {{
      margin: 0;
      color: var(--muted);
      font-size: 1rem;
    }}

    form {{
      margin-top: 16px;
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
    }}

    .row {{
      display: grid;
      gap: 10px;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      align-items: center;
    }}

    .row > * {{
      min-width: 0;
    }}

    .q {{ grid-column: span 12; }}
    .mode {{ grid-column: span 4; }}
    .topk {{ grid-column: span 2; }}
    .docid {{ grid-column: span 3; }}
    .k1 {{ grid-column: span 1; }}
    .b {{ grid-column: span 1; }}
    .go {{ grid-column: span 1; justify-self: end; }}

    input[type=\"text\"],
    input[type=\"number\"],
    select {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: var(--paper);
      color: var(--ink);
      padding: 10px 11px;
      font-size: 0.95rem;
      font-family: inherit;
    }}

    .toggles {{
      display: flex;
      gap: 18px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 0.95rem;
    }}

    button {{
      border: 0;
      border-radius: 10px;
      padding: 10px 15px;
      background: linear-gradient(135deg, var(--accent), #0b5a44);
      color: white;
      font-family: inherit;
      font-weight: 700;
      cursor: pointer;
    }}

    button:hover {{
      background: linear-gradient(135deg, #0d7a5d, #0c624a);
    }}

    .meta {{
      margin-top: 12px;
      display: flex;
      gap: 16px;
      color: var(--muted);
      font-size: 0.9rem;
      flex-wrap: wrap;
    }}

    .card {{
      margin-top: 16px;
      background: rgba(255, 253, 248, 0.92);
      border: 1px solid #eadfce;
      border-radius: 14px;
      box-shadow: 0 10px 24px rgba(38, 30, 15, 0.05);
      padding: 14px;
    }}

    h2, h3 {{
      margin-top: 0;
      margin-bottom: 10px;
    }}

    code {{
      background: #efe7d9;
      padding: 1px 5px;
      border-radius: 6px;
      font-family: "Iosevka", "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 0.9em;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.92rem;
    }}

    th, td {{
      text-align: left;
      padding: 8px 7px;
      border-bottom: 1px solid var(--line);
      vertical-align: top;
    }}

    th {{
      color: #53493e;
      font-weight: 700;
    }}

    ul {{
      margin: 8px 0 0;
      color: #3c352f;
    }}

    @media (max-width: 860px) {{
      .mode, .topk, .docid, .k1, .b, .go {{ grid-column: span 6; }}
      .go {{ justify-self: start; }}
    }}

    @media (max-width: 560px) {{
      .mode, .topk, .docid, .k1, .b, .go {{ grid-column: span 12; }}
      th, td {{ padding: 7px 5px; font-size: 0.86rem; }}
    }}
  </style>
</head>
<body>
  <main class=\"wrap\">
    <section class=\"hero\">
      <h1>Mini Wiki Search Lab</h1>
      <p class=\"sub\">Interactive BM25 explorer over an inverted index: search, explain scores, and compare analysis settings.</p>
      <form method=\"get\" action=\"/\">
        <div class=\"row\">
          <div class=\"q\"><input type=\"text\" name=\"q\" placeholder=\"Try: inverted index search\" value=\"{_h(query_text)}\" /></div>
        </div>

        <div class=\"row\">
          <div class=\"mode\">
            <select name=\"mode\">
              <option value=\"search\" {'selected' if mode == 'search' else ''}>search</option>
              <option value=\"explain\" {'selected' if mode == 'explain' else ''}>explain</option>
              <option value=\"compare\" {'selected' if mode == 'compare' else ''}>compare</option>
            </select>
          </div>
          <div class=\"topk\"><input type=\"number\" step=\"1\" min=\"1\" name=\"top_k\" value=\"{top_k}\" title=\"top_k\" /></div>
          <div class=\"docid\"><input type=\"text\" name=\"doc_id\" placeholder=\"doc_id for explain (optional)\" value=\"{_h(query.get('doc_id', ''))}\" /></div>
          <div class=\"k1\"><input type=\"number\" step=\"0.1\" name=\"k1\" value=\"{k1}\" title=\"k1\" /></div>
          <div class=\"b\"><input type=\"number\" step=\"0.1\" min=\"0\" max=\"1\" name=\"b\" value=\"{b}\" title=\"b\" /></div>
          <div class=\"go\"><button type=\"submit\">Run</button></div>
        </div>

        <div class=\"toggles\">
          <label><input type=\"checkbox\" name=\"keep_stopwords\" {_checked(query, 'keep_stopwords')} /> keep_stopwords</label>
          <label><input type=\"checkbox\" name=\"no_stem\" {_checked(query, 'no_stem')} /> no_stem</label>
        </div>
      </form>
      <div class=\"meta\">{info}</div>
    </section>

    {results_html}
  </main>
</body>
</html>
"""


class SearchUIHandler(BaseHTTPRequestHandler):
    documents = []

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path not in {"/", ""}:
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Not Found")
            return

        query_raw = parse_qs(parsed.query, keep_blank_values=True)
        query = {k: v[0] for k, v in query_raw.items()}

        page = _render_page(self.documents, query)
        content = page.encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local web UI for mini BM25 search engine")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "mini_wiki_subset.jsonl")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    docs = load_documents(args.data)

    SearchUIHandler.documents = docs
    server = HTTPServer((args.host, args.port), SearchUIHandler)
    print(f"UI running at http://{args.host}:{args.port}")
    print(f"Loaded {len(docs)} documents from {args.data}")
    server.serve_forever()


if __name__ == "__main__":
    main()
