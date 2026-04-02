# Mini Wikipedia BM25 Search Engine

This repository builds a small search engine using an **inverted index** and **BM25** over a mini Wikipedia-style subset.

It is designed to help you answer:

- Why BM25 ranks document A above B
- What happens if you remove stop words
- What happens if you do not stem
- Why rare terms dominate scoring
- How document length normalization affects ranking

## Data Format

The default dataset is [`data/mini_wiki_subset.jsonl`](data/mini_wiki_subset.jsonl).
Each line is JSON with:

- `id`
- `title`
- `text`

You can replace it with your own extracted subset from a Wikipedia dump and pass `--data`.

## Run

```bash
python main.py search "inverted index search"
python main.py explain "inverted index search"
python main.py explain "inverted index search" --doc-id D1
python main.py compare "inverted index search"
```

## Web UI

```bash
python ui.py
```

Then open `http://127.0.0.1:8000`.

The UI supports:

- `search` mode
- `explain` mode
- `compare` mode
- parameter controls (`top_k`, `k1`, `b`, stopword toggle, stemming toggle)

## Experiment Knobs

Search and explain commands support:

- `--keep-stopwords` (disable stop word removal)
- `--no-stem` (disable stemming)
- `--k1 <float>`
- `--b <float>` (length normalization strength)

Examples:

```bash
python main.py search "connected connecting" --no-stem
python main.py search "the search of index" --keep-stopwords
python main.py search "search index" --b 0.0
python main.py search "search index" --b 1.0
```

## Learning Workflow

1. Run `compare` for a query and observe ranking changes.
2. Run `explain` on top docs to inspect per-term contributions (`idf`, `tf_weight`, `term_score`).
3. Change one knob at a time (`--keep-stopwords`, `--no-stem`, `--b`) to isolate effects.
4. Use a rare token (for example, `Meissner`) to see how high IDF dominates ranking.

## Tests

```bash
pytest -q
```
