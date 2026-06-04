# RAG Benchmark POC — Groq + HuggingFace (100% Free)

## Stack — zero cost
| Component | Tool | Cost |
|---|---|---|
| LLM generation | Groq `llama-3.3-70b-versatile` | Free |
| Contextual prefix / RAPTOR | Groq `llama-3.1-8b-instant` | Free |
| Naive embeddings | `all-MiniLM-L6-v2` (local) | Free |
| Optimised embeddings | `nomic-ai/nomic-embed-text-v1` (local) | Free |
| Vector DB | ChromaDB (local) | Free |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) | Free |
| BM25 | `rank-bm25` (local) | Free |

**Total API cost: $0.00**

Get a free Groq key at → https://console.groq.com

---

## Setup

```bash
# 1. Virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 2. Install everything
pip install groq chromadb rank-bm25 sentence-transformers \
            flask flask-cors pymupdf docling

# 3. Set Groq key
export GROQ_API_KEY=gsk_...    # Windows: set GROQ_API_KEY=gsk_...
```
# 
---

## Run

### Step 1 — Ingest PDF (once)

```bash
python ingest.py \
  --pdf your_paper.pdf \
  --groq-key $GROQ_API_KEY \
  --title "Attention Is All You Need"

# With RAPTOR tree (Tier 3)
python ingest.py \
  --pdf your_paper.pdf \
  --groq-key $GROQ_API_KEY \
  --title "Attention Is All You Need" \
  --raptor
```

### Step 2 — Run benchmark

```bash
python benchmark.py --groq-key $GROQ_API_KEY
```

Custom queries:

```bash
# queries.json
[
  {"id":"q1","question":"What is the main contribution?","type":"global","reference":"Primary novelty of the paper."},
  {"id":"q2","question":"What dataset was used?","type":"specific","reference":"Dataset name and size."}
]

python benchmark.py --groq-key $GROQ_API_KEY --queries queries.json
```

### Step 3 — Dashboard

```bash
python dashboard.py
# → http://localhost:5000
```

---

## What gets measured

| Metric | How |
|---|---|
| Input tokens | Counted per query for both pipelines |
| Latency | Wall-clock time for retrieve + generate |
| Answer quality | Groq llama-3.3-70b scores 1–10 |
| Retrieval accuracy | Groq llama-3.3-70b scores 1–10 |

Note: Cost is $0.00 for both pipelines since Groq is free.
The benchmark still shows token and latency differences clearly.

---

## File structure

```
benchmark_poc_groq/
├── ingest.py              # PDF → both pipelines
├── benchmark.py           # Run queries → record metrics
├── dashboard.py           # Browser dashboard (Flask)
├── README.md

# Generated:
├── chroma_db/             # Vector store
├── bm25_index.pkl         # BM25 keyword index
├── chunks.json            # Chunk metadata
├── ingest_stats.json      # Ingestion stats
└── benchmark_results.json # Benchmark results → dashboard
```

---

## Groq rate limits (free tier)

| Model | Tokens/min | Requests/min |
|---|---|---|
| llama-3.3-70b-versatile | 6,000 | 30 |
| llama-3.1-8b-instant | 30,000 | 30 |

For a 50-page PDF (~200 chunks), contextual prefix generation
uses llama-3.1-8b-instant — well within the free rate limit.
The 0.05s delay in ingest.py keeps you safe.
