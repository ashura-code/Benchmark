"""
ingest.py  (Groq + HuggingFace — fully free)
─────────────────────────────────────────────
Pipeline A — Naive RAG
  • Basic text extraction
  • Fixed 512-token chunks
  • all-MiniLM-L6-v2 float32 embeddings  (local, free)
  • Dense-only ChromaDB collection

Pipeline B — Optimised RAG
  • Docling layout-aware parsing (falls back to PyMuPDF)
  • Hierarchical chunking (parent 512 + child 128 tokens)
  • Contextual prefix per chunk  via Groq llama-3.1-8b-instant (free)
  • nomic-embed-text 256-dim Matryoshka  (local, free)
  • ChromaDB collection + BM25 index

Run:
    python ingest.py --pdf paper.pdf --groq-key gsk_... --title "My Paper"
"""

import argparse
import json
import time
import pickle
import re
from pathlib import Path

# ── optional deps ─────────────────────────────────────────────────────────────
try:
    from docling.document_converter import DocumentConverter
    DOCLING_OK = True
except ImportError:
    DOCLING_OK = False
    print("[warn] docling not installed — pip install docling")

try:
    import chromadb
    CHROMA_OK = True
except ImportError:
    CHROMA_OK = False
    print("[error] chromadb required — pip install chromadb")

try:
    from rank_bm25 import BM25Okapi
    BM25_OK = True
except ImportError:
    BM25_OK = False
    print("[warn] rank-bm25 not installed — pip install rank-bm25")

try:
    from sentence_transformers import SentenceTransformer
    ST_OK = True
except ImportError:
    ST_OK = False
    print("[error] sentence-transformers required — pip install sentence-transformers")

try:
    from groq import Groq
    GROQ_OK = True
except ImportError:
    GROQ_OK = False
    print("[error] groq required — pip install groq")

# ── constants ─────────────────────────────────────────────────────────────────
CHROMA_PATH = "./chroma_db"
BM25_PATH = "./bm25_index.pkl"
CHUNKS_PATH = "./chunks.json"

NAIVE_COLLECTION = "naive_rag"
OPT_COLLECTION = "optimised_rag"

# Free embedding models (local)
NAIVE_EMBED_MODEL = "all-MiniLM-L6-v2"          # 384-dim, fast
OPT_EMBED_MODEL = "nomic-ai/nomic-embed-text-v1"  # 768-dim, Matryoshka

# Groq models (free)
CONTEXT_MODEL = "llama-3.1-8b-instant"       # fast, free
RAPTOR_MODEL = "llama-3.1-8b-instant"

PARENT_TOKENS = 512
CHILD_TOKENS = 128
NAIVE_CHUNK_WORDS = 400   # approx 512 tokens


# ── helpers ───────────────────────────────────────────────────────────────────

def split_into_chunks(text: str, max_words: int) -> list[str]:
    words = text.split()
    chunks, current = [], []
    for word in words:
        current.append(word)
        if len(current) >= max_words:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c.strip()) > 50]


def extract_text_basic(pdf_path: str) -> str:
    try:
        import fitz
        doc = fitz.open(pdf_path)
        text = "\n\n".join(p.get_text() for p in doc)
        print(f"        PyMuPDF extracted {len(text):,} chars")
        return text
    except ImportError:
        print("        [warn] PyMuPDF not installed — pip install pymupdf")
        with open(pdf_path, "rb") as f:
            raw = f.read()
        text = raw.decode("latin-1", errors="ignore")
        return re.sub(r'\s+', ' ', re.sub(r'[^\x20-\x7E\n]', ' ', text))


def extract_text_docling(pdf_path: str) -> str:
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat

    pipeline_options = PdfPipelineOptions()
    pipeline_options.accelerator_options.device = "cpu"   # ← force CPU

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )
    result = converter.convert(pdf_path)
    text = result.document.export_to_markdown()
    print(f"        Docling extracted {len(text):,} chars")
    return text


def add_contextual_prefix(groq_client, chunk: str, doc_title: str) -> str:
    try:
        resp = groq_client.chat.completions.create(
            model=CONTEXT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Given a document title and a text chunk, write ONE concise sentence "
                        "(max 25 words) describing what this chunk covers and where it fits. "
                        "Return ONLY that sentence, nothing else."
                    )
                },
                {
                    "role": "user",
                    "content": f"Document: {doc_title}\n\nChunk:\n{chunk[:800]}"
                }
            ],
            max_tokens=50,
            temperature=0
        )
        prefix = resp.choices[0].message.content.strip()
        return f"[Context: {prefix}]\n\n{chunk}"
    except Exception as e:
        print(f"        [warn] Context prefix failed: {e}")
        return chunk


# ── Pipeline A — Naive RAG ────────────────────────────────────────────────────

def ingest_naive(pdf_path: str, chroma_client, embed_model) -> dict:
    print("\n══ PIPELINE A — Naive RAG ══════════════════════════════")

    print("  [1/3] Extracting text (basic)...")
    text = extract_text_basic(pdf_path)

    print(f"  [2/3] Chunking (~{NAIVE_CHUNK_WORDS} words each)...")
    chunks = split_into_chunks(text, NAIVE_CHUNK_WORDS)
    print(f"        {len(chunks)} chunks created")

    print(f"  [3/3] Embedding with {NAIVE_EMBED_MODEL} (local)...")
    t0 = time.time()
    embeddings = embed_model.encode(
        chunks, show_progress_bar=True, batch_size=32
    ).tolist()
    embed_time = time.time() - t0
    print(
        f"        {len(embeddings)} embeddings in {embed_time:.1f}s  [FREE — local model]")

    # Store in ChromaDB
    try:
        chroma_client.delete_collection(NAIVE_COLLECTION)
    except Exception:
        pass
    col = chroma_client.create_collection(NAIVE_COLLECTION)
    col.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"naive_{i}" for i in range(len(chunks))],
        metadatas=[{"chunk_idx": i} for i in range(len(chunks))]
    )
    print(f"        Stored in ChromaDB → '{NAIVE_COLLECTION}'")

    return {
        "pipeline": "naive",
        "num_chunks": len(chunks),
        "embed_model": NAIVE_EMBED_MODEL,
        "embed_dims": 384,
        "embed_cost_usd": 0.0,
        "embed_time_s": round(embed_time, 2),
    }, chunks


# ── Pipeline B — Optimised RAG ────────────────────────────────────────────────

def ingest_optimised(pdf_path: str, chroma_client, embed_model,
                     groq_client, doc_title: str) -> dict:
    print("\n══ PIPELINE B — Optimised RAG ══════════════════════════")

    # 1. Parse
    print("  [1/5] Parsing PDF...")
    t0 = time.time()
    if DOCLING_OK:
        text = extract_text_docling(pdf_path)
        method = "Docling (layout-aware)"
    else:
        text = extract_text_basic(pdf_path)
        method = "PyMuPDF (basic)"
    print(f"        {method} in {time.time()-t0:.1f}s")

    # 2. Hierarchical chunking
    print(
        f"  [2/5] Hierarchical chunking (parent={PARENT_TOKENS}w, child={CHILD_TOKENS}w)...")
    parents = split_into_chunks(text, PARENT_TOKENS)
    child_chunks, child_to_parent = [], []
    for p_idx, parent in enumerate(parents):
        children = split_into_chunks(parent, CHILD_TOKENS)
        for child in children:
            child_chunks.append(child)
            child_to_parent.append(p_idx)
    print(f"        {len(parents)} parents · {len(child_chunks)} children")

    # 3. Contextual prefix via Groq (free)
    print(f"  [3/5] Adding contextual prefix via Groq ({CONTEXT_MODEL})...")
    print(
        f"        This makes {len(child_chunks)} API calls — Groq is free  ✓")
    t0 = time.time()
    ctx_chunks = []
    for i, chunk in enumerate(child_chunks):
        if i % 10 == 0:
            print(f"        {i}/{len(child_chunks)}", end="\r")
        ctx_chunks.append(add_contextual_prefix(groq_client, chunk, doc_title))
        time.sleep(0.05)   # small delay to stay within free rate limit
    print(f"\n        Done in {time.time()-t0:.1f}s  [FREE — Groq]")

    # 4. Embed with nomic-embed-text (local, free)
    print(f"  [4/5] Embedding with {OPT_EMBED_MODEL} (local)...")
    t0 = time.time()
    embeddings = embed_model.encode(
        ctx_chunks, show_progress_bar=True, batch_size=16,
        normalize_embeddings=True
    ).tolist()
    embed_time = time.time() - t0
    print(
        f"        {len(embeddings)} embeddings in {embed_time:.1f}s  [FREE — local model]")

    # 5a. Store in ChromaDB
    try:
        chroma_client.delete_collection(OPT_COLLECTION)
    except Exception:
        pass
    col = chroma_client.create_collection(
        OPT_COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )
    BATCH = 200
    for i in range(0, len(ctx_chunks), BATCH):
        col.add(
            documents=ctx_chunks[i:i+BATCH],
            embeddings=embeddings[i:i+BATCH],
            ids=[f"opt_{j}" for j in range(i, min(i+BATCH, len(ctx_chunks)))],
            metadatas=[{
                "chunk_idx":    j,
                "parent_idx":   child_to_parent[j],
                "raw_chunk":    child_chunks[j][:500]
            } for j in range(i, min(i+BATCH, len(ctx_chunks)))]
        )
    print(f"        Stored in ChromaDB → '{OPT_COLLECTION}'")

    # 5b. BM25 index
    if BM25_OK:
        print("  [5/5] Building BM25 index...")
        bm25 = BM25Okapi([c.lower().split() for c in ctx_chunks])
        with open(BM25_PATH, "wb") as f:
            pickle.dump({"bm25": bm25, "chunks": ctx_chunks}, f)
        print(f"        Saved → {BM25_PATH}")
    else:
        print("  [5/5] Skipping BM25 (rank-bm25 not installed)")

    # Save chunk metadata
    with open(CHUNKS_PATH, "w") as f:
        json.dump({
            "parents":         parents,
            "children":        child_chunks,
            "child_to_parent": child_to_parent
        }, f)

    return {
        "pipeline":           "optimised",
        "num_parents":        len(parents),
        "num_children":       len(child_chunks),
        "embed_model":        OPT_EMBED_MODEL,
        "embed_dims":         768,
        "embed_cost_usd":     0.0,
        "embed_time_s":       round(embed_time, 2),
        "ctx_cost_usd":       0.0,
        "total_index_cost":   0.0,
    }, ctx_chunks


# ── RAPTOR (optional Tier 3) ──────────────────────────────────────────────────

def build_raptor_tree(groq_client, embed_model, chunks: list[str],
                      chroma_client, group_size: int = 5) -> dict:
    print("\n══ TIER 3 — RAPTOR tree ════════════════════════════════")
    levels = [chunks]
    total_calls = 0

    while len(levels[-1]) > group_size:
        current = levels[-1]
        summaries = []
        print(f"  Level {len(levels)}: {len(current)} → ", end="", flush=True)

        for i in range(0, len(current), group_size):
            batch = current[i:i+group_size]
            combined = "\n\n---\n\n".join(b[:600] for b in batch)
            try:
                resp = groq_client.chat.completions.create(
                    model=RAPTOR_MODEL,
                    messages=[{
                        "role": "user",
                        "content": (
                            "Summarise these passages into one concise paragraph "
                            "(max 100 words):\n\n" + combined
                        )
                    }],
                    max_tokens=150,
                    temperature=0
                )
                summaries.append(resp.choices[0].message.content.strip())
                total_calls += 1
                time.sleep(0.1)
            except Exception as e:
                summaries.append(combined[:400])

        levels.append(summaries)
        print(f"{len(summaries)} summaries")

    # Embed and store all RAPTOR summary levels
    col = chroma_client.get_collection(OPT_COLLECTION)
    for level_idx, level_chunks in enumerate(levels[1:], start=1):
        if not level_chunks:
            continue
        embs = embed_model.encode(
            level_chunks, batch_size=16, normalize_embeddings=True
        ).tolist()
        col.add(
            documents=level_chunks,
            embeddings=embs,
            ids=[f"raptor_l{level_idx}_{i}" for i in range(len(level_chunks))],
            metadatas=[{"raptor_level": level_idx} for _ in level_chunks]
        )

    print(
        f"  Tree complete: {[len(l) for l in levels]} nodes · {total_calls} Groq calls  [FREE]")
    return {"raptor_levels": [len(l) for l in levels], "raptor_calls": total_calls}


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf",      required=True)
    parser.add_argument("--groq-key", required=True,
                        help="Groq API key (free at console.groq.com)")
    parser.add_argument("--title",    default="Research Paper")
    parser.add_argument("--raptor",   action="store_true",
                        help="Build RAPTOR tree (Tier 3)")
    args = parser.parse_args()

    if not Path(args.pdf).exists():
        print(f"[error] PDF not found: {args.pdf}")
        return

    if not CHROMA_OK or not ST_OK or not GROQ_OK:
        print("[error] Missing dependencies — see warnings above")
        return

    # Init clients
    groq_client = Groq(api_key=args.groq_key)
    chroma = chromadb.PersistentClient(path=CHROMA_PATH)

    print(f"\n{'='*58}")
    print(f"  RAG Benchmark Ingestion")
    print(f"  PDF   : {args.pdf}")
    print(f"  Title : {args.title}")
    print(f"  LLM   : Groq ({CONTEXT_MODEL})")
    print(f"  Embed : HuggingFace (local)")
    print(f"{'='*58}")

    t_start = time.time()

    # Load embedding models once (shared across both pipelines)
    print("\n  Loading embedding models (first run downloads them)...")
    naive_embed_model = SentenceTransformer(NAIVE_EMBED_MODEL)
    opt_embed_model = SentenceTransformer(
        OPT_EMBED_MODEL, trust_remote_code=True)
    print("  Models loaded ✓")

    # Run both pipelines
    naive_stats, naive_chunks = ingest_naive(
        args.pdf, chroma, naive_embed_model)
    opt_stats,   opt_chunks = ingest_optimised(
        args.pdf, chroma, opt_embed_model, groq_client, args.title
    )

    # Optional RAPTOR
    if args.raptor:
        raptor_stats = build_raptor_tree(
            groq_client, opt_embed_model, opt_chunks, chroma
        )
        opt_stats.update(raptor_stats)

    # Save stats
    all_stats = {"naive": naive_stats, "optimised": opt_stats}
    with open("ingest_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2)

    total = time.time() - t_start
    print(f"\n{'='*58}")
    print(f"  Done in {total:.1f}s")
    print(f"  Naive chunks    : {naive_stats['num_chunks']}")
    print(f"  Optimised chunks: {opt_stats['num_children']}")
    print(f"  Total cost      : $0.00  (fully free)")
    print(f"  Stats saved     : ingest_stats.json")
    print(f"{'='*58}\n")
    print("  Next: python benchmark.py --groq-key gsk_...")


if __name__ == "__main__":
    main()
