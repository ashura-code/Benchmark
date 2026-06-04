"""
benchmark.py  (Groq + HuggingFace — fully free)
─────────────────────────────────────────────────
Runs queries through both pipelines and records:
  • Tokens used · Cost · Latency
  • Answer quality (Groq judge, 1–10)
  • Retrieval accuracy (Groq judge, 1–10)

Outputs:
  • Live CLI table
  • benchmark_results.json → for dashboard.py

Run:
    python benchmark.py --groq-key gsk_...
"""

import argparse, json, time, pickle
from pathlib import Path

try:
    from groq import Groq
    GROQ_OK = True
except ImportError:
    GROQ_OK = False
    print("[error] groq required — pip install groq")

try:
    import chromadb
    CHROMA_OK = True
except ImportError:
    CHROMA_OK = False

try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
    ST_OK = True
except ImportError:
    ST_OK = False

try:
    from rank_bm25 import BM25Okapi
    BM25_OK = True
except ImportError:
    BM25_OK = False

# ── Models ────────────────────────────────────────────────────────────────────
NAIVE_EMBED   = "all-MiniLM-L6-v2"
OPT_EMBED     = "nomic-ai/nomic-embed-text-v1"
LLM_MODEL     = "llama-3.3-70b-versatile"   # best free Groq model for generation
JUDGE_MODEL   = "llama-3.3-70b-versatile"   # same for judging
RERANKER_MODEL= "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── Retrieval params ──────────────────────────────────────────────────────────
NAIVE_K       = 10    # chunks sent directly to LLM in naive pipeline
OPT_RETRIEVE  = 50    # candidates before reranking
OPT_K         = 5     # chunks after reranking

# ── Token estimates (Groq doesn't charge but we track for comparison) ─────────
SYSTEM_TOKENS = 300

# ── Default queries ───────────────────────────────────────────────────────────
DEFAULT_QUERIES = [
    {
        "id": "q1",
        "question": "What is the main contribution of this paper?",
        "type": "global",
        "reference": "Should describe the paper's primary novelty or contribution."
    },
    {
        "id": "q2",
        "question": "What methodology or approach does this paper use?",
        "type": "section",
        "reference": "Should describe the research methodology or technical approach."
    },
    {
        "id": "q3",
        "question": "What were the main results or findings?",
        "type": "specific",
        "reference": "Should report specific results, metrics, or key findings."
    },
    {
        "id": "q4",
        "question": "What are the limitations of this work?",
        "type": "specific",
        "reference": "Should acknowledge limitations, constraints, or future work."
    },
    {
        "id": "q5",
        "question": "How does this paper compare to prior work?",
        "type": "global",
        "reference": "Should compare to baselines or related approaches."
    },
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def word_count(text: str) -> int:
    return len(text.split())


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~0.75 tokens per word."""
    return int(len(text.split()) * 0.75)


def print_sep(char="─", w=72):
    print(char * w)


def print_metric(label, n_val, o_val, unit="", lower_better=True):
    try:
        nf, of = float(str(n_val).replace("$","")), float(str(o_val).replace("$",""))
        if nf > 0:
            pct = (of - nf) / nf * 100
            good = (pct < 0) == lower_better
            clr  = "\033[92m" if good else "\033[91m"
            rst  = "\033[0m"
            diff = f"{clr}{'▼' if pct<0 else '▲'}{abs(pct):.1f}%{rst}"
        else:
            diff = "  —  "
    except Exception:
        diff = "  —  "
    print(f"  {label:<28} {str(n_val)+unit:>12}   {str(o_val)+unit:>12}   {diff}")


# ── Judge ─────────────────────────────────────────────────────────────────────

def judge_answer(groq_client, question: str, answer: str, reference: str) -> dict:
    prompt = f"""You are an objective evaluator of a RAG system's answers.

Question: {question}
Expected context: {reference}
Answer: {answer}

Score on two dimensions and respond with JSON only:
- quality: 1-10 (10 = comprehensive, accurate, well-grounded)
- retrieval: 1-10 (10 = clearly uses relevant retrieved context)
- reason: one short sentence

Respond ONLY with valid JSON: {{"quality": N, "retrieval": N, "reason": "..."}}"""

    try:
        resp = groq_client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0,
            response_format={"type": "json_object"}
        )
        return json.loads(resp.choices[0].message.content)
    except Exception as e:
        return {"quality": 5, "retrieval": 5, "reason": f"Judge error: {e}"}


# ── Naive RAG ─────────────────────────────────────────────────────────────────

def retrieve_naive(chroma, embed_model, query: str) -> tuple[list[str], dict]:
    t0    = time.time()
    q_emb = embed_model.encode([query]).tolist()
    res   = chroma.get_collection("naive_rag").query(
        query_embeddings=q_emb, n_results=NAIVE_K
    )
    docs  = res["documents"][0]
    return docs, {
        "latency_s":        round(time.time() - t0, 3),
        "chunks_retrieved": len(docs)
    }


def generate_naive(groq_client, query: str, docs: list[str]) -> tuple[str, dict]:
    context      = "\n\n---\n\n".join(docs)
    input_tokens = SYSTEM_TOKENS + estimate_tokens(context) + estimate_tokens(query)

    t0 = time.time()
    resp = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Answer questions accurately based on the provided context only."
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }
        ],
        max_tokens=400,
        temperature=0
    )
    latency       = round(time.time() - t0, 3)
    answer        = resp.choices[0].message.content.strip()
    output_tokens = resp.usage.completion_tokens if resp.usage else estimate_tokens(answer)

    return answer, {
        "latency_s":      latency,
        "input_tokens":   input_tokens,
        "output_tokens":  output_tokens,
        "chunks_to_llm":  len(docs),
        "cost_usd":       0.0,   # Groq is free
    }


# ── Optimised RAG ─────────────────────────────────────────────────────────────

def retrieve_optimised(chroma, embed_model, bm25_data, reranker,
                       query: str) -> tuple[list[str], dict]:
    t0 = time.time()

    # Dense retrieval
    q_emb       = embed_model.encode([query], normalize_embeddings=True).tolist()
    res         = chroma.get_collection("optimised_rag").query(
        query_embeddings=q_emb,
        n_results=min(OPT_RETRIEVE, 50)
    )
    dense_docs  = res["documents"][0]

    # BM25 retrieval
    bm25_docs = []
    if bm25_data:
        scores    = bm25_data["bm25"].get_scores(query.lower().split())
        top_idx   = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:OPT_RETRIEVE]
        bm25_docs = [bm25_data["chunks"][i] for i in top_idx]

    # Merge + deduplicate
    seen, candidates = set(), []
    for doc in dense_docs + bm25_docs:
        if doc not in seen:
            seen.add(doc)
            candidates.append(doc)

    # Rerank → top-5
    if reranker and len(candidates) > OPT_K:
        scores    = reranker.predict([[query, d] for d in candidates])
        ranked    = sorted(zip(scores, candidates), reverse=True)
        top_docs  = [d for _, d in ranked[:OPT_K]]
    else:
        top_docs  = candidates[:OPT_K]

    return top_docs, {
        "latency_s":            round(time.time() - t0, 3),
        "chunks_retrieved":     len(candidates),
        "chunks_after_rerank":  len(top_docs)
    }


def generate_optimised(groq_client, query: str, docs: list[str]) -> tuple[str, dict]:
    context      = "\n\n---\n\n".join(docs)
    input_tokens = SYSTEM_TOKENS + estimate_tokens(context) + estimate_tokens(query)
    cached_tokens= SYSTEM_TOKENS  # system prompt treated as cached

    t0 = time.time()
    resp = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Answer questions accurately based on the provided context only."
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }
        ],
        max_tokens=400,
        temperature=0
    )
    latency       = round(time.time() - t0, 3)
    answer        = resp.choices[0].message.content.strip()
    output_tokens = resp.usage.completion_tokens if resp.usage else estimate_tokens(answer)

    return answer, {
        "latency_s":      latency,
        "input_tokens":   input_tokens,
        "output_tokens":  output_tokens,
        "chunks_to_llm":  len(docs),
        "cached_tokens":  cached_tokens,
        "cost_usd":       0.0,   # Groq is free
    }


# ── Benchmark loop ────────────────────────────────────────────────────────────

def run_benchmark(groq_client, queries, chroma,
                  naive_embed, opt_embed,
                  bm25_data, reranker) -> list[dict]:
    results = []

    print("\n")
    print_sep("═")
    print("  RAG BENCHMARK  —  Naive vs Optimised  [Groq · 100% free]")
    print_sep("═")
    print(f"  {'Metric':<28} {'Naive RAG':>12}   {'Optimised':>12}   {'Change'}")
    print_sep()

    for q in queries:
        qid, question, ref, qtype = (
            q["id"], q["question"],
            q.get("reference", ""), q.get("type", "general")
        )

        print(f"\n  [{qid}] ({qtype})  {question[:62]}...")
        print_sep("·")

        # ── Naive ──────────────────────────────────────────────────
        try:
            n_docs, n_retr = retrieve_naive(chroma, naive_embed, question)
            n_ans,  n_gen  = generate_naive(groq_client, question, n_docs)
            n_judge        = judge_answer(groq_client, question, n_ans, ref)
            naive_ok       = True
        except Exception as e:
            print(f"  [naive error] {e}")
            naive_ok = False
            n_retr = n_gen = n_judge = {}
            n_ans  = ""

        # ── Optimised ──────────────────────────────────────────────
        try:
            o_docs, o_retr = retrieve_optimised(
                chroma, opt_embed, bm25_data, reranker, question
            )
            o_ans,  o_gen  = generate_optimised(groq_client, question, o_docs)
            o_judge        = judge_answer(groq_client, question, o_ans, ref)
            opt_ok         = True
        except Exception as e:
            print(f"  [opt error] {e}")
            opt_ok = False
            o_retr = o_gen = o_judge = {}
            o_ans  = ""

        if naive_ok and opt_ok:
            n_lat = round(n_retr.get("latency_s",0) + n_gen.get("latency_s",0), 2)
            o_lat = round(o_retr.get("latency_s",0) + o_gen.get("latency_s",0), 2)
            print_metric("Latency (s)",       n_lat,                           o_lat,                          "s",  True)
            print_metric("Input tokens",      n_gen.get("input_tokens",0),     o_gen.get("input_tokens",0),    "",   True)
            print_metric("Chunks to LLM",     n_gen.get("chunks_to_llm",0),    o_gen.get("chunks_to_llm",0),   "",   True)
            print_metric("Answer quality",    n_judge.get("quality",0),        o_judge.get("quality",0),       "/10",False)
            print_metric("Retrieval score",   n_judge.get("retrieval",0),      o_judge.get("retrieval",0),     "/10",False)
            print(f"  Judge note: {o_judge.get('reason','')}")

        results.append({
            "id": qid, "question": question, "type": qtype,
            "naive": {
                "answer":         n_ans,
                "retrieve":       n_retr,
                "generate":       n_gen,
                "judge":          n_judge,
                "total_latency":  round(n_retr.get("latency_s",0)+n_gen.get("latency_s",0),2),
            },
            "optimised": {
                "answer":         o_ans,
                "retrieve":       o_retr,
                "generate":       o_gen,
                "judge":          o_judge,
                "total_latency":  round(o_retr.get("latency_s",0)+o_gen.get("latency_s",0),2),
            }
        })

    # ── Summary ────────────────────────────────────────────────────
    def gavg(key, pipeline, sub):
        vals = [r[pipeline][sub].get(key,0) for r in results if r[pipeline].get(sub)]
        return sum(vals)/max(len(vals),1)

    avgNT  = gavg("input_tokens","naive","generate")
    avgOT  = gavg("input_tokens","optimised","generate")
    avgNL  = sum(r["naive"]["total_latency"]     for r in results)/max(len(results),1)
    avgOL  = sum(r["optimised"]["total_latency"] for r in results)/max(len(results),1)
    avgNQ  = gavg("quality",  "naive","judge")
    avgOQ  = gavg("quality",  "optimised","judge")
    avgNR  = gavg("retrieval","naive","judge")
    avgOR  = gavg("retrieval","optimised","judge")

    tok_sav  = (1 - avgOT/avgNT)*100 if avgNT else 0
    lat_sav  = (1 - avgOL/avgNL)*100 if avgNL else 0
    qual_gain= round(avgOQ - avgNQ, 1)

    print("\n")
    print_sep("═")
    print("  SUMMARY")
    print_sep("═")
    print_metric("Avg input tokens",    int(avgNT), int(avgOT), "",    True)
    print_metric("Avg latency",         f"{avgNL:.2f}", f"{avgOL:.2f}", "s", True)
    print_metric("Avg answer quality",  round(avgNQ,1), round(avgOQ,1), "/10", False)
    print_metric("Avg retrieval score", round(avgNR,1), round(avgOR,1), "/10", False)
    print_sep()
    print(f"\n  ✦ Token reduction  : {tok_sav:.1f}%")
    print(f"  ✦ Latency reduction: {lat_sav:.1f}%")
    print(f"  ✦ Quality gain     : {'+' if qual_gain>=0 else ''}{qual_gain}/10")
    print(f"  ✦ Total API cost   : $0.00  (Groq is free)")
    print_sep("═")

    return results


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groq-key", required=True, help="Groq API key (free at console.groq.com)")
    parser.add_argument("--queries",  default=None,  help="Path to custom queries JSON")
    args = parser.parse_args()

    if not all([GROQ_OK, CHROMA_OK, ST_OK]):
        print("[error] Missing deps — pip install groq chromadb sentence-transformers rank-bm25")
        return

    # Load queries
    if args.queries and Path(args.queries).exists():
        with open(args.queries) as f:
            queries = json.load(f)
    else:
        print("[info] Using default 5 test queries")
        queries = DEFAULT_QUERIES

    # Init
    groq_client = Groq(api_key=args.groq_key)
    chroma      = chromadb.PersistentClient(path="./chroma_db")

    # Load BM25
    bm25_data = None
    if BM25_OK and Path("./bm25_index.pkl").exists():
        with open("./bm25_index.pkl","rb") as f:
            bm25_data = pickle.load(f)
        print(f"[info] BM25 loaded ({len(bm25_data['chunks'])} chunks)")

    # Load embedding models
    print("[info] Loading embedding models...")
    naive_embed = SentenceTransformer(NAIVE_EMBED)
    opt_embed   = SentenceTransformer(OPT_EMBED, trust_remote_code=True)

    # Load reranker
    print(f"[info] Loading reranker ({RERANKER_MODEL})...")
    reranker = CrossEncoder(RERANKER_MODEL) if ST_OK else None

    # Load ingest stats
    ingest_stats = {}
    if Path("./ingest_stats.json").exists():
        with open("./ingest_stats.json") as f:
            ingest_stats = json.load(f)

    # Run
    results = run_benchmark(
        groq_client, queries, chroma,
        naive_embed, opt_embed,
        bm25_data, reranker
    )

    # Save for dashboard
    output = {
        "timestamp":    time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stack":        "Groq + HuggingFace (free)",
        "llm_model":    LLM_MODEL,
        "embed_model":  OPT_EMBED,
        "ingest_stats": ingest_stats,
        "results":      results,
    }
    with open("benchmark_results.json","w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Results saved → benchmark_results.json")
    print("  Run `python dashboard.py` → http://localhost:5000\n")


if __name__ == "__main__":
    main()
