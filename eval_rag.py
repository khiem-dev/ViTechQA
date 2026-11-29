"""
eval_rag.py – Offline evaluation script for ViTechQA RAG pipeline.

Usage:
    python eval_rag.py \\
        --pdf  data/Chuong_trinh_dao_tao.pdf \\
        --questions eval/questions.json \\
        --output  eval/results.csv \\
        --sleep   3        # seconds between Groq calls (increase if rate-limited)
        --top_k   5        # chunks to retrieve (keep in sync with pipeline default)

What it measures (all metrics are on the small hand-written gold set):
  hit@k          – for answerable Qs: at least one keyword appears in the
                   retrieved chunks (retrieval quality)
  auto_correct   – keyword(s) present in the generated answer (auto proxy)
  manual_correct – column left blank for human review; fill 1/0 after running
  refusal_tp     – unanswerable Q → model said "không tìm thấy" (correct)
  refusal_fp     – answerable Q   → model said "không tìm thấy" (wrong)

After filling manual_correct, re-run:
    python eval_rag.py --results eval/results.csv --summary
to get the final table printed to stdout.
"""

import argparse
import csv
import json
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

REFUSAL_PHRASES = [
    "không tìm thấy thông tin",
    "không có trong tài liệu",
    "không tìm thấy",
    "tôi không tìm thấy",
]


def answer_is_refusal(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in REFUSAL_PHRASES)


def keywords_in_text(keywords: list, text: str) -> bool:
    if not keywords:
        return False
    t = text.lower()
    return any(kw.lower() in t for kw in keywords)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ViTechQA RAG pipeline")
    p.add_argument("--pdf",       default="data/Chuong_trinh_dao_tao.pdf")
    p.add_argument("--questions", default="eval/questions.json")
    p.add_argument("--output",    default="eval/results.csv")
    p.add_argument("--sleep",     type=float, default=3.0,
                   help="Seconds to sleep between Groq calls")
    p.add_argument("--top_k",     type=int,   default=5)
    p.add_argument("--results",   default=None,
                   help="Path to existing results CSV for --summary")
    p.add_argument("--summary",   action="store_true",
                   help="Print summary from an existing results.csv")
    return p.parse_args()


# ---------------------------------------------------------------------------
# summary from CSV
# ---------------------------------------------------------------------------

def print_summary(csv_path: str):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    answerable = [r for r in rows if r["type"] == "answerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]

    def pct(num, den):
        return f"{100*num/den:.1f}%" if den else "N/A"

    hit5 = sum(1 for r in answerable if r.get("hit_at_k") == "1")
    auto_c = sum(1 for r in answerable if r.get("auto_correct") == "1")

    manual_rows = [r for r in answerable if r.get("manual_correct") in ("0", "1")]
    manual_c = sum(1 for r in manual_rows if r.get("manual_correct") == "1")

    ref_tp = sum(1 for r in unanswerable if r.get("refusal") == "1")
    ref_fp = sum(1 for r in answerable if r.get("refusal") == "1")

    latencies = []
    for r in rows:
        try:
            latencies.append(float(r.get("latency_s", 0)))
        except ValueError:
            pass
    latencies.sort()
    p50 = latencies[len(latencies)//2] if latencies else 0

    print("\n=== ViTechQA Evaluation Summary ===")
    print(f"Questions total : {len(rows)}  (answerable={len(answerable)}, unanswerable={len(unanswerable)})")
    print(f"Retrieval hit@{args_global.top_k}  : {pct(hit5, len(answerable))}  ({hit5}/{len(answerable)})")
    print(f"Auto accuracy   : {pct(auto_c, len(answerable))}  ({auto_c}/{len(answerable)})")
    if manual_rows:
        print(f"Manual accuracy : {pct(manual_c, len(manual_rows))}  ({manual_c}/{len(manual_rows)})  ← fill manual_correct first")
    print(f"Refusal correct : {pct(ref_tp, len(unanswerable))}  ({ref_tp}/{len(unanswerable)})  (unanswerable → refused)")
    print(f"False refusal   : {pct(ref_fp, len(answerable))}  ({ref_fp}/{len(answerable)})  (answerable → refused)")
    print(f"Latency p50     : {p50:.2f}s")
    print("====================================\n")


# ---------------------------------------------------------------------------
# main eval loop
# ---------------------------------------------------------------------------

args_global = None   # set in main() so print_summary can read top_k


def main():
    global args_global
    args = parse_args()
    args_global = args

    if args.summary and args.results:
        print_summary(args.results)
        return

    # --- guard: API key must exist ---
    if not os.getenv("GROQ_API_KEY"):
        print(
            "ERROR: GROQ_API_KEY not set.\n"
            "Create a .env file with  GROQ_API_KEY=<your-key>  and re-run.",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- load questions ---
    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)

    # --- build / load RAG index ---
    print(f"\n[eval] Building index from: {args.pdf}")
    t_build_start = time.perf_counter()

    # RAGPipeline imports embedder at module level (loads BGE-M3 ~2 GB).
    # We import here so the build timer captures only the PDF→ChromaDB step.
    from src.rag import RAGPipeline
    from src.vector_store import retrieve

    rag = RAGPipeline(pdf_path=args.pdf)

    t_build = time.perf_counter() - t_build_start
    chunk_count = rag.collection.count()
    print(f"[eval] Index ready: {chunk_count} chunks in {t_build:.1f}s\n")

    # --- evaluate ---
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    fieldnames = [
        "id", "type", "category", "question",
        "retrieved_chunks", "hit_at_k",
        "answer", "refusal", "auto_correct",
        "manual_correct",   # ← human fills this column (1 or 0) after reviewing
        "latency_s",
    ]

    results = []
    for q in questions:
        qid   = q["id"]
        qtype = q["type"]
        qcat  = q.get("category", "")
        question_text = q["question"]
        keywords = q.get("keywords", [])

        print(f"[{qid:02d}/{len(questions)}] {question_text[:70]}")

        t0 = time.perf_counter()

        # Retrieve
        chunks = retrieve(
            rag.collection,
            question_text,
            top_k=args.top_k,
            distance_threshold=0.6,
        )

        # Generate
        from src.generator import generate_answer
        answer = generate_answer(chunks, question_text)

        latency = time.perf_counter() - t0

        # Metrics
        chunks_joined = " || ".join(chunks)
        hit = int(keywords_in_text(keywords, chunks_joined)) if qtype == "answerable" else 0
        refused = int(answer_is_refusal(answer))

        if qtype == "answerable":
            auto_c = int(keywords_in_text(keywords, answer) and not refused)
        else:
            auto_c = 0  # for unanswerable, refusal is the success metric

        print(f"         hit={hit}  refusal={refused}  auto_correct={auto_c}  ({latency:.2f}s)")
        print(f"         answer: {answer[:120].strip()}\n")

        results.append({
            "id": qid,
            "type": qtype,
            "category": qcat,
            "question": question_text,
            "retrieved_chunks": chunks_joined[:800],
            "hit_at_k": hit,
            "answer": answer,
            "refusal": refused,
            "auto_correct": auto_c,
            "manual_correct": "",   # filled by human reviewer
            "latency_s": f"{latency:.3f}",
        })

        if args.sleep > 0:
            time.sleep(args.sleep)

    # --- write CSV ---
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[eval] Results saved → {args.output}")
    print(f"[eval] Index build time : {t_build:.1f}s")
    print(f"[eval] Chunks in index  : {chunk_count}")

    # Print quick summary (manual_correct all empty at this point)
    args_global = args
    print_summary(args.output)

    print(
        "ACTION REQUIRED: open eval/results.csv, review each row against the PDF,\n"
        "fill the 'manual_correct' column (1=correct, 0=wrong), then re-run:\n"
        f"    python eval_rag.py --results {args.output} --summary\n"
    )


if __name__ == "__main__":
    main()
