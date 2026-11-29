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
  hit@k          – for answerable Qs: at least one retrieval_keywords entry (falls back to
                   keywords) appears in the retrieved chunks, i.e. the gold chunk was retrieved
  auto_correct   – ALL answer keywords present in the generated answer and no refusal
                   (auto proxy only; matching ignores Vietnamese accents)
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
import re
import sys
import time
import unicodedata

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


def strip_accents(text: str) -> str:
    """Remove Vietnamese diacritics (and map d-stroke to d)."""
    text = unicodedata.normalize("NFD", text).replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def normalize_text(text: str) -> str:
    """Lowercase, strip diacritics, collapse whitespace.

    The sample PDF is a scan with an OCR text layer, so accents are often wrong or missing
    ("tín chỉ" -> "tin chi"). Matching without accents makes the checks robust to that.
    """
    return re.sub(r"\s+", " ", strip_accents(text).lower()).strip()


def answer_is_refusal(text: str) -> bool:
    t = normalize_text(text)
    return any(normalize_text(p) in t for p in REFUSAL_PHRASES)


def keyword_matches(kw: str, norm_text: str) -> bool:
    """Match a single keyword against already-normalized text.
    Keywords prefixed with 're:' are regexes (write them WITHOUT accents, case-insensitive);
    all other keywords use accent-insensitive substring matching.
    """
    if kw.startswith("re:"):
        pattern = strip_accents(kw[3:])
        return re.search(pattern, norm_text, flags=re.IGNORECASE) is not None
    return normalize_text(kw) in norm_text


def keywords_in_text(keywords: list, text: str, mode: str = "any") -> bool:
    """mode='any': at least one keyword matches; mode='all': every keyword matches."""
    if not keywords:
        return False
    norm = normalize_text(text)
    fn = all if mode == "all" else any
    return fn(keyword_matches(kw, norm) for kw in keywords)


def retrieval_kws(q: dict) -> list:
    """Keywords identifying the gold chunk (falls back to answer keywords)."""
    return q.get("retrieval_keywords") or q.get("keywords", [])


def validate_keywords(questions: list) -> None:
    """Abort if any answerable keyword is shorter than 4 chars and not a regex."""
    errors = []
    for q in questions:
        if q.get("type") != "answerable":
            continue
        qid = q["id"]
        for kw in q.get("keywords", []) + q.get("retrieval_keywords", []):
            if kw.startswith("re:"):
                try:
                    re.compile(strip_accents(kw[3:]), flags=re.IGNORECASE)
                except re.error as exc:
                    errors.append(f"  Q{qid:02d}: invalid regex {kw!r} ({exc})")
            elif len(kw.strip()) < 4:
                errors.append(
                    f"  Q{qid:02d}: keyword {kw!r} is shorter than 4 characters and not a regex ('re:...')"
                )
    if errors:
        print("ERROR: Keyword validation failed:", file=sys.stderr)
        for err in errors:
            print(err, file=sys.stderr)
        sys.exit(1)


def check_keyword_specificity(questions: list, chunks: list, warn_ratio: float = 0.10) -> None:
    """Print chunk match counts for every answerable keyword and warn if >10% of chunks."""
    total = len(chunks)
    norm_chunks = [normalize_text(c) for c in chunks]
    print(f"\n=== Keyword Specificity Check (total chunks = {total}) ===")
    warnings = []
    for q in questions:
        if q.get("type") != "answerable":
            continue
        qid = q["id"]
        for kw in retrieval_kws(q):
            matched = sum(1 for c in norm_chunks if keyword_matches(kw, c))
            ratio = (matched / total) if total else 0.0
            flag = "  [WARN >10%]" if ratio > warn_ratio else ""
            print(f"  Q{qid:02d}  {kw!r:28s} -> {matched:2d}/{total} chunks ({100 * ratio:5.1f}%){flag}")
            if ratio > warn_ratio:
                warnings.append((qid, kw, matched, total, ratio))
    if warnings:
        print(f"\n[WARN] {len(warnings)} keyword(s) appear in more than {int(warn_ratio * 100)}% of chunks:")
        for qid, kw, matched, total, ratio in warnings:
            print(f"  - Q{qid:02d} {kw!r}: {matched}/{total} ({100 * ratio:.1f}%)")
    print("=========================================================\n")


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
    p.add_argument("--check-keywords", action="store_true",
                   help="Validate keywords and print chunk specificity counts without calling Groq")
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

    # --- load & validate questions ---
    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)

    validate_keywords(questions)

    if args.check_keywords:
        from src.loader import load_pdf
        from src.chunker import chunk_text

        text = load_pdf(args.pdf)
        chunks = chunk_text(text)
        check_keyword_specificity(questions, chunks)
        return

    # --- guard: API key must exist ---
    if not os.getenv("GROQ_API_KEY"):
        print(
            "ERROR: GROQ_API_KEY not set.\n"
            "Create a .env file with  GROQ_API_KEY=<your-key>  and re-run.",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- build / load RAG index ---
    print("\n[eval] Loading embedding model (excluded from build time)...")
    from src.embedder import embed_query
    embed_query("warm up")

    print(f"[eval] Building index from: {args.pdf}")
    t_build_start = time.perf_counter()

    # RAGPipeline imports embedder at module level (loads BGE-M3 ~2 GB).
    # We import here so the build timer captures only the PDF→ChromaDB step.
    from src.rag import RAGPipeline
    from src.vector_store import retrieve

    rag = RAGPipeline(pdf_path=args.pdf)

    t_build = time.perf_counter() - t_build_start
    chunk_count = rag.collection.count()
    print(f"[eval] Index ready: {chunk_count} chunks in {t_build:.1f}s")

    # --- keyword specificity check against indexed chunks ---
    indexed_chunks = rag.collection.get(include=["documents"]).get("documents", [])
    check_keyword_specificity(questions, indexed_chunks)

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
        hit = int(keywords_in_text(retrieval_kws(q), chunks_joined, "any")) if qtype == "answerable" else 0
        refused = int(answer_is_refusal(answer))

        if qtype == "answerable":
            auto_c = int(keywords_in_text(keywords, answer, "all") and not refused)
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
