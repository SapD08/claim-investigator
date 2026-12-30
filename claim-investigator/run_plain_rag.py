"""Run the plain-RAG baseline over development cases and score the results.

Usage:
    LLM_API_KEY=<your-key> python run_plain_rag.py          # all dev cases
    LLM_API_KEY=<your-key> python run_plain_rag.py --limit 5  # quick smoke test

Results are stored in results/plain_rag_dev.db (SQLite). The script can be
stopped and restarted — cases already in the DB are skipped automatically.
"""
import argparse
import csv
import json
import sqlite3
from pathlib import Path

from investigator.chunking import fixed_chunks, read_pages
from investigator.config import DEV_CASES, GOLD_CLAUSES, POLICY_DIR, STRONG_MODEL
from investigator.llm import LLM
from investigator.plain_rag import answer_case
from investigator.scoring import EXPECTED, most_common_guess, outcome_match
from investigator.search import KeywordSearch

RESULTS_DIR = Path(__file__).parent / "results"
DB_PATH = RESULTS_DIR / "plain_rag_dev.db"
POLICIES_META = POLICY_DIR.parent / "policies.json"


def build_policy_map(cases: list[dict] | None = None) -> dict[str, str]:
    """case_id -> policy, for the development cases or for `cases`."""
    case_to_doc: dict[str, str] = {}
    if GOLD_CLAUSES.exists():
        with open(GOLD_CLAUSES, newline="") as f:
            for row in csv.DictReader(f):
                case_to_doc[row["case_id"]] = row["doc_id"]
    if POLICIES_META.exists():
        meta = json.loads(POLICIES_META.read_text())
        insurer_to_docs: dict[str, list[str]] = {}
        for doc in meta:
            key = doc["insurer"].lower().strip()
            insurer_to_docs.setdefault(key, []).append(doc["doc_id"])
        for case in cases if cases is not None else map(json.loads, open(DEV_CASES)):
            case_id = case["case_id"]
            if case_id in case_to_doc:
                continue
            insurer = case.get("insurer", "").lower().strip()
            if insurer in insurer_to_docs:
                case_to_doc[case_id] = insurer_to_docs[insurer][0]
    return case_to_doc


def load_policy(doc_id: str, cache: dict) -> list:
    if doc_id not in cache:
        path = POLICY_DIR / f"{doc_id}.pdf"
        cache[doc_id] = fixed_chunks(doc_id, read_pages(path)) if path.exists() else []
    return cache[doc_id]


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS results (
            case_id       TEXT PRIMARY KEY,
            verdict       TEXT,
            reason        TEXT,
            citations     TEXT,
            input_tokens  INTEGER,
            output_tokens INTEGER,
            seconds       REAL,
            ran_at        TEXT DEFAULT (datetime('now')),
            searches      TEXT
        )
    """)
    if "searches" not in {row[1] for row in conn.execute("PRAGMA table_info(results)")}:
        conn.execute("ALTER TABLE results ADD COLUMN searches TEXT")       # files from before searches were saved
    conn.commit()


def save_result(conn, case_id, verdict, reason, citations, input_tokens, output_tokens, seconds,
                searches=None):
    conn.execute(
        "INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,datetime('now'),?)",
        (case_id, verdict, reason, json.dumps(citations), input_tokens, output_tokens, seconds,
         None if searches is None else json.dumps(searches)),
    )
    conn.commit()


def print_scores(results_map, outcomes, all_outcomes, label="Plain RAG (keyword k=5)"):
    score = outcome_match(results_map, outcomes)
    baseline = most_common_guess(all_outcomes, outcomes)
    n = score["n"]
    print(f"\n{'='*60}")
    print(f"{label + ':':<27}{score['matched']}/{n} = {score['match_rate']:.1%}")
    print(f"{'Always ' + repr(baseline['guess']) + ':':<27}{baseline['matched']}/{n} = {baseline['match_rate']:.1%}")
    print(f"Not-enough-evidence:       {score['not_enough_evidence']}/{n}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    done = {row[0] for row in conn.execute("SELECT case_id FROM results")}

    all_cases = [json.loads(line) for line in open(DEV_CASES)]
    cases = all_cases[:args.limit] if args.limit else all_cases
    all_outcomes = {c["case_id"]: c["outcome"] for c in all_cases}
    outcomes = {c["case_id"]: c["outcome"] for c in cases}

    policy_map = build_policy_map()
    policy_cache: dict[str, list] = {}
    llm = LLM(STRONG_MODEL)

    to_run = [c for c in cases if c["case_id"] not in done]
    n_already = len(done & set(outcomes))
    print(f"Cases: {len(cases)}  already done: {n_already}  to run: {len(to_run)}")
    if to_run:
        print(f"Model: {STRONG_MODEL}  DB: {DB_PATH}\n")

    for i, case in enumerate(to_run, 1):
        case_id = case["case_id"]
        doc_id = policy_map.get(case_id)
        chunks = load_policy(doc_id, policy_cache) if doc_id else []
        if not chunks:
            print(f"  [{i}/{len(to_run)}] {case_id}  SKIP: no policy PDF found", flush=True)
            continue
        searcher = KeywordSearch(chunks)
        try:
            answer, retrieved, reply = answer_case(case["input_text"], searcher, llm)
        except Exception as exc:
            print(f"  [{i}/{len(to_run)}] {case_id}  ERROR: {exc}", flush=True)
            continue
        save_result(conn, case_id, answer.verdict, answer.reason, answer.citations,
                    reply.input_tokens, reply.output_tokens, reply.seconds)
        expected = EXPECTED.get(case["outcome"], "?")
        mark = "✓" if answer.verdict == expected else "✗"
        print(f"  [{i}/{len(to_run)}] {case_id}  {mark} got={answer.verdict!r:15s}"
              f"  want={expected!r:14s}  {reply.input_tokens}in {reply.output_tokens}out"
              f"  {reply.seconds:.1f}s", flush=True)

    rows = conn.execute(
        "SELECT case_id, verdict, input_tokens, output_tokens FROM results WHERE case_id IN (%s)"
        % ",".join("?" * len(outcomes)), list(outcomes),
    ).fetchall()
    if rows:
        print_scores({r[0]: r[1] for r in rows}, outcomes, all_outcomes)
        total_in = sum(r[2] for r in rows)
        total_out = sum(r[3] for r in rows)
        print(f"Tokens: {total_in:,} in  {total_out:,} out"
              f"  (free tier: ₹0; paid equivalent ≈ ${total_in / 1e6 * 0.10:.2f})")
    conn.close()


if __name__ == "__main__":
    main()