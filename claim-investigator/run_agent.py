"""Run the ReAct agent over development cases and score the results.

Usage:
    DATA_DIR=.. LLM_API_KEY=<your-key> python run_agent.py            # all dev cases
    DATA_DIR=.. LLM_API_KEY=<your-key> python run_agent.py --limit 5  # quick smoke test
    DATA_DIR=.. LLM_API_KEY=<your-key> python run_agent.py --locked   # the 35 locked cases: ONCE, when the design is final

Results are stored in results/agent_dev.db (SQLite). The script can be stopped
and restarted: cases already in the DB are skipped automatically.
"""
import argparse
import csv
import json
import re
import sqlite3

from investigator.agent import CallMeter, all_rules, investigate
from investigator.config import DEV_CASES, LOCKED_CASES, STRONG_MODEL
from investigator.detect import latest_year
from investigator.parallel import MAX_FAILURES, run_all
from investigator.scoring import EXPECTED
from run_plain_rag import RESULTS_DIR, build_policy_map, init_db, load_policy, print_scores, save_result

DB_PATH = RESULTS_DIR / "agent_dev.db"
LOCKED_DB = RESULTS_DIR / "agent_locked.db"


def load_locked_cases() -> list[dict]:
    """The locked test cases. The year comes from the ID: "y15-016" is from 2015, "g27-022" and "m28-06" from 2017."""
    with open(LOCKED_CASES, newline="", encoding="utf-8-sig") as f:
        cases = [row for row in csv.DictReader(f) if row["split"] == "test"]
    for case in cases:
        year = re.match(r"y(\d\d)-", case["case_id"])
        case["award_period"] = f"20{year[1]}" if year else "2017"
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4, help="cases to run at the same time")
    parser.add_argument("--locked", action="store_true", help="run the locked test cases, and print totals only")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    db_path = LOCKED_DB if args.locked else DB_PATH
    conn = sqlite3.connect(db_path)
    init_db(conn)
    done = {row[0] for row in conn.execute("SELECT case_id FROM results")}

    all_cases = load_locked_cases() if args.locked else [json.loads(line) for line in open(DEV_CASES)]
    cases = all_cases[:args.limit] if args.limit else all_cases
    all_outcomes = {c["case_id"]: c["outcome"] for c in all_cases}
    outcomes = {c["case_id"]: c["outcome"] for c in cases}

    policy_map = build_policy_map(all_cases)
    policy_cache: dict[str, list] = {}

    to_run = [c for c in cases if c["case_id"] not in done]
    print(f"Cases: {len(cases)}  already done: {len(cases) - len(to_run)}  to run: {len(to_run)}")
    if to_run:
        print(f"Model: {STRONG_MODEL}  DB: {db_path}\n")

    for case in to_run:         # read the PDFs first, because PyMuPDF must not be used by several threads
        load_policy(policy_map.get(case["case_id"], ""), policy_cache)
    all_rules()

    def work(case):
        meter = CallMeter()
        chunks = policy_cache[policy_map.get(case["case_id"], "")]
        # The decision came after the rejection, so rules from later years cannot apply
        return investigate(case["input_text"], chunks, latest_year(case["award_period"]), meter), meter, chunks

    failed = 0
    for i, (case, result, error) in enumerate(run_all(work, to_run, args.workers), 1):
        case_id = case["case_id"]
        if error:
            failed += 1
            print(f"  [{i}/{len(to_run)}] {'' if args.locked else case_id}  ERROR: {str(error)[:200]}", flush=True)
            continue
        answer, meter, chunks = result
        save_result(conn, case_id, answer.verdict, answer.reason, answer.citations,
                    meter.input_tokens, meter.output_tokens, meter.seconds, answer.searches)
        if args.locked:
            print(f"  [{i}/{len(to_run)}] saved", flush=True)
            continue
        expected = EXPECTED[case["outcome"]]
        mark = "✓" if answer.verdict == expected else "✗"
        print(f"  [{i}/{len(to_run)}] {case_id}  {mark} got={answer.verdict!r:21s}"
              f"  want={expected!r:14s}  {meter.input_tokens}in {meter.output_tokens}out"
              f"  {meter.seconds:.1f}s{'' if chunks else '  (no policy)'}", flush=True)
    if failed:
        print(f"{failed} cases failed. The run stops after {MAX_FAILURES} failures in a row.")

    rows = [row for row in conn.execute("SELECT case_id, verdict, input_tokens, output_tokens FROM results")
            if row[0] in outcomes]
    if rows:
        print_scores({r[0]: r[1] for r in rows}, outcomes, all_outcomes, label="ReAct agent (keyword k=5)")
        if len(rows) < len(cases):
            print(f"{len(cases) - len(rows)} cases have no result yet and count as misses. Run again to retry them.")
        print(f"Tokens: {sum(r[2] for r in rows):,} in  {sum(r[3] for r in rows):,} out")
    conn.close()


if __name__ == "__main__":
    main()
