"""Run the ReAct agent over development cases and score the results.

Usage:
    DATA_DIR=.. LLM_API_KEY=<your-key> python run_agent.py            # all dev cases
    DATA_DIR=.. LLM_API_KEY=<your-key> python run_agent.py --limit 5  # quick smoke test

Results are stored in results/agent_dev.db (SQLite). The script can be stopped
and restarted: cases already in the DB are skipped automatically.
"""
import argparse
import json
import sqlite3

from investigator.agent import METER, investigate
from investigator.config import DEV_CASES, STRONG_MODEL
from investigator.scoring import EXPECTED
from run_plain_rag import RESULTS_DIR, build_policy_map, init_db, load_policy, print_scores, save_result

DB_PATH = RESULTS_DIR / "agent_dev.db"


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

    to_run = [c for c in cases if c["case_id"] not in done]
    print(f"Cases: {len(cases)}  already done: {len(cases) - len(to_run)}  to run: {len(to_run)}")
    if to_run:
        print(f"Model: {STRONG_MODEL}  DB: {DB_PATH}\n")

    for i, case in enumerate(to_run, 1):
        case_id = case["case_id"]
        doc_id = policy_map.get(case_id)
        METER.reset()
        try:
            chunks = load_policy(doc_id, policy_cache) if doc_id else []
            answer = investigate(case["input_text"], chunks)
        except Exception as exc:
            print(f"  [{i}/{len(to_run)}] {case_id}  ERROR: {exc}", flush=True)
            continue
        save_result(conn, case_id, answer.verdict, answer.reason, answer.citations,
                    METER.input_tokens, METER.output_tokens, METER.seconds)
        expected = EXPECTED[case["outcome"]]
        mark = "✓" if answer.verdict == expected else "✗"
        print(f"  [{i}/{len(to_run)}] {case_id}  {mark} got={answer.verdict!r:21s}"
              f"  want={expected!r:14s}  {METER.input_tokens}in {METER.output_tokens}out"
              f"  {METER.seconds:.1f}s{'' if chunks else '  (no policy)'}", flush=True)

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
