"""RAGAS-style scores for the agent's saved answers. The agent itself is not run again.

Usage:
    DATA_DIR=.. LLM_API_KEY=<your-key> python run_eval.py
    DATA_DIR=.. python run_eval.py      # no key: everything except new faithfulness scores

Reads results/agent_dev.db. Faithfulness scores are stored in results/faithfulness_scores.db,
so the script can be stopped and restarted. A case is judged again only if its reason,
its cited text or the judge model has changed.
"""
import csv
import hashlib
import json
import re
import sqlite3
import sys
from collections import defaultdict

from investigator.agent import rules_search
from investigator.config import DEV_CASES, GOLD_CLAUSES, LLM_API_KEY, SMALL_MODEL, STRONG_MODEL
from investigator.llm import LLM
from investigator.parallel import MAX_FAILURES, run_all
from investigator.scoring import clause_found, outcome_match, recall_at_k
from investigator.search import KeywordSearch
from run_agent import DB_PATH as AGENT_DB
from run_plain_rag import RESULTS_DIR, build_policy_map, load_policy

SCORES_DB = RESULTS_DIR / "faithfulness_scores.db"
JUDGE_MODEL = SMALL_MODEL or STRONG_MODEL
TOP_K = 5
WORKERS = 4             # answers judged at the same time

JUDGE_SYSTEM = "You check whether an agent's reasoning is supported by policy excerpts."
JUDGE_PROMPT = """Policy excerpts:
{retrieved_text}

Agent's reasoning:
{reason}

On a scale of 1-5, how well does the reasoning follow from the excerpts above?
Reply with only a single integer 1-5."""


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def load_answers() -> dict[str, dict]:
    """The saved answers. `searches` is None for files made before searches were saved."""
    if not AGENT_DB.exists():
        sys.exit(f"{AGENT_DB} not found. Run run_agent.py first.")
    conn = sqlite3.connect(f"{AGENT_DB.resolve().as_uri()}?mode=ro", uri=True)
    saved = "searches" in {row[1] for row in conn.execute("PRAGMA table_info(results)")}
    rows = conn.execute(f"SELECT case_id, verdict, reason, citations, {'searches' if saved else 'NULL'} FROM results").fetchall()
    conn.close()
    return {case_id: {"verdict": verdict, "reason": reason or "", "citations": json.loads(citations or "[]"),
                      "searches": json.loads(searches) if searches else None}
            for case_id, verdict, reason, citations, searches in rows}


def load_gold_phrases() -> dict[str, list[str]]:
    """case_id -> opening words of each correct clause. Some cases have more than one."""
    phrases = defaultdict(list)
    with open(GOLD_CLAUSES, newline="") as f:
        for row in csv.DictReader(f):
            phrases[row["case_id"]].append(row["opening_words"])
    return phrases


def cited_chunks(citations: list[str], policy_chunks: list) -> list:
    """Turn saved chunk ids back into chunks. Rules are only loaded if one is cited."""
    by_id = {c.chunk_id: c for c in policy_chunks}
    if any(c not in by_id for c in citations):
        by_id |= {c.chunk_id: c for c in rules_search().chunks}
    missing = [c for c in citations if c not in by_id]
    if missing:
        raise KeyError(f"Cited chunks no longer exist: {missing}. Has the chunking or DATA_DIR changed?")
    return [by_id[c] for c in citations]


def clause_precision(reason: str, chunk_texts: list[str]) -> float | None:
    """Fraction of the clause numbers in `reason` (such as 4.23) that appear in the chunks.

    None if the reason names no clause number. 4.2 does not count as found inside 4.23 or 14.2.
    """
    numbers = set(re.findall(r"\d+(?:\.\d+)+", reason))
    text = "\n".join(chunk_texts)
    return mean([bool(re.search(rf"(?<![\d.]){re.escape(n)}(?!\.?\d)", text)) for n in numbers])


def parse_score(text: str) -> int | None:
    """The last digit from 1 to 5, because some models think out loud before they answer.

    Mentions of the scale ("4/5", "4 out of 5", "1-5") are removed first, or their 5 would be the score.
    """
    digits = re.findall(r"[1-5]", re.sub(r"(?:/|\bout of|\b1\s*[-–])\s*5\b", " ", text))
    return int(digits[-1]) if digits else None


def judge_faithfulness(prompts: dict[str, str], conn: sqlite3.Connection, llm: LLM | None,
                       workers: int = 1) -> dict[str, int]:
    """Score each prompt, reusing saved scores. With no `llm`, only saved scores are returned."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            case_id     TEXT PRIMARY KEY,
            score       INTEGER,
            model       TEXT,
            prompt_hash TEXT,
            ran_at      TEXT DEFAULT (datetime('now'))
        )
    """)
    hashes = {case: hashlib.sha256(prompt.encode()).hexdigest() for case, prompt in prompts.items()}
    scores = {case: score for case, score, model, saved_hash
              in conn.execute("SELECT case_id, score, model, prompt_hash FROM scores")
              if model == JUDGE_MODEL and hashes.get(case) == saved_hash}
    to_run = [case for case in prompts if case not in scores]
    print(f"Faithfulness: {len(prompts)} cases  already judged: {len(scores)}  to judge: {len(to_run)}")
    if to_run and llm is None:
        print("  LLM_API_KEY is not set, so no new cases are judged.")
        return scores
    failed = 0
    judged = run_all(lambda case: llm.ask(JUDGE_SYSTEM, prompts[case]).text, to_run, workers)
    for i, (case, reply, error) in enumerate(judged, 1):
        if error:
            failed += 1
            print(f"  [{i}/{len(to_run)}] {case}  ERROR: {error}", flush=True)
            continue
        score = parse_score(reply)
        if score is None:
            print(f"  [{i}/{len(to_run)}] {case}  UNREADABLE, not saved: {reply[:80]!r}", flush=True)
            continue
        scores[case] = score
        conn.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,datetime('now'))",
                     (case, score, JUDGE_MODEL, hashes[case]))
        conn.commit()
        print(f"  [{i}/{len(to_run)}] {case}  {score}/5", flush=True)
    if failed:
        print(f"  {failed} failed. Judging stops after {MAX_FAILURES} errors in a row. Run again to continue.")
    return scores


def show(value: float | None, digits: int, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def main():
    cases = {c["case_id"]: c for c in map(json.loads, open(DEV_CASES))}
    answers = {case: a for case, a in load_answers().items() if case in cases}
    gold = load_gold_phrases()
    policy_map, policy_cache = build_policy_map(), {}

    found, read, precisions, overlaps, prompts = [], [], [], [], {}
    rule_citations = citations = 0
    for case_id, case in cases.items():
        doc_id = policy_map.get(case_id)
        chunks = load_policy(doc_id, policy_cache) if doc_id else []
        top = KeywordSearch(chunks).search(case["input_text"], TOP_K) if chunks else []
        if case_id in gold:
            found.append(clause_found([c.text for c in top], gold[case_id]))

        answer = answers.get(case_id)
        if answer and answer["searches"] is not None and case_id in gold:
            ids = list(dict.fromkeys(c for search in answer["searches"] for c in search["chunks"]))
            read.append(clause_found([c.text for c in cited_chunks(ids, chunks)], gold[case_id]))
        if not answer or not answer["citations"]:
            continue
        cited = cited_chunks(answer["citations"], chunks)
        citations += len(cited)
        rule_citations += sum(c not in chunks for c in cited)
        overlaps.append(mean([c in top for c in cited]))
        precision = clause_precision(answer["reason"], [c.text for c in cited])
        if precision is not None:
            precisions.append(precision)
        if answer["reason"].strip():
            prompts[case_id] = JUDGE_PROMPT.format(
                retrieved_text="\n\n".join(c.text for c in cited), reason=answer["reason"])

    llm = LLM(JUDGE_MODEL) if LLM_API_KEY not in ("", "set-in-environment") else None
    conn = sqlite3.connect(SCORES_DB)
    scores = judge_faithfulness(prompts, conn, llm, WORKERS)
    conn.close()

    correct = outcome_match({case: a["verdict"] for case, a in answers.items()},
                            {case: c["outcome"] for case, c in cases.items()})
    recall, agent_recall = recall_at_k(found), recall_at_k(read)
    not_judged = len(prompts) - len(scores)
    table = [
        ("Answer correctness:", f"{correct['matched']}/{correct['n']} = {correct['match_rate']:.1%}",
         f"({len(cases) - len(answers)} cases have no answer and count as wrong)" if len(answers) < len(cases) else ""),
        (f"Context recall@{TOP_K}:", f"{recall['found']}/{recall['n']} = {recall['recall']:.1%}",
         "(gold-clause cases only, searching with the case text)"),
        ("Agent recall:", f"{agent_recall['found']}/{agent_recall['n']} = {agent_recall['recall']:.1%}" if read else "n/a",
         "(gold-clause cases only, everything the agent read)"),
        ("Faithfulness:", show(mean(list(scores.values())), 1, "/5.0"),
         f"(LLM judge on the cited chunks, N={len(scores)}" + (f", {not_judged} not judged)" if not_judged else ")")),
        ("Citation precision:", show(mean(precisions), 2),
         f"(clause numbers in the reasoning found in the cited chunks, N={len(precisions)})"),
        ("Citation overlap:", show(mean(overlaps), 2),
         f"(cited chunks that are also in the recall@{TOP_K} search, N={len(overlaps)})"),
        ("Rules cited:", f"{rule_citations}/{citations}", "(citations that come from the IRDAI rules)"),
    ]
    print(f"\n=== RAGAS-style Evaluation (dev, {len(cases)} cases) ===")
    for name, value, note in table:
        print(f"{name:<21}{value:<15}{note}".rstrip())


if __name__ == "__main__":
    main()
