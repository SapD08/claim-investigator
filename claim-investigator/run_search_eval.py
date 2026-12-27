"""Recall@5 on development cases: is the correct clause in the first five chunks?

    python run_search_eval.py keyword
    python run_search_eval.py vector
"""
import csv
import json
import re
import sys
from collections import defaultdict

from investigator.chunking import fixed_chunks, read_pages
from investigator.config import DEV_CASES, GOLD_CLAUSES, POLICY_DIR
from investigator.scoring import clause_found, recall_at_k
from investigator.search import KeywordSearch, VectorSearch, load_embedding_model


def load_gold() -> dict[str, tuple[str, list[str]]]:
    """case_id -> (policy, opening words of each correct clause)"""
    phrases, policy = defaultdict(list), {}
    with open(GOLD_CLAUSES, newline="") as f:
        for row in csv.DictReader(f):
            policy[row["case_id"]] = row["doc_id"]
            phrases[row["case_id"]].append(row["opening_words"])
    return {case: (policy[case], phrases[case]) for case in policy}


def hide_clause_numbers(text: str) -> str:
    return re.sub(r"\d+(?:\.\d+)+(?:\([a-z]+\))?", " ", text)


def main(kind: str) -> None:
    if kind == "vector":
        model = load_embedding_model()          # load once, share across policies
        make = lambda chunks: VectorSearch(chunks, model)
    else:
        make = KeywordSearch
    cases = {c["case_id"]: c for c in map(json.loads, open(DEV_CASES))}
    gold = load_gold()
    searchers = {}
    for query_type in ("full case text", "clause numbers hidden"):
        found, missed = [], []
        for case_id, (doc_id, phrases) in gold.items():
            if doc_id not in searchers:
                searchers[doc_id] = make(fixed_chunks(doc_id, read_pages(POLICY_DIR / f"{doc_id}.pdf")))
            query = cases[case_id]["input_text"]
            if query_type != "full case text":
                query = hide_clause_numbers(query)
            hit = clause_found([c.text for c in searchers[doc_id].search(query, 5)], phrases)
            found.append(hit)
            if not hit:
                missed.append(case_id)
        score = recall_at_k(found)
        print(f"{kind}, {query_type}: {score['found']}/{score['n']} = {score['recall']:.0%}")
        print("  missed:", ", ".join(missed))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "keyword")
