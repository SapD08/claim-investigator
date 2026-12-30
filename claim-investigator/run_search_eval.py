"""Recall on development cases: is the correct clause in the first 5, 8, 10 or 20 chunks?

    python run_search_eval.py keyword
    python run_search_eval.py vector
    python run_search_eval.py hybrid             # both searches together
    python run_search_eval.py keyword --clauses  # cut policies at clauses
"""
import argparse
import csv
import json
import re
from collections import defaultdict

from investigator.chunking import clause_chunks, fixed_chunks, read_pages
from investigator.config import DEV_CASES, GOLD_CLAUSES, POLICY_DIR
from investigator.scoring import clause_found, recall_at_k
from investigator.search import HybridSearch, KeywordSearch, VectorSearch, load_embedding_model

TOP = (5, 8, 10, 20)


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


def main(kind: str, cut) -> None:
    if kind == "keyword":
        make = KeywordSearch
    else:
        model = load_embedding_model()          # load once, share across policies
        search = {"vector": VectorSearch, "hybrid": HybridSearch}[kind]
        make = lambda chunks: search(chunks, model)
    cases = {c["case_id"]: c for c in map(json.loads, open(DEV_CASES))}
    searchers = {}
    for query_type in ("full case text", "clause numbers hidden"):
        places = {}         # case_id -> place of the first chunk with a correct clause
        for case_id, (doc_id, phrases) in load_gold().items():
            if doc_id not in searchers:
                searchers[doc_id] = make(cut(doc_id, read_pages(POLICY_DIR / f"{doc_id}.pdf")))
            query = cases[case_id]["input_text"]
            if query_type != "full case text":
                query = hide_clause_numbers(query)
            results = searchers[doc_id].search(query, max(TOP))
            places[case_id] = next((n for n, c in enumerate(results, 1) if clause_found([c.text], phrases)), 999)
        print(f"{kind}, {query_type}")
        for k in TOP:
            score = recall_at_k([place <= k for place in places.values()])
            print(f"  in the first {k:<3}{score['found']}/{score['n']} = {score['recall']:.0%}")
        print("  not in the first 5:", ", ".join(case for case, place in places.items() if place > 5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", nargs="?", default="keyword", choices=["keyword", "vector", "hybrid"])
    parser.add_argument("--clauses", action="store_true", help="cut policies at clauses, not every 200 words")
    args = parser.parse_args()
    main(args.kind, clause_chunks if args.clauses else fixed_chunks)
