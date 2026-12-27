"""The scores we report. Every percentage is reported with its number of cases."""
import re
from collections import Counter

# Ombudsman outcome -> the verdict we expect. Part payments count as questionable.
EXPECTED = {"insurer": "justified", "customer": "questionable", "partial": "questionable"}


def outcome_match(verdicts: dict[str, str], outcomes: dict[str, str]) -> dict:
    """"Not enough evidence" is never a match, and is also counted on its own."""
    n = len(outcomes)
    matched = sum(verdicts.get(case) == EXPECTED[outcome] for case, outcome in outcomes.items())
    unsure = sum(verdicts.get(case) == "not enough evidence" for case in outcomes)
    return {"n": n, "matched": matched, "match_rate": matched / n, "not_enough_evidence": unsure}


def most_common_guess(train: dict[str, str], outcomes: dict[str, str]) -> dict:
    """Score of always giving the verdict that is most common in the `train` outcomes."""
    guess = Counter(EXPECTED[o] for o in train.values()).most_common(1)[0][0]
    return {"guess": guess, **outcome_match({case: guess for case in outcomes}, outcomes)}


def squash(text: str) -> str:
    """Keep letters and digits only, so spacing and quote marks never matter."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def clause_found(chunk_texts: list[str], gold_phrases: list[str]) -> bool:
    """True if any returned chunk contains the opening words of a correct clause."""
    chunks = [squash(t) for t in chunk_texts]
    return any(squash(phrase) in chunk for phrase in gold_phrases for chunk in chunks)


def recall_at_k(found: list[bool]) -> dict:
    return {"n": len(found), "found": sum(found), "recall": sum(found) / len(found) if found else 0.0}
