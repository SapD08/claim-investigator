"""Find the customer's policy from the letter. It returns None rather than guess."""
import re

# Words that appear in too many product names to tell them apart
COMMON = set("policy insurance insurnace plan health the for of and individual indivudal standard".split())
# These insurers' short names are everyday words, so the full name is needed
FULL_NAMES = {"national": "national insurance", "oriental": "oriental insurance"}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def latest_year(text: str) -> int | None:
    years = [int(year) for year in re.findall(r"\b20[0-4]\d\b", text)]
    return max(years, default=None)


def detect_policy(letter: str, policies: list[dict]) -> str | None:
    """The doc_id of the one policy the letter names, or None if it is unclear.

    The insurer must be named. If it has several products, the letter must also name one of them.
    If a product has several editions, the newest one that is not later than the letter is used.
    """
    text = " " + " ".join(words(letter)) + " "

    def named(insurer: str) -> bool:
        name = " ".join(words(insurer))
        return f" {FULL_NAMES.get(name, name)} " in text

    insurers = {p["insurer"] for p in policies if named(p["insurer"])}
    if len(insurers) != 1:
        return None
    own = [p for p in policies if p["insurer"] in insurers]
    insurer_words = set(words(next(iter(insurers))))
    if len(own) > 1:
        # A product is named when all its telling words are in the letter. The most specific name wins.
        telling = {p["doc_id"]: {w for w in words(p["product"]) if not w.isdigit()} - COMMON - insurer_words
                   for p in own}
        own = [p for p in own if telling[p["doc_id"]] and all(f" {w} " in text for w in telling[p["doc_id"]])]
        most = max((len(telling[p["doc_id"]]) for p in own), default=0)
        own = [p for p in own if len(telling[p["doc_id"]]) == most]
        if len({frozenset(telling[p["doc_id"]]) for p in own}) != 1:
            return None
    if len(own) > 1:
        year = latest_year(letter)
        own = [p for p in own if year and int(p["year"][:4]) <= year]
        newest = max((p["year"] for p in own), default=None)
        own = [p for p in own if p["year"] == newest]
    return own[0]["doc_id"] if len(own) == 1 else None
