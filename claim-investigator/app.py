"""A one-page app: paste a rejection letter, pick the policy, and see the agent's verdict.

Usage:
    DATA_DIR=.. LLM_API_KEY=<your-key> streamlit run app.py --server.address localhost

Colours and fonts are in .streamlit/config.toml, and layout details in style.css.
"""
import csv
import json
import re
from datetime import date
from html import escape
from pathlib import Path

import streamlit as st

from investigator.agent import investigate, rules_search
from investigator.chunking import fixed_chunks, read_pages
from investigator.config import DEV_CASES, GOLD_CLAUSES, LLM_API_KEY, POLICY_DIR
from investigator.detect import detect_policy, latest_year

UNKNOWN = "Unknown / auto-detect"
ANY_YEAR = "Not sure"
OWN_LETTER = "— paste your own —"
# verdict -> (text colour, background, what it means for the customer)
VERDICT_STYLE = {
    "questionable": ("#17693f", "#e3f1e9", "The claim may have been rejected unfairly."),
    "justified": ("#a52a22", "#f9e7e5", "The policy appears to support the rejection."),
    "not enough evidence": ("#59626f", "#e6e9ee", "There was not enough information to decide."),
}
RULE_TITLES = {
    "reg2013": "IRDA Health Insurance Regulations, 2013",
    "reg2016": "IRDAI Health Insurance Regulations, 2016",
    "std2016": "IRDAI Guidelines on Standardization in Health Insurance, 2016",
    "clar": "IRDAI circular, December 2016",
    "mc2024": "IRDAI Master Circular on Health Insurance Business, 2024",
}


def load_examples() -> dict[str, tuple[str, int | None]]:
    """case_id -> (letter, year decided), for the development cases only. The outcome is left out on purpose."""
    if not DEV_CASES.exists():
        return {}
    with open(DEV_CASES) as f:
        return {case["case_id"]: (case["input_text"], latest_year(case.get("award_period", ""))) for case in map(json.loads, f)}


def load_example_policies() -> dict[str, str]:
    """case_id -> policy PDF filename, for the cases whose policy is known."""
    if not GOLD_CLAUSES.exists():
        return {}
    with open(GOLD_CLAUSES, newline="") as f:
        return {row["case_id"]: f"{row['doc_id']}.pdf" for row in csv.DictReader(f)}


def fill_in_example() -> None:
    """Runs when another example is chosen. "Paste your own" empties the form again."""
    case_id = st.session_state.example
    st.session_state.letter, year = examples.get(case_id, ("", None))
    st.session_state.year = year if year in years else ANY_YEAR
    policy = example_policies.get(case_id)
    st.session_state.policy = policy if policy in policies else UNKNOWN


def load_policy_list() -> list[dict]:
    path = POLICY_DIR.parent / "policies.json"
    return json.loads(path.read_text()) if path.exists() else []


def load_titles(policy_list: list[dict]) -> dict[str, str]:
    """doc_id -> a readable name, for every policy and rules document."""
    return RULE_TITLES | {p["doc_id"]: f"{p['insurer']}, {p['product']}, {p['year']}" for p in policy_list}


def show_legend() -> None:
    """What the finding can be, shown before the first investigation."""
    rows = "".join(f'<dt style="color:{colour}">{verdict.capitalize()}</dt><dd>{meaning}</dd>'
                   for verdict, (colour, _, meaning) in VERDICT_STYLE.items())
    st.html('<div class="legend"><p>Add the rejection letter and choose the policy. The finding appears here, with '
            f"the reasoning and the wording it relies on. It will be one of three.</p><dl>{rows}</dl></div>")


def show_answer(answer, policy_chunks: list) -> None:
    colour, background, meaning = VERDICT_STYLE[answer.verdict]
    st.html(f'<div class="verdict" style="background:{background}"><strong style="color:{colour}">'
            f"{answer.verdict.capitalize()}</strong><span>{meaning}</span></div>")
    st.subheader("Reason", anchor=False)
    st.html(f'<p class="reason">{escape(answer.reason) or "No reason was given."}</p>')
    st.subheader("Citations", anchor=False)
    if not answer.citations:
        st.html('<p class="reason">No extracts were cited.</p>')
        return
    by_id = {chunk.chunk_id: chunk for chunk in policy_chunks}
    if any(citation not in by_id for citation in answer.citations):
        by_id |= {chunk.chunk_id: chunk for chunk in rules_search().chunks}
    for citation in answer.citations:
        chunk = by_id[citation]
        text = re.sub("[\ue000-\uf8ff]", "", chunk.text)     # bullet symbols from PDF fonts, shown as empty boxes
        with st.expander(f"{titles.get(chunk.doc_id, chunk.doc_id)}, page {chunk.page}"):
            st.html(f'<p class="excerpt">… {escape(text)} …</p>')


st.set_page_config(page_title="Claim Investigator", page_icon=":material/policy:", layout="wide")
st.html(Path(__file__).parent / "style.css")
st.html("""<div class="masthead"><h1>Claim Investigator</h1>
<p>Checks a rejected health insurance claim against the policy wording and the IRDAI rules.</p></div>""")

policies = sorted(path.name for path in POLICY_DIR.glob("*.pdf"))
years = list(range(date.today().year, 2012, -1))
policy_list = load_policy_list()
examples, example_policies, titles = load_examples(), load_example_policies(), load_titles(policy_list)
claim_column, finding_column = st.columns([6, 5], gap="large")

with claim_column, st.container(key="claim", border=True):
    st.header("The claim", anchor=False)
    if not policies:
        st.warning(f"No policy PDFs found in {POLICY_DIR}. Is DATA_DIR set?")
    st.selectbox("Load example case", [OWN_LETTER, *examples], key="example", on_change=fill_in_example)
    letter = st.text_area("Rejection letter", key="letter", height=280, placeholder="Paste the rejection letter here")
    policy = st.selectbox("Policy", [UNKNOWN, *policies], key="policy")
    if policy == UNKNOWN:
        detected = detect_policy(letter, policy_list)
        if detected and f"{detected}.pdf" in policies:
            policy = f"{detected}.pdf"
            st.caption(f"Found in the letter: {titles[detected]}. If this is wrong, choose the policy above.")
        elif not letter.strip():
            st.caption("Leave this to look for the policy in the letter, or choose it yourself.")
        else:
            st.caption("The letter does not clearly name a policy we have. Choose it above, or only the IRDAI rules "
                       "are searched.")
    else:
        st.caption(titles.get(Path(policy).stem, ""))
    year = st.selectbox("Year of the rejection", [ANY_YEAR, *years], key="year",
                        help="IRDAI rules issued after this year are not used.")
    clicked = st.button("Investigate", type="primary", width="stretch")
    ready = False
    if clicked and not letter.strip():
        st.warning("Paste the rejection letter first.")
    elif clicked and LLM_API_KEY in ("", "set-in-environment"):
        st.error("LLM_API_KEY is not set. Set it and restart the app.")
    else:
        ready = clicked
    st.caption("For information only — not legal advice.")

with finding_column, st.container(key="finding"):
    st.header("The finding", anchor=False)
    if not ready:
        show_legend()
    else:
        answer = None
        try:
            with st.spinner("Investigating. This can take a few minutes."):
                chunks = []
                if policy != UNKNOWN:
                    path = POLICY_DIR / policy
                    chunks = fixed_chunks(path.stem, read_pages(path))
                answer = investigate(letter, chunks, None if year == ANY_YEAR else year)
        except Exception as exc:
            st.error(f"The investigation failed. Please try again in a few minutes. ({exc})")
        if answer:
            show_answer(answer, chunks)
