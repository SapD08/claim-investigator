import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from investigator import agent, config
from investigator.chunking import Chunk
from investigator.plain_rag import Answer

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The app with one small policy and a fake agent. `app.calls` records what the agent was given."""
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "4.23 Outpatient treatment is not covered")
        pdf.save(tmp_path / "star-2015.pdf")
    monkeypatch.setattr(config, "POLICY_DIR", tmp_path)
    monkeypatch.setattr(config, "LLM_API_KEY", "test")
    cases = [{"case_id": c, "input_text": f"Letter {c}", "outcome": "SECRET",
              "award_period": "Apr-Sep 2015"} for c in ("a-1", "b-2", "c-3")]
    (tmp_path / "dev.jsonl").write_text("\n".join(map(json.dumps, cases)))
    (tmp_path / "gold.csv").write_text("case_id,doc_id\na-1,star-2015\nc-3,no-such-pdf\n")
    monkeypatch.setattr(config, "DEV_CASES", tmp_path / "dev.jsonl")
    monkeypatch.setattr(config, "GOLD_CLAUSES", tmp_path / "gold.csv")
    calls, result = [], [Answer("questionable", "Costs $5 *or* <b>$6</b>.", ["reg2016#3"])]

    def fake(input_text, policy_chunks, year):
        calls.append((input_text, policy_chunks, year))
        if isinstance(result[0], Exception):
            raise result[0]
        return result[0]

    monkeypatch.setattr(agent, "investigate", fake)
    rule = Chunk("reg2016#3", "reg2016", 7, "\uf0b7 Reasons must be given in <writing>")
    monkeypatch.setattr(agent, "rules_search", lambda: SimpleNamespace(chunks=[rule]))
    test = AppTest.from_file(APP, default_timeout=20).run()
    test.calls, test.result = calls, result
    return test


def click(app, letter="My claim was rejected"):
    app.text_area[0].set_value(letter)
    app.button[0].click().run()
    assert not app.exception
    return page_html(app)


def page_html(app):
    return "\n".join(element.proto.body for element in app.get("html"))


def test_first_page(app):
    assert app.selectbox("policy").options == ["Unknown / auto-detect", "star-2015.pdf"]
    assert app.selectbox("policy").value == "Unknown / auto-detect"
    assert "For information only — not legal advice." in [c.value for c in app.caption]
    assert all(verdict in page_html(app) for verdict in ("Questionable", "Justified", "Not enough evidence"))
    assert app.calls == []


def test_unknown_policy_sends_no_chunks(app):
    click(app)
    assert app.calls == [("My claim was rejected", [], None)]


def test_policy_named_in_the_letter_is_used(tmp_path, app):
    entry = {"doc_id": "star-2015", "insurer": "Star Health", "product": "Star Comprehensive", "year": "2015-2016"}
    (tmp_path.parent / "policies.json").write_text(json.dumps([entry]))
    try:
        click(app, letter="Star Health rejected my claim")
    finally:
        (tmp_path.parent / "policies.json").unlink()
    assert len(app.calls[0][1]) == 1
    assert any("Found in the letter: Star Health, Star Comprehensive" in c.value for c in app.caption)


def test_year_is_passed_on(app):
    app.selectbox("example").set_value("a-1").run()
    assert app.selectbox("year").value == 2015
    app.button[0].click().run()
    assert app.calls[0][2] == 2015


def test_selected_policy_is_read(app):
    app.selectbox("policy").set_value("star-2015.pdf")
    click(app)
    [chunk] = app.calls[0][1]
    assert (chunk.chunk_id, chunk.text) == ("star-2015#0", "4.23 Outpatient treatment is not covered")


@pytest.mark.parametrize("verdict, colour", [
    ("questionable", "#17693f"), ("justified", "#a52a22"), ("not enough evidence", "#59626f")])
def test_verdict_colours(app, verdict, colour):
    app.result[0] = Answer(verdict, "Because.", [])
    page = click(app)
    assert f'<strong style="color:{colour}">{verdict.capitalize()}</strong>' in page
    assert "No extracts were cited" in page


def test_model_text_is_never_treated_as_html(app):
    page = click(app)
    assert "Costs $5 *or* &lt;b&gt;$6&lt;/b&gt;." in page
    assert "Reasons must be given in &lt;writing&gt;" in page and "\uf0b7" not in page


def test_citations_name_the_document_and_page(app):
    app.result[0] = Answer("justified", "Because.", ["star-2015#0", "reg2016#3"])
    app.selectbox("policy").set_value("star-2015.pdf")
    page = click(app)
    assert [e.label for e in app.expander] == ["star-2015, page 1", "IRDAI Health Insurance Regulations, 2016, page 7"]
    assert "4.23 Outpatient treatment is not covered" in page


def test_problems_are_explained(app, monkeypatch):
    click(app, letter="  ")
    assert "Paste the rejection letter" in app.warning[0].value and app.calls == []
    app.result[0] = RuntimeError("503")
    click(app)
    assert "503" in app.error[0].value
    monkeypatch.setattr(config, "LLM_API_KEY", "set-in-environment")
    click(app)
    assert "LLM_API_KEY is not set" in app.error[0].value and len(app.calls) == 1


@pytest.mark.parametrize("case_id, policy", [
    ("a-1", "star-2015.pdf"), ("b-2", "Unknown / auto-detect"), ("c-3", "Unknown / auto-detect")])
def test_example_fills_in_the_letter_and_policy(app, case_id, policy):
    assert app.selectbox("example").options == ["— paste your own —", "a-1", "b-2", "c-3"]
    app.selectbox("policy").set_value("star-2015.pdf")
    app.selectbox("example").set_value(case_id).run()
    assert not app.exception
    assert (app.text_area("letter").value, app.selectbox("policy").value) == (f"Letter {case_id}", policy)


def test_example_can_be_edited_and_cleared(app):
    app.selectbox("example").set_value("a-1").run()
    click(app, letter="Letter a-1, edited")
    assert app.calls[0][0] == "Letter a-1, edited" and len(app.calls[0][1]) == 1
    app.selectbox("example").set_value("— paste your own —").run()
    assert (app.text_area("letter").value, app.selectbox("policy").value) == ("", "Unknown / auto-detect")


def test_app_works_without_example_files(app, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DEV_CASES", tmp_path / "missing.jsonl")
    monkeypatch.setattr(config, "GOLD_CLAUSES", tmp_path / "missing.csv")
    app.run()
    assert not app.exception and app.selectbox("example").options == ["— paste your own —"]
