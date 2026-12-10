"""Tests for prompt construction, evaluation helpers and the offline parts of the AI layer."""
import pytest

import document_processor as dp
import evaluation as ev
import sentiment_analysis as sa
from ai_analyst import LLMClient
from prompts import TECHNIQUES, build_prompt


@pytest.mark.parametrize("technique", list(TECHNIQUES))
def test_every_prompt_contains_data_question_and_document(technique):
    p = build_prompt(technique, "DATA_MARKER 123", "DOC_MARKER", "Which colour sells best?")
    assert "DATA_MARKER 123" in p
    assert "Which colour sells best?" in p
    assert "<document>\nDOC_MARKER\n</document>" in p


def test_prompts_differ_between_techniques():
    prompts = {build_prompt(t, "d", "r", "q") for t in TECHNIQUES}
    assert len(prompts) == len(TECHNIQUES)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        build_prompt("magic", "d", "r", "q")
    with pytest.raises(ValueError):
        build_prompt("zero_shot", "d", "r", "  ")


def test_grounded_prompt_has_hallucination_rules():
    p = build_prompt("context_grounded", "d", "", "q")
    assert "insufficient" in p.lower() and "No industry document" in p


def test_numeric_support():
    verified = [227504.49, 19.5, 37.4]
    res = ev.numeric_support("Jeans earned 227,504.49 (19.5%). Burgundy grew 37.4% and 99.9%.", verified)
    assert res["numbers_mentioned"] == 4 and res["numbers_matched"] == 3
    assert "99.9" in res["unmatched_numbers"]


def test_list_markers_are_not_counted():
    assert ev.extract_numbers("1. Executive summary\n2. Trends\nTop 5 items") == []


def test_insufficient_data_detection():
    assert ev.acknowledges_insufficient_data("The available data is insufficient to answer this.")
    assert not ev.acknowledges_insufficient_data("Zara had a 12% market share.")
    out = ev.auto_evaluate("Market share was 23.4%.", [], answerable=False)
    assert out["hallucination_flag"] is True


def test_rubric_total_max_35():
    import pandas as pd

    row = pd.Series({c: 5 for c in ev.CRITERIA})
    assert ev.total_score(row) == 35


def test_demo_mode_never_pretends_to_be_ai():
    client = LLMClient(api_key="")
    res = client.generate("hello")
    assert client.demo_mode and not res.is_live and "DEMO MODE" in res.text


def test_json_parsing_tolerates_code_fences():
    txt = '```json\n[{"id": 1, "sentiment": "Positive", "themes": ["Comfort"]}]\n```'
    assert sa.parse_json_array(txt)[0]["sentiment"] == "Positive"
    assert sa.parse_json_array("not json") == []


def test_retrieval_finds_relevant_chunk():
    text = ("Sustainability " * 400) + " Resale and secondhand fashion is growing fast among Gen Z shoppers. " \
           + ("Logistics " * 400)
    out = dp.retrieve_relevant_chunks(text, "Is resale growing among Gen Z?", top_k=1)
    assert "Resale" in out
