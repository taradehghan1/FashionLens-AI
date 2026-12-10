"""
report_generator.py
-------------------
Generates the structured fashion market analysis report (Feature 6) and
prepares it for download as Markdown or plain text.
"""

from __future__ import annotations

import re
from datetime import date

from ai_analyst import LLMClient, LLMResult
from prompts import market_report_prompt


def generate_market_report(client: LLMClient, data_context: str, report_text: str = "",
                           sentiment_context: str = "") -> LLMResult:
    """Ask the LLM to write the 9-section market report from verified data."""
    prompt = market_report_prompt(data_context, report_text, sentiment_context)
    return client.generate(prompt)


def wrap_report(body: str, model: str, is_live: bool, synthetic: bool) -> str:
    """Add a header that records how and when the report was produced."""
    status = "Live AI output" if is_live else "DEMO MODE - not an AI response"
    data_note = "SYNTHETIC demonstration data" if synthetic else "User-provided data"
    header = (
        f"# FashionLens AI - Fashion Market Analysis Report\n\n"
        f"*Generated: {date.today():%d %B %Y} | Model: {model} | Status: {status} | Data: {data_note}*\n\n"
        "> All statistics were calculated with Python. Text labelled [Interpretation] is AI-generated "
        "and must be reviewed before business use.\n\n---\n\n"
    )
    return header + body


def markdown_to_text(md: str) -> str:
    """Very small Markdown -> plain text conversion for the .txt download."""
    text = re.sub(r"^#{1,6}\s*", "", md, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"^>\s?", "", text, flags=re.MULTILINE)
    return text
