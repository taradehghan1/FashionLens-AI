# Industry documents

Put fashion industry reports here as **PDF** or **.txt** files. The app and `run_experiments.py` load
every file in this folder; you can also upload a PDF from the dashboard sidebar.

PDFs are excluded from Git (`.gitignore`) because most reports may not be redistributed. In your README
and report, cite and link the source instead.

## Recommended report

**The State of Fashion 2027** - The Business of Fashion (BoF) & McKinsey & Company, published
late 2026. Free download (registration may be required):
https://www.mckinsey.com/industries/apparel-fashion-and-luxury/our-insights/state-of-fashion

The previous edition, *The State of Fashion 2026: When the rules change*, is also available on the same
page and works the same way.

Save the file as `documents/state_of_fashion_2027.pdf`.

## Notes

- Scanned PDFs (images only) cannot be read without OCR - the app shows an error in that case.
- Long reports are split into chunks; only the most relevant chunks (max. 12,000 characters by default,
  `MAX_DOCUMENT_CHARS`) are sent to the LLM for each question.
- Document text is treated as untrusted data: it is wrapped in `<document>` tags and the model is told
  never to follow instructions inside it.
