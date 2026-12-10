"""
run_experiments.py
------------------
The prompt engineering experiment (research question of the project).

5 techniques x 4 questions (x N repeats) are sent to the SAME model with the
SAME settings, data context and document excerpt. Only the prompt changes.

Usage
-----
    python run_experiments.py --dry-run          # only save the prompts (no API key needed)
    python run_experiments.py                    # run everything once
    python run_experiments.py --repeats 3        # repeat to test consistency
    python run_experiments.py --summarise        # after manual scoring: build summary + charts

Outputs (folder results/)
-------------------------
    experiment_runs.csv        one row per call: prompt, response, timing, tokens, automatic checks
    evaluation_results.csv     scoring sheet: fill in the 7 rubric columns (1-5) by hand
    <technique>_output.txt     readable responses per technique
    prompts/                   the exact prompts (dry run)
    evaluation_summary.csv + charts/*.png   created by --summarise
"""

from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

import config
import data_analysis as da
import data_loader as dl
import document_processor as dp
import evaluation as ev
from ai_analyst import LLMClient
from prompts import TECHNIQUES, build_prompt

RUNS_FILE = config.RESULTS_DIR / "experiment_runs.csv"
SCORES_FILE = config.RESULTS_DIR / "evaluation_results.csv"


def prepare_context() -> tuple[str, str, list[float], bool]:
    """Load data + documents once, so every technique gets identical input."""
    sales, _ = dl.load_dataset(config.SAMPLE_SALES_FILE)
    reviews, _ = dl.load_dataset(dl.default_reviews_path())
    synthetic = dl.is_synthetic(sales) or dl.is_synthetic(reviews)
    data_context = da.build_data_context(sales, reviews, synthetic)
    verified = da.collect_verified_numbers(sales, reviews)
    docs = dp.load_documents_folder()
    full_text = "\n\n".join(d.text for d in docs)
    if docs:
        print(f"Documents: {', '.join(d.name for d in docs)} ({sum(d.words for d in docs):,} words)")
    else:
        print("No documents in /documents - prompts will say that no document was provided.")
    return data_context, full_text, verified, synthetic


def run(dry_run: bool, repeats: int, delay: float) -> None:
    config.RESULTS_DIR.mkdir(exist_ok=True)
    data_context, doc_text, verified, synthetic = prepare_context()
    client = LLMClient()
    if not dry_run and client.demo_mode:
        sys.exit("No LLM_API_KEY found in .env - run with --dry-run or add your key (see README).")

    rows = []
    prompt_dir = config.RESULTS_DIR / "prompts"
    prompt_dir.mkdir(exist_ok=True)
    for q in ev.EXPERIMENT_QUESTIONS:
        # Same retrieved document excerpt for every technique of this question.
        excerpt = dp.retrieve_relevant_chunks(doc_text, q.text) if doc_text else ""
        for key, tech in TECHNIQUES.items():
            prompt = build_prompt(key, data_context, excerpt, q.text)
            if dry_run:
                (prompt_dir / f"{q.qid}_{key}.txt").write_text(prompt, encoding="utf-8")
                continue
            for rep in range(1, repeats + 1):
                print(f"{q.qid} | {tech.name:<16} | run {rep} ...", end=" ", flush=True)
                res = client.generate(prompt, use_cache=False)
                print("ok" if res.ok else f"FAILED ({res.error})")
                auto = ev.auto_evaluate(res.text, verified, q.answerable) if res.ok else {}
                rows.append({
                    "run_id": f"{q.qid}-{key}-{rep}", "question_id": q.qid, "question": q.text,
                    "answerable": q.answerable, "technique": tech.name, "repeat": rep,
                    "model": res.model, "temperature": client.temperature,
                    "max_output_tokens": client.max_output_tokens, "timestamp": res.timestamp,
                    "response_time_s": res.response_time_s, "prompt_tokens": res.prompt_tokens,
                    "output_tokens": res.output_tokens, "total_tokens": res.total_tokens,
                    "synthetic_data": synthetic, "error": res.error, "prompt": prompt, "response": res.text,
                    **auto,
                })
                time.sleep(delay)  # stay under free-tier rate limits

    if dry_run:
        print(f"Dry run: saved {len(list(prompt_dir.glob('*.txt')))} prompts to {prompt_dir}")
        return

    runs = pd.DataFrame(rows)
    runs.to_csv(RUNS_FILE, index=False)
    # Scoring sheet: automatic metrics + empty manual rubric columns.
    sheet = runs[["run_id", "question_id", "technique", "repeat", "numeric_support_rate",
                  "hallucination_flag", "acknowledges_insufficient_data", "source_labels",
                  "word_count", "response_time_s", "total_tokens"]].copy()
    for c in ev.CRITERIA:
        sheet[c] = ""
    sheet["notes"] = ""
    sheet.to_csv(SCORES_FILE, index=False)
    for tech in TECHNIQUES.values():
        sub = runs[runs["technique"] == tech.name]
        lines = [f"# {tech.name} - model {client.model}\n"]
        for r in sub.itertuples():
            lines.append(f"\n## {r.question_id} (run {r.repeat}) - {r.question}\n\n{r.response}\n")
        (config.RESULTS_DIR / f"{tech.key}_output.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved {len(runs)} runs to {RUNS_FILE}\nNow score each response in {SCORES_FILE} "
          f"(1-5 per criterion, rubric in evaluation.py), then run: python run_experiments.py --summarise")


def summarise() -> None:
    """Average the manual scores and draw static charts for the report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not SCORES_FILE.exists():
        sys.exit("No evaluation_results.csv yet - run the experiment first.")
    scores = pd.read_csv(SCORES_FILE)
    summary = ev.summarise_scores(scores)
    summary.to_csv(config.RESULTS_DIR / "evaluation_summary.csv", index=False)
    print(summary.to_string(index=False))

    chart_dir = config.RESULTS_DIR / "charts"
    chart_dir.mkdir(exist_ok=True)
    for metric, title in [("total", "Average rubric total (max 35)"),
                          ("numeric_support_rate", "Numeric support rate (%)"),
                          ("hallucination_flag", "Hallucination flags (Q4)"),
                          ("response_time_s", "Average response time (s)")]:
        if metric not in summary or summary[metric].isna().all():
            continue
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        ax.bar(summary["technique"], summary[metric], color=config.PALETTE["burgundy"])
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
        for i, v in enumerate(summary[metric]):
            if pd.notna(v):
                ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(chart_dir / f"{metric}.png", dpi=200)
        plt.close(fig)
    print(f"Charts saved to {chart_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FashionLens AI prompt engineering experiment")
    parser.add_argument("--dry-run", action="store_true", help="only build and save prompts")
    parser.add_argument("--repeats", type=int, default=1, help="repetitions per prompt (consistency test)")
    parser.add_argument("--delay", type=float, default=4.0, help="seconds between calls (rate limits)")
    parser.add_argument("--summarise", action="store_true", help="summarise manual scores and draw charts")
    args = parser.parse_args()
    if args.summarise:
        summarise()
    else:
        run(args.dry_run, max(1, args.repeats), args.delay)
