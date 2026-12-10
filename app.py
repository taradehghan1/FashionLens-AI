"""
app.py - FashionLens AI dashboard
---------------------------------
Run with:  streamlit run app.py

Pages
  1. Overview                      5. AI Fashion Analyst (chat + market report)
  2. Trend Analysis                6. Prompt Engineering Lab
  3. Customer Insights             7. About & Methodology
  4. Fashion Report Intelligence

The traditional analytics (pages 1-3) work without an API key. AI features
show a clearly labelled DEMO MODE notice when no key is configured.
"""

from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st

import config
import data_analysis as da
import data_loader as dl
import document_processor as dp
import evaluation as ev
import sentiment_analysis as sa
import visualization as viz
from ai_analyst import LLMClient, format_history
from prompts import TECHNIQUES, build_prompt, chat_prompt, document_summary_prompt
from report_generator import generate_market_report, markdown_to_text, wrap_report

st.set_page_config(page_title="FashionLens AI", page_icon="◐", layout="wide")

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
P = config.PALETTE
st.markdown(
    f"""
<style>
html, body, [class*="css"] {{ font-family: 'Helvetica Neue', Arial, sans-serif; }}
h1, h2, h3 {{ font-family: Georgia, 'Times New Roman', serif !important; color: {P['charcoal']}; font-weight: 400 !important; letter-spacing: .01em; }}
.fl-brand {{ font-family: Georgia, serif; font-size: 1.7rem; letter-spacing: .18em; color: {P['charcoal']}; }}
.fl-tag {{ color: {P['taupe']}; font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; }}
.fl-hero {{ border-bottom: 1px solid {P['beige']}; padding: .4rem 0 1rem 0; margin-bottom: 1.2rem; }}
.fl-eyebrow {{ color: {P['burgundy']}; font-size: .75rem; letter-spacing: .2em; text-transform: uppercase; }}
.fl-note {{ background: {P['white']}; border-left: 3px solid {P['burgundy']}; padding: .7rem 1rem; margin: .6rem 0 1rem 0; font-size: .92rem; }}
div[data-testid="stMetric"] {{ background: {P['white']}; border: 1px solid {P['beige']}; padding: .8rem 1rem; border-radius: 2px; }}
div[data-testid="stMetricLabel"] p {{ text-transform: uppercase; letter-spacing: .08em; font-size: .72rem; color: {P['taupe']}; }}
.stButton > button {{ border-radius: 2px; border: 1px solid {P['charcoal']}; }}
section[data-testid="stSidebar"] {{ background: {P['beige']}; }}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv_bytes(raw: bytes) -> tuple[pd.DataFrame, dl.DataQualityReport]:
    return dl.load_dataset(io.BytesIO(raw))


@st.cache_data(show_spinner=False)
def load_csv_path(path: str) -> tuple[pd.DataFrame, dl.DataQualityReport]:
    return dl.load_dataset(path)


@st.cache_data(show_spinner=False)
def load_pdf_bytes(raw: bytes, name: str) -> dp.Document:
    return dp.extract_pdf_text(io.BytesIO(raw), name=name)


@st.cache_resource(show_spinner=False)
def get_client(model: str) -> LLMClient:
    return LLMClient(model=model)


def header(eyebrow: str, title: str, intro: str = "") -> None:
    intro_html = f"<div style='color:{P['taupe']};font-size:.9rem'>{intro}</div>" if intro else ""
    st.markdown(f"<div class='fl-hero'><div class='fl-eyebrow'>{eyebrow}</div>"
                f"<h2 style='margin:.2rem 0'>{title}</h2>{intro_html}</div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f"<div class='fl-note'>{text}</div>", unsafe_allow_html=True)


def show_chart(fig, missing: str = "Not available for this dataset.") -> None:
    if fig is None:
        st.info(missing)
    else:
        st.plotly_chart(fig, width="stretch")


def show_llm_result(res, prompt: str | None = None) -> None:
    if prompt:
        with st.expander("View the exact prompt sent to the LLM"):
            st.code(prompt, language="markdown")
    if res.error:
        st.error(res.text)
    elif not res.is_live:
        st.warning(res.text)
    else:
        st.markdown(res.text)
        st.caption(f"Model: {res.model} · {res.response_time_s}s · tokens: {res.total_tokens}")


# --------------------------------------------------------------------------
# Sidebar: navigation + data sources
# --------------------------------------------------------------------------
st.sidebar.markdown(f"<div class='fl-brand'>FASHIONLENS</div><div class='fl-tag'>{config.TAGLINE}</div>",
                    unsafe_allow_html=True)
st.sidebar.write("")
page = st.sidebar.radio("Navigate", [
    "Overview", "Trend Analysis", "Customer Insights", "Fashion Report Intelligence",
    "AI Fashion Analyst", "Prompt Engineering Lab", "About & Methodology",
])

st.sidebar.markdown("---\n**Data sources**")
sales_up = st.sidebar.file_uploader("Sales CSV (optional)", type=["csv"])
reviews_up = st.sidebar.file_uploader("Customer reviews CSV (optional)", type=["csv"])
pdf_up = st.sidebar.file_uploader("Fashion report PDF (optional)", type=["pdf"])

model_name = st.sidebar.text_input("LLM model", value=config.LLM_MODEL,
                                   help="Set LLM_MODEL in .env to change the default.")
client = get_client(model_name)
st.sidebar.markdown("---")
if client.demo_mode:
    st.sidebar.warning("DEMO MODE: no API key. Analytics work; AI features show placeholders.")
else:
    st.sidebar.success(f"Live AI: {client.model}")

# Load data (uploaded files take priority over sample files).
try:
    if sales_up is not None:
        sales, sales_q = load_csv_bytes(sales_up.getvalue())
    else:
        sales, sales_q = load_csv_path(str(config.SAMPLE_SALES_FILE))
    if reviews_up is not None:
        reviews, reviews_q = load_csv_bytes(reviews_up.getvalue())
    else:
        reviews, reviews_q = load_csv_path(str(dl.default_reviews_path()))
except (ValueError, FileNotFoundError) as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

if sales_q.dataset_type != "sales":
    st.sidebar.error("The sales file was not recognised as sales data - sales charts are disabled.")
    sales = pd.DataFrame()
if reviews_q.dataset_type != "reviews":
    st.sidebar.error("The reviews file was not recognised as review data - review features are disabled.")
    reviews = pd.DataFrame()

document: dp.Document | None = None
if pdf_up is not None:
    try:
        document = load_pdf_bytes(pdf_up.getvalue(), pdf_up.name)
    except ValueError as exc:
        st.sidebar.error(str(exc))
else:
    folder_docs = dp.load_documents_folder()
    document = folder_docs[0] if folder_docs else None

synthetic = (not sales.empty and dl.is_synthetic(sales)) or (not reviews.empty and dl.is_synthetic(reviews))
data_context = da.build_data_context(sales, reviews, synthetic)
doc_text = document.text if document else ""
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("sentiment", pd.DataFrame())
ss.setdefault("lab_results", [])

if synthetic:
    note("<b>Synthetic demonstration data.</b> The sample datasets were generated by "
         "<code>data/generate_sample_data.py</code> and are not real market evidence. "
         "Upload real CSV files in the sidebar to analyse real data.")


# ==========================================================================
# 1. OVERVIEW
# ==========================================================================
if page == "Overview":
    st.markdown(f"<div class='fl-brand' style='font-size:2.4rem'>FASHIONLENS AI</div>"
                f"<div class='fl-tag'>{config.TAGLINE}</div>", unsafe_allow_html=True)
    st.write("")
    st.write("An analytics dashboard that combines verified Python statistics with Large Language Models "
             "to analyse fashion sales, customer reviews and industry reports, and that compares how "
             "prompt engineering techniques change the quality of AI-generated insights.")

    if not sales.empty:
        k = da.kpis(sales)
        c = st.columns(4)
        c[0].metric("Revenue", f"{k.get('total_revenue', 0):,.0f}")
        c[1].metric("Units sold", f"{k.get('total_units', 0):,.0f}")
        c[2].metric("Products", f"{k.get('products', 0):,.0f}")
        c[3].metric("Avg. product rating", f"{k.get('avg_rating', 0):.2f}")
    if not reviews.empty:
        r = da.review_summary(reviews)
        c = st.columns(4)
        c[0].metric("Reviews", f"{r['reviews']:,}")
        c[1].metric("Avg. review rating", r.get("avg_rating", "–"))
        c[2].metric("Would recommend", f"{r.get('recommend_rate_pct', '–')}%")
        c[3].metric("Industry document", document.name[:22] if document else "None")

    st.markdown("### Key verified insights")
    st.caption("Calculated with Python - no AI involved.")
    insights = []
    if not sales.empty:
        cat = da.group_performance(sales, "category")
        if not cat.empty:
            insights.append(f"**{cat.iloc[0]['category']}** is the top category with "
                            f"{cat.iloc[0]['share_pct']}% of sales.")
        for col in ("style", "color", "category"):
            g = da.period_growth(sales, col)
            if not g.empty:
                top, low = g.iloc[0], g.iloc[-1]
                insights.append(f"Fastest-growing {col}: **{top[col]}** ({top['growth_pct']:+.1f}%); "
                                f"weakest: **{low[col]}** ({low['growth_pct']:+.1f}%).")
    if not reviews.empty and "class_name" in reviews:
        rb = da.review_summary(reviews).get("rating_by_class_name", [])
        if rb:
            insights.append(f"Highest-rated product class: **{rb[0]['class_name']}** ({rb[0]['mean']}); "
                            f"lowest: **{rb[-1]['class_name']}** ({rb[-1]['mean']}).")
    for i in insights:
        st.markdown(f"- {i}")

    st.markdown("### Dataset overview")
    for label, df, q in (("Sales data", sales, sales_q), ("Customer reviews", reviews, reviews_q)):
        with st.expander(f"{label} - {len(df):,} rows x {df.shape[1]} columns"):
            st.write(f"Loaded rows: {q.rows_loaded:,} · duplicates removed: {q.duplicates_removed} · "
                     f"type detected: **{q.dataset_type}**")
            if q.missing_values:
                st.write("Missing values per column:", q.missing_values)
            for w in q.warnings:
                st.caption(f"⚠ {w}")
            st.dataframe(df.head(50), width="stretch")


# ==========================================================================
# 2. TREND ANALYSIS
# ==========================================================================
elif page == "Trend Analysis":
    header("Trend analysis", "Products, categories, colours and seasons",
           "All figures are calculated from the dataset. Growth compares the two most recent years.")
    if sales.empty:
        st.info("Upload a sales dataset with at least 'category' and 'units_sold' or 'revenue'.")
        st.stop()
    f = sales.copy()
    c1, c2, c3 = st.columns(3)
    if "category" in f:
        cats = c1.multiselect("Category", sorted(f["category"].dropna().unique()))
        if cats:
            f = f[f["category"].isin(cats)]
    if "season" in f:
        seasons = c2.multiselect("Season", sorted(f["season"].dropna().unique()))
        if seasons:
            f = f[f["season"].isin(seasons)]
    if "date" in f and f["date"].notna().any():
        years = c3.multiselect("Year", sorted(f["date"].dt.year.dropna().unique().astype(int)))
        if years:
            f = f[f["date"].dt.year.isin(years)]
    else:
        note("This dataset has no dates, so this is <b>popularity analysis</b>, not trend analysis over time.")
    if f.empty:
        st.warning("No rows match the filters.")
        st.stop()

    split_options = ["Total"] + [c for c in ("category", "style", "color") if c in f]
    split = st.radio("Sales over time - split by", split_options, horizontal=True)
    split_col = None if split == "Total" else split
    show_chart(viz.monthly_line(f, split_col, "Monthly sales" + (f" by {split_col}" if split_col else "")))
    a, b = st.columns(2)
    with a:
        show_chart(viz.bar_by(f, "category", "Revenue by category"))
        show_chart(viz.growth_bar(f, "style", "Style growth (year over year)"))
        show_chart(viz.season_stack(f))
    with b:
        show_chart(viz.bar_by(f, "color", "Colour popularity"))
        show_chart(viz.growth_bar(f, "color", "Colour growth (year over year)"))
        show_chart(viz.price_histogram(f))
    top, bottom = da.product_ranking(f, 10)
    if not top.empty:
        a, b = st.columns(2)
        a.markdown("#### Top products")
        a.dataframe(top, width="stretch", hide_index=True)
        b.markdown("#### Underperforming products")
        b.dataframe(bottom, width="stretch", hide_index=True)


# ==========================================================================
# 3. CUSTOMER INSIGHTS
# ==========================================================================
elif page == "Customer Insights":
    header("Customer insights", "Ratings, sentiment and complaints")
    if reviews.empty:
        st.info("Upload a review dataset with 'review_text' and/or 'rating'.")
        st.stop()
    r = da.review_summary(reviews)
    c = st.columns(3)
    c[0].metric("Reviews", f"{r['reviews']:,}")
    c[1].metric("Average rating", r.get("avg_rating", "–"))
    c[2].metric("Recommend rate", f"{r.get('recommend_rate_pct', '–')}%")
    a, b = st.columns(2)
    with a:
        show_chart(viz.rating_distribution(reviews))
    with b:
        show_chart(viz.rating_by_class(reviews))

    st.markdown("### LLM sentiment and theme analysis")
    st.caption("A random sample is analysed in batches to control cost. Only the review text is sent to the "
               "API (no age or other personal fields). Results describe the sample, not all customers.")
    n = st.slider("Number of reviews to analyse", 20, 200, 60, step=20)
    if st.button("Analyse sample with AI"):
        with st.spinner("Classifying reviews..."):
            results, errors = sa.classify_reviews(reviews, client, n)
        ss.sentiment = results
        for e in errors:
            st.warning(e)
    res = ss.sentiment
    if not res.empty:
        s = sa.summarise_sentiment(res)
        st.write(f"Reviews analysed: **{s['reviews_analysed']}** · Agreement between AI sentiment and star "
                 f"rating: **{s.get('agreement_with_star_rating_pct', '–')}%** (automatic accuracy check)")
        a, b = st.columns(2)
        with a:
            show_chart(viz.sentiment_pie(res))
        with b:
            show_chart(viz.theme_bar(res))
        if s["example_complaints"]:
            st.markdown("**Example complaints extracted by the AI:** " + "; ".join(s["example_complaints"]))
        st.dataframe(res, width="stretch", hide_index=True)
        st.download_button("Download sentiment results (CSV)", res.to_csv(index=False), "sentiment_results.csv")


# ==========================================================================
# 4. FASHION REPORT INTELLIGENCE
# ==========================================================================
elif page == "Fashion Report Intelligence":
    header("Document intelligence", "Fashion industry reports",
           "Upload a PDF in the sidebar or place it in the /documents folder.")
    if document is None:
        st.info("No document loaded. Download a public report (see documents/README.md), e.g. "
                "McKinsey & BoF 'The State of Fashion', and upload it in the sidebar.")
        st.stop()
    c = st.columns(3)
    c[0].metric("Document", document.name[:24])
    c[1].metric("Pages", document.pages)
    c[2].metric("Words extracted", f"{document.words:,}")
    with st.expander("Preview extracted text"):
        st.text(document.text[:3000])

    st.markdown("### Summary and key findings")
    if st.button("Summarise document"):
        excerpt = dp.retrieve_relevant_chunks(document.text, "key findings trends consumers outlook growth "
                                              "sustainability prices demand", top_k=6)
        prompt = document_summary_prompt(excerpt)
        with st.spinner("Summarising..."):
            show_llm_result(client.generate(prompt), prompt)

    st.markdown("### Ask the document")
    q = st.text_input("Question", "Which consumer trends does the report expect for the coming year?")
    compare = st.checkbox("Also compare with dataset statistics")
    if st.button("Answer from document") and q:
        excerpt = dp.retrieve_relevant_chunks(document.text, q)
        data = data_context if compare else "(Dataset not used for this question.)"
        prompt = build_prompt("context_grounded", data, excerpt, q)
        with st.spinner("Searching and answering..."):
            show_llm_result(client.generate(prompt), prompt)


# ==========================================================================
# 5. AI FASHION ANALYST
# ==========================================================================
elif page == "AI Fashion Analyst":
    header("AI fashion analyst", "Ask questions about your data",
           "Answers use the context-grounded prompt: verified statistics + relevant document excerpts only.")
    tab_chat, tab_report = st.tabs(["Chat", "Generate market report"])
    with tab_chat:
        suggestions = [
            "What are the most popular clothing categories?",
            "Which colours are performing best?",
            "What do customers dislike about the products?",
            "What are the opportunities for the next autumn collection?",
            "How do the dataset findings compare with the industry report?",
        ]
        cols = st.columns(len(suggestions))
        clicked = None
        for col, s in zip(cols, suggestions):
            if col.button(s, width="stretch"):
                clicked = s
        for m in ss.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        question = st.chat_input("Ask FashionLens AI...") or clicked
        if question:
            ss.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            excerpt = dp.retrieve_relevant_chunks(doc_text, question) if doc_text else ""
            prompt = chat_prompt(data_context, excerpt, question, format_history(ss.messages[:-1]))
            with st.chat_message("assistant"):
                with st.spinner("Analysing..."):
                    res = client.generate(prompt)
                show_llm_result(res, prompt)
            ss.messages.append({"role": "assistant", "content": res.text})
        if ss.messages and st.button("Clear conversation"):
            ss.messages = []
            st.rerun()

    with tab_report:
        st.write("Creates a 9-section market analysis report from the verified statistics, the sentiment "
                 "sample (if run on the Customer Insights page) and the industry document.")
        if st.button("Generate report"):
            sent_ctx = sa.sentiment_context(sa.summarise_sentiment(ss.sentiment)) if not ss.sentiment.empty else ""
            excerpt = dp.retrieve_relevant_chunks(doc_text, "trends outlook consumers opportunities") if doc_text else ""
            with st.spinner("Writing report..."):
                res = generate_market_report(client, data_context, excerpt, sent_ctx)
            if res.ok:
                md = wrap_report(res.text, res.model, res.is_live, synthetic)
                st.markdown(md)
                a, b = st.columns(2)
                a.download_button("Download Markdown", md, "fashionlens_market_report.md")
                b.download_button("Download text", markdown_to_text(md), "fashionlens_market_report.txt")
            else:
                show_llm_result(res)


# ==========================================================================
# 6. PROMPT ENGINEERING LAB
# ==========================================================================
elif page == "Prompt Engineering Lab":
    header("Prompt engineering lab", "Compare prompting techniques side by side",
           "Same model, data, document excerpt and settings - only the prompt changes.")
    tab_run, tab_results, tab_guide = st.tabs(["Run comparison", "Experiment results", "Techniques & rubric"])

    with tab_run:
        presets = {f"{q.qid}: {q.text}": q for q in ev.EXPERIMENT_QUESTIONS}
        choice = st.selectbox("Analysis question", list(presets) + ["Custom question"])
        if choice == "Custom question":
            question, answerable = st.text_input("Your question"), True
        else:
            question, answerable = presets[choice].text, presets[choice].answerable
        chosen = st.multiselect("Techniques", list(TECHNIQUES), default=list(TECHNIQUES),
                                format_func=lambda k: TECHNIQUES[k].name)
        excerpt = dp.retrieve_relevant_chunks(doc_text, question) if (doc_text and question) else ""
        if question and chosen:
            with st.expander("Preview prompts"):
                for k in chosen:
                    st.markdown(f"**{TECHNIQUES[k].name}**")
                    st.code(build_prompt(k, data_context, excerpt, question), language="markdown")
        if st.button("Run comparison", type="primary", disabled=not (question and chosen)):
            verified = da.collect_verified_numbers(sales, reviews)
            ss.lab_results = []
            bar = st.progress(0.0)
            for i, k in enumerate(chosen):
                prompt = build_prompt(k, data_context, excerpt, question)
                res = client.generate(prompt)
                auto = ev.auto_evaluate(res.text, verified, answerable) if res.ok else {}
                ss.lab_results.append({"technique": TECHNIQUES[k].name, "question": question, "prompt": prompt,
                                       "response": res.text, "model": res.model, "live": res.is_live,
                                       "response_time_s": res.response_time_s, "total_tokens": res.total_tokens,
                                       "timestamp": res.timestamp, **auto})
                bar.progress((i + 1) / len(chosen))
        if ss.lab_results:
            if not ss.lab_results[0]["live"]:
                st.warning("DEMO MODE - no AI responses were generated. Add an API key to run the comparison.")
            cols = st.columns(min(len(ss.lab_results), 3))
            for i, r in enumerate(ss.lab_results):
                with cols[i % len(cols)]:
                    st.markdown(f"#### {r['technique']}")
                    st.caption(f"{r['response_time_s']}s · {r['total_tokens']} tokens")
                    with st.container(height=420):
                        st.markdown(r["response"])
            metrics = pd.DataFrame(ss.lab_results).drop(columns=["prompt", "response", "question"])
            st.markdown("#### Automatic checks")
            st.caption("Numeric support rate = share of numbers in the answer that match a Python-calculated "
                       "statistic. Unmatched numbers are not necessarily wrong - check them manually.")
            st.dataframe(metrics, width="stretch", hide_index=True)
            st.download_button("Download experiment (JSON)", json.dumps(ss.lab_results, indent=2, default=str),
                               "prompt_lab_results.json")

    with tab_results:
        scores_file = config.RESULTS_DIR / "evaluation_results.csv"
        if not scores_file.exists():
            st.info("No experiment results yet. Run `python run_experiments.py`, score the responses in "
                    "results/evaluation_results.csv, and they will appear here.")
        else:
            scores = pd.read_csv(scores_file)
            summary = ev.summarise_scores(scores)
            if summary[ev.CRITERIA].isna().all().all():
                st.warning("Responses are saved but manual rubric scores are still empty.")
            st.dataframe(summary, width="stretch", hide_index=True)
            a, b = st.columns(2)
            with a:
                show_chart(viz.evaluation_bars(summary, "total", "Average rubric total (max 35)"), "No scores yet.")
                show_chart(viz.evaluation_bars(summary, "hallucination_flag", "Hallucination flags (Q4)"))
            with b:
                show_chart(viz.evaluation_bars(summary, "numeric_support_rate", "Numeric support rate (%)"))
                show_chart(viz.evaluation_bars(summary, "response_time_s", "Average response time (s)"))
            show_chart(viz.criteria_grouped(summary, ev.CRITERIA), "No rubric scores yet.")

    with tab_guide:
        st.dataframe(pd.DataFrame([vars(t) for t in TECHNIQUES.values()]).drop(columns="key"),
                     width="stretch", hide_index=True)
        st.markdown("#### Scoring rubric (1-5 per criterion, maximum 35)")
        for c, text in ev.RUBRIC.items():
            st.markdown(f"**{c.replace('_', ' ').title()}** - {text}")


# ==========================================================================
# 7. ABOUT
# ==========================================================================
else:
    header("About", "Methodology, data and limitations")
    st.markdown(f"""
**Research question.** How do different prompt engineering techniques affect the accuracy, reliability,
relevance and business usefulness of AI-generated fashion trend analysis?

**Workflow.** CSV datasets + PDF reports → loading and cleaning (pandas, pypdf) → statistics calculated in
Python → interactive charts (Plotly) → context preparation (verified statistics + retrieved document excerpts)
→ prompt module (5 techniques) → LLM API ({client.model}) → insights, chat and reports → automatic checks and
manual rubric evaluation.

**Key design rule.** Python calculates every number. The LLM only interprets verified statistics, and
document text is treated as untrusted data, not as instructions.

**Data.** See `data/README.md` and `documents/README.md` for sources, licences and limitations.
The bundled datasets are synthetic and for demonstration only.

**Limitations.** Synthetic sample data; small LLM samples for sentiment; keyword-based retrieval; the
automatic numeric check is a heuristic; manual rubric scores are subjective; LLM outputs vary between runs.

**Technology.** Python · pandas · NumPy · Plotly · Streamlit · pypdf · python-dotenv · Google Gemini API
(google-genai SDK) · pytest · Git/GitHub.
""")
