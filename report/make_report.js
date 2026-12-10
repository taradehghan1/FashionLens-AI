// Builds report/FashionLens_AI_Project_Report_DRAFT.docx
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, Footer, PageNumber, ImageRun, LevelFormat,
} = require("docx");

const FONT = "Times New Roman";
const BODY = 24; // 12 pt
const LINE = 360; // 1.5 line spacing
const ROOT = require("path").resolve(__dirname, ".."); // run: node report/make_report.js (needs: npm install docx)

const p = (text, opts = {}) => new Paragraph({
  alignment: opts.align || AlignmentType.JUSTIFIED,
  spacing: { line: LINE, after: opts.after ?? 80 },
  children: (Array.isArray(text) ? text : [text]).map(t =>
    typeof t === "string" ? new TextRun({ text: t, font: FONT, size: BODY }) : t),
});
const r = (text, o = {}) => new TextRun({ text, font: FONT, size: o.size || BODY, bold: o.bold, italics: o.italics, color: o.color });
const h1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [r(text, { bold: true })] });
const bullet = (parts) => new Paragraph({
  numbering: { reference: "bullets", level: 0 },
  spacing: { line: LINE, after: 0 },
  alignment: AlignmentType.LEFT,
  children: (Array.isArray(parts) ? parts : [parts]).map(t => typeof t === "string" ? r(t) : t),
});
const pending = (text) => p([r(text, { italics: true, color: "722F37" })]);

const border = { style: BorderStyle.SINGLE, size: 4, color: "A89B8C" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, size = 20) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, head) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: head ? { fill: "E8DED1", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ spacing: { line: 240 }, children: [r(t, { size, bold: head })] })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((t, i) => cell(t, i, true)) }),
      ...rows.map(row => new TableRow({ children: row.map((t, i) => cell(t, i, false)) }))],
  });
}
const caption = (t) => new Paragraph({ spacing: { before: 60, after: 120 }, alignment: AlignmentType.CENTER,
  children: [r(t, { size: 20, italics: true })] });

const refs = [
  "Brooks, N. (2018). Women's e-commerce clothing reviews [Data set]. Kaggle. https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews",
  "Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., Agarwal, S., Herbert-Voss, A., Krueger, G., Henighan, T., Child, R., Ramesh, A., Ziegler, D. M., Wu, J., Winter, C., … Amodei, D. (2020). Language models are few-shot learners. Advances in Neural Information Processing Systems, 33, 1877–1901.",
  "Google. (2026). Gemini API documentation. https://ai.google.dev/gemini-api/docs",
  "Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023). Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection. In Proceedings of the 16th ACM Workshop on Artificial Intelligence and Security (pp. 79–90). https://doi.org/10.1145/3605764.3623985",
  "Ji, Z., Lee, N., Frieske, R., Yu, T., Su, D., Xu, Y., Ishii, E., Bang, Y. J., Madotto, A., & Fung, P. (2023). Survey of hallucination in natural language generation. ACM Computing Surveys, 55(12), Article 248. https://doi.org/10.1145/3571730",
  "Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. Advances in Neural Information Processing Systems, 33, 9459–9474.",
  "Liu, P., Yuan, W., Fu, J., Jiang, Z., Hayashi, H., & Neubig, G. (2023). Pre-train, prompt, and predict: A systematic survey of prompting methods in natural language processing. ACM Computing Surveys, 55(9), Article 195. https://doi.org/10.1145/3560815",
  "McKinney, W. (2010). Data structures for statistical computing in Python. In Proceedings of the 9th Python in Science Conference (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a",
  "Streamlit. (2026). Streamlit documentation. https://docs.streamlit.io",
  "The Business of Fashion & McKinsey & Company. (2026). The state of fashion 2027. https://www.mckinsey.com/industries/apparel-fashion-and-luxury/our-insights/state-of-fashion",
  "White, J., Fu, Q., Hays, S., Sandborn, M., Olea, C., Gilbert, H., Elnashar, A., Spencer-Smith, J., & Schmidt, D. C. (2023). A prompt pattern catalog to enhance prompt engineering with ChatGPT. arXiv. https://arxiv.org/abs/2302.11382",
  "Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. Advances in Neural Information Processing Systems, 36.",
];

const workflow = fs.readFileSync(`${ROOT}/assets/workflow_compact.png`);

const children = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [r("DRAFT – Section 7 is pending until the experiment has been run with a live API key", { size: 18, italics: true, color: "722F37" })] }),
  new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER,
    children: [r("FashionLens AI: AI-Powered Fashion Trend Analysis Using Large Language Models and Prompt Engineering", { size: 30, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { line: 276, after: 0 }, children: [r("[Student Name]  ·  Student ID: [ID]  ·  [University]", { size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { line: 276, after: 0 }, children: [r("Course: [Prompt Engineering & Generative AI]  ·  Instructor: [Instructor Name]  ·  [Submission Date]", { size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { line: 276, after: 200 }, children: [r("GitHub: [https://github.com/<username>/FashionLens-AI]", { size: 22 })] }),

  h1("1. Introduction"),
  p("Fashion retailers make high-risk decisions about assortment, colours and seasonal collections under strong uncertainty. Relevant evidence is spread across structured sales data, thousands of free-text customer reviews and long industry reports, and analysing it manually is slow. Large Language Models (LLMs) can summarise and interpret such material quickly, but they are known to produce fluent yet unsupported statements, commonly called hallucinations (Ji et al., 2023). In a business setting an invented growth rate or trend can lead directly to wrong investment decisions."),
  p("The objective of this project is to build a working application that uses an LLM to retrieve, analyse and generate information from fashion data and documents, and to evaluate its outputs critically. The research question is: How do different prompt engineering techniques affect the accuracy, reliability, relevance and business usefulness of AI-generated fashion trend analysis?"),

  h1("2. Project Description"),
  p("FashionLens AI is an interactive Streamlit dashboard that simulates a data analyst for an international fashion retailer. It has seven pages: Overview (KPIs and data quality), Trend Analysis (category, colour, style, seasonal and year-over-year performance), Customer Insights (rating statistics and LLM sentiment and theme analysis), Fashion Report Intelligence (PDF summarisation and question answering), AI Fashion Analyst (a grounded chatbot and a nine-section market report generator), the Prompt Engineering Lab and About & Methodology. The intended users are merchandisers, buyers and analysts. The central design principle is a division of labour: Python calculates every statistic, and the LLM only interprets the verified numbers. The application therefore separates verified findings, AI interpretations and business recommendations. All analytics work without an API key, and AI features then display a clearly labelled demo-mode notice instead of a fake response."),

  h1("3. Data / Document Description"),
  p("Three types of input are used. (1) A synthetic sales dataset (1,440 rows: 60 products × 24 months, January 2024 to December 2025) with date, product, category, style, colour, season, price, units sold, revenue and average rating. It was generated with a fixed random seed by a script in the repository and contains deliberately built-in patterns. For example, the Minimalist style and the colour Burgundy grow in 2025, and outerwear sells mainly in Autumn/Winter. These patterns act as known ground truth for checking LLM outputs. The data is not real market evidence and is labelled as synthetic throughout the application. (2) Customer reviews in the format of the public Women's E-Commerce Clothing Reviews dataset (Brooks, 2018; 23,486 anonymised reviews, CC0), with review text, rating, recommendation flag and product class. A 400-row synthetic sample with the same columns is bundled, and the real dataset is used automatically once downloaded. It has no dates, so it supports popularity analysis rather than trend analysis. (3) An industry report, The State of Fashion 2027 (The Business of Fashion & McKinsey & Company, 2026), extracted from PDF. [Replace with the datasets and document actually used, and the record counts shown in the app.]"),
  p("Pre-processing standardises column names, trims text, unifies capitalisation, converts types, sets negative or impossible values to missing, parses dates, removes duplicates (one duplicate review was removed from the sample) and reports missing values. PDF text is cleaned and split into 350-word overlapping chunks."),

  h1("4. Methodology"),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 },
    children: [new ImageRun({ type: "png", data: workflow, transformation: { width: 600, height: 100 } })] }),
  caption("Figure 1. FashionLens AI workflow"),
  p("The workflow is shown in Figure 1. After loading and cleaning, pandas calculates the KPIs, group performance, year-over-year growth, seasonal shares, product rankings and review statistics. These are converted into a compact text block of verified statistics. For document questions, the chunks sharing the most keywords with the question are retrieved (a lightweight form of retrieval-augmented generation; Lewis et al., 2020) and limited to 12,000 characters. The prompt module combines the statistics, the excerpt and the question according to the selected technique and sends them to the Gemini API with temperature 0.2 and a fixed output-token limit. Document and review text is wrapped in <document> tags, and the system instruction forbids following instructions inside them, which mitigates indirect prompt injection (Greshake et al., 2023)."),
  p("In the experiment, five techniques answer four questions: category performance (Q1), customer preferences and seasonality (Q2), recommendations for the next Autumn/Winter collection (Q3), and an unanswerable trap question about market share against a named competitor and best-selling colours in 2028 (Q4). The model, settings, data and excerpt are held constant, so only the prompt changes. Evaluation combines automatic checks with a manual rubric. The automatic checks are the numeric support rate (the share of numbers in a response that match a Python-calculated statistic within 1.5% tolerance), a hallucination flag for Q4 answers that do not acknowledge missing data, source-label counts, response time and token usage. The manual rubric scores seven criteria from 1 to 5 each (maximum 35): accuracy, relevance, completeness, clarity, business usefulness, hallucination control and document grounding. Every score level is defined in the code. LLM sentiment labels are additionally compared with star ratings to measure agreement."),

  h1("5. Prompt Engineering"),
  table(["Technique", "Strategy", "Expected trade-off"], [
    ["Zero-shot", "Direct instruction only: \"Analyze the following fashion data and identify the main fashion trends…\"", "Cheap baseline; unpredictable format, no guard against invention"],
    ["Role-based", "Persona: \"Act as a senior fashion retail data analyst working for an international fashion brand.\"", "Professional framing; confidence may exceed accuracy"],
    ["Structured", "Eight mandatory sections plus a request for numerical evidence", "Complete and comparable; may fill sections without data"],
    ["Few-shot", "One worked example: Trend → Evidence → Interpretation → Recommendation → Limitation (Brown et al., 2020)", "Consistent format; risk of copying the example"],
    ["Context-grounded", "Use only supplied data, label sources [Dataset]/[Document], show calculations, state \"The available data is insufficient\" when needed", "Designed for hallucination control; may be over-cautious"],
  ], [1700, 4600, 2726]),
  caption("Table 1. Prompting techniques compared"),
  p("The techniques follow established prompt patterns (Liu et al., 2023; White et al., 2023). They were chosen because each adds one element to the baseline: a persona, an output structure, an example or explicit grounding constraints. This makes it possible to attribute differences in output quality to specific prompt features. Example of the grounding constraint: \"Every number you mention must appear in the data or be a simple calculation from it (show the calculation).\""),

  h1("6. Tools and Models"),
  p("The application is written in Python (tested with 3.13). It uses pandas for data manipulation (McKinney, 2010), NumPy for calculations, Plotly for interactive charts, Streamlit for the web interface (Streamlit, 2026), pypdf for PDF text extraction and python-dotenv for API-key management. The LLM is accessed through the Google Gemini API using the official google-genai Python SDK (Google, 2026). The default model is gemini-3.5-flash-lite, which was a stable, low-cost model in the Gemini documentation in late 2026. The model name is configurable through an environment variable so the project keeps working when models are retired. Gemini was chosen for its official SDK, low cost and token-usage reporting. pytest provides 29 automated tests, including a smoke test of all dashboard pages, and the code is published on GitHub. [State the exact model used in your experiment.]"),

  h1("7. Results and Discussion"),
  pending("[PENDING – to be completed after running `python run_experiments.py` with a live API key and scoring the responses. Do not fill in this section with estimated values.]"),
  table(["Technique", "Acc.", "Rel.", "Comp.", "Clar.", "Bus.", "Hall.", "Grnd.", "Total /35", "Num. support %", "Q4 flag"],
    ["Zero-shot", "Role-based", "Structured", "Few-shot", "Context-grounded"].map(t => [t, "", "", "", "", "", "", "", "", "", ""]),
    [1700, 620, 620, 680, 640, 620, 640, 660, 960, 1220, 1666], 18),
  caption("Table 2. Average evaluation scores per technique (to be filled with real results)"),
  pending("[Insert results/charts/total.png or numeric_support_rate.png here.] Discuss: which technique scored highest overall and why; numeric accuracy and invented figures (quote one short example); which techniques answered the Q4 trap question instead of admitting missing data; whether built-in patterns (Minimalist and Burgundy growth, outerwear seasonality) were reported correctly; business usefulness of recommendations; response time and token cost; consistency across repeats; agreement between LLM sentiment and star ratings. Do not assume that the most advanced prompt performed best – report what was observed."),
  p("Several limitations apply regardless of the outcome. Synthetic data allows controlled checking but provides no market insight. The numeric check is a heuristic that also flags correctly derived numbers, so flagged values must be reviewed manually. Rubric scores come from a single rater and are subjective. LLM judges were not used because of known biases (Zheng et al., 2023). Outputs vary between runs, and only one model was tested."),

  h1("8. Conclusion"),
  p("FashionLens AI demonstrates a complete pipeline in which verified Python analytics and an LLM work together: data cleaning, statistics, interactive visualisation, document retrieval, grounded question answering, sentiment analysis, report generation and a controlled prompt-engineering experiment with automatic and manual evaluation. Its main methodological contribution is that every AI statement can be traced back to, and checked against, calculated evidence. [Add the main experimental finding and whether the objectives were fully achieved.] Future improvements include real dated sales data and Google Trends, embedding-based retrieval, multimodal analysis of product images, time-series demand forecasting, multiple human raters and a comparison of several LLMs."),

  h1("9. References"),
  ...refs.map(t => new Paragraph({ spacing: { line: LINE, after: 0 }, indent: { left: 720, hanging: 720 },
    alignment: AlignmentType.LEFT, children: [r(t)] })),
];

const doc = new Document({
  creator: "[Student Name]",
  title: "FashionLens AI Project Report",
  styles: {
    default: { document: { run: { font: FONT, size: BODY } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 30, bold: true },
        paragraph: { spacing: { before: 0, after: 120, line: 300 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "242424" },
        paragraph: { spacing: { before: 200, after: 60, line: 300 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.mkdirSync(`${ROOT}/report`, { recursive: true });
  fs.writeFileSync(`${ROOT}/report/FashionLens_AI_Project_Report_DRAFT.docx`, buf);
  console.log("written");
});
