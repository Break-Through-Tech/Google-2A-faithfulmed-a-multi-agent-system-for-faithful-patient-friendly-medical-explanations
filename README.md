# FaithfulMed: A Multi-Agent System for Faithful, Patient-Friendly Medical Explanations

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Aanchal Puri     | @aanchalpuri  | Developed the vector retrieval index using Gemini embeddings and ChromaDB (RAG pipeline) over the MedlinePlus glossary and health guidelines  |
| Arshiya Salehi   | @arshiya-salehi | Developing the UI and connecting the agent to work with each other, and also worked on Synthia data generation. |
| Rudra Patel      | @rudra-045    | Added refusal detection and aggregate scoring to the shared evaluation harness; integrated and evaluated the 50 single-agent Gemini baseline outputs. |
| Jia Panjwani     | @jiap6        | .... |
| Aliaa Mahgoub    | @AliaaMahgoub | Performed MedlinePlus exploratory data analysis, contributed to vector retrieval index with Aanchal, developed and tested extractor agent|
| Shayna Jain      | @shaynajain   | Created medaesqa_eda.ipynb; developed mtsamples_baseline.ipynb, including dataset curation and single-agent Gemini baseline generation. |
| Lauren Cullari   | @lcullari     | Did an exploratory data analysis on MedAESQA, curated the ~50 sample dataset for the single-agent baseline using MTSamples with Shayna. |

---

## 🎯 **Project Highlights**

**Example:**

- Developed a machine learning model using `[model type/technique]` to address `[challenge project task]`.
- Achieved `[key metric or result]`, demonstrating `[value or impact]` for `[host company]`.
- Generated actionable insights to inform business decisions at `[host company or stakeholders]`.
- Implemented `[specific methodology]` to address industry constraints or expectations.

---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts

### Agent pipeline and local UI

The `agents/` package retains the earlier direct-Gemini implementation and its
shared `PipelineCase` evaluation helpers. The local workbench described below
runs the Google ADK workflow in `pipeline/`, while reusing the project's
benchmark metrics and frozen MedAESQA evaluation data. See the
[Simplifier README](agents/simplifier/README.md) and
[Readability README](agents/readability/README.md) for the agent details.

Install dependencies and run the local workbench from the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pipeline.ui
```

Before starting the workbench, create a repository-root `.env` file locally
and add `GEMINI_API_KEY=your-key` to it. Do not share or commit this file;
`.gitignore` excludes it. The pipeline loads `.env` server-side and passes the
key to the Gemini SDK for authentication, separately from model prompts. It
prefers `GEMINI_API_KEY` if both it and `GOOGLE_API_KEY` are set.

Open the localhost URL printed by Gradio (normally `http://127.0.0.1:7860`).
The **Live pipeline** tab runs the Google ADK implementation in `pipeline/`:
Extractor → Simplifier (with optional MedlinePlus retrieval) → Readability →
Verifier/Refiner loop → final Verifier. Use the stage controls to inspect the
same pipeline one step at a time; refinement is capped at two rounds. The
dashboard reports readability, extracted source-quoted facts, Verifier findings,
per-stage model timing/token usage when available, and a review trace.

Load a local MTSamples example or paste a synthetic/approved de-identified note.
The local example picker reads `data/mtsamples_baseline_outputs.csv`; it does
not send the note until you run the pipeline. Critical facts must be exact
quotes from the source. Keep the workbench bound to localhost and require human
review for every output.

The **Replay recorded run** tab accepts saved `pipeline_outputs*.jsonl` or
`pipeline_results*.csv` files. Replay is local and makes no Gemini calls.

The **Benchmarks** tab offers:
- **pipeline** — paired comparison against the same-note `simplified_transcription`
  baseline in MTSamples, including readability and heuristic fact coverage;
- **medaesqa** — Verifier performance against the frozen human answer-accuracy
  labels and Extractor exact nugget matching;
- **verifier** — synthetic positive/negative controls and a confusion matrix;
- **ablations** — full pipeline, MTSamples baseline, and leave-one-stage-out
  comparisons for readability and phrase-based fact coverage.

Start with a small **Case limit** (for example 1–3); `0` runs all available
cases and can make many live API calls. The MedAESQA source file must match the
pinned SHA-256 and IDs in [medaesqa_eval.py](agents/medaesqa_eval.py). Its
yes/no labels evaluate MedAESQA answers against expert answers; they do **not**
rate FaithfulMed-generated clinical-note explanations. MTSamples phrase
coverage is a heuristic, not human faithfulness judgment. Neither set is a
substitute for a project-specific clinician-reviewed evaluation.

Reports include benchmark version, model, branch/commit, Python version,
timestamps, dataset fingerprint, per-case scores, and token/duration summaries.
The API does not return billing cost; enter both current input and output prices
(USD per million tokens) to estimate cost. Missing token counts remain
unestimated. Check provider pricing and data-transfer policy before running.

The screenshots supplied as UI references include a UMLS lookup and a separate
independent fact-check stage. This codebase currently performs MedlinePlus
retrieval inside Simplifier and uses the Verifier; it does not have those
separate agents, so the UI labels them accordingly rather than implying those
checks ran.

The Readability output is measured independently using Flesch-Kincaid grade
(the primary <= 8 target), Flesch Reading Ease, SMOG, Coleman-Liau, Automated
Readability Index, Gunning Fog, Dale-Chall, sentence length, and difficult-word
ratio. These are complementary estimates, not guarantees; difficult-word ratio
is not a medical-jargon detector. `assess_candidate` checks protected facts and
keeps a failed rewrite from silently replacing its input.

The expandable **Agent trace and measurements** panel compares each stage's
output with its input where applicable. Extractor shows atom counts, categories,
duplicates, and quote-validation status; Simplifier shows text readability,
length, and retrieval status; Readability and Refiner show before/after
readability and length changes; Verifier shows issue counts by category/severity
and the separate deterministic-check result. Stage duration is measured
locally. These are diagnostic signals, not proof of factual accuracy: quote
validation is not Extractor recall, readability formulas do not assess medical
comprehension, Verifier checks are model judgments, and deterministic checks
are heuristics. Review the source and final output manually. For agent-quality
claims, evaluate the same frozen cases against human-labeled facts and compare
pipeline ablations.

Run the pipeline directly or run the offline tests:

```powershell
.\.venv\Scripts\python.exe -m pipeline.pipeline
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 🏗️ **Project Overview**

**Describe:**

- How this project is connected to the Break Through Tech AI Program
- Your AI Studio host company and the project objective and scope
- The real-world significance of the problem and the potential impact of your work

---

## 📊 **Data Exploration**

**You might consider describing the following (as applicable):**

* The dataset(s) used: origin, format, size, type of data
* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

---

## 🧠 **Model Development**

**You might consider describing the following (as applicable):**

* Model(s) used (e.g., CNN with transfer learning, regression models)
* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Performance metrics (e.g., Accuracy, F1 score, RMSE)
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

**You might consider addressing the following (as applicable):**

* What are some of the limitations of your model?
* What would you do differently with more time/resources?
* What additional datasets or techniques would you explore?

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thank your Challenge Advisor, host company representatives, TA, and others who supported your project.
