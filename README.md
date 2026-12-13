# FaithfulMed: A Multi-Agent System for Faithful, Patient-Friendly Medical Explanations

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Aanchal Puri     | @aanchalpuri  | Developed the vector retrieval index using Gemini embeddings and ChromaDB (RAG pipeline) over the MedlinePlus glossary and health guidelines. Chained the 5 agents into one end-to-end Google ADK pipeline (pipeline/): modified input and output handoffs between agents, retry and timeout handling, and the batch runner that evaluates the pipeline over the MTSamples set.  |
| Arshiya Salehi   | @arshiya-salehi | Developing the UI and connecting the agent to work with each other, and also worked on Synthia data generation. |
| Rudra Patel      | @rudra-045    | Added refusal detection and aggregate scoring to the shared evaluation harness; integrated and evaluated the 50 single-agent Gemini baseline outputs. |
| Jia Panjwani     | @jiap6        | .... |
| Aliaa Mahgoub    | @AliaaMahgoub | Performed MedlinePlus exploratory data analysis, contributed to vector retrieval index with Aanchal, developed and tested extractor agent|
| Shayna Jain      | @shaynajain   | Created medaesqa_eda.ipynb; developed mtsamples_baseline.ipynb, including dataset curation and single-agent Gemini baseline generation. |
| Lauren Cullari   | @lcullari     | Did an exploratory data analysis on MedAESQA, curated the ~50 sample dataset for the single-agent baseline using MTSamples with Shayna. |

---
 
## 🏗️ **Project Overview**
 
**The problem.** Clinical notes, lab reports and discharge instructions are written for clinicians. Patients routinely misunderstand them, which is the well-documented health-literacy gap. LLMs can rewrite medical text in plain language, but they can also drop details, change negations or add claims the source never made, and that blocks patient-facing use.
 
**Our research question.** Does a pipeline of specialized agents produce explanations that are both more readable and more faithful than a single well-prompted LLM, and which agents actually matter for each goal?
 
**Scope.** We simplify de-identified clinical notes from MTSamples, use MedlinePlus as a retrieval source for plain-language term definitions, and calibrate our Verifier against MedAESQA's human accuracy and evidence-support labels. A single-Gemini-call baseline on the same notes is our comparison point.
 
## 🏗️ **Project Overview**
 
**The problem.** Clinical notes, lab reports and discharge instructions are written for clinicians. Patients routinely misunderstand them, which is the well-documented health-literacy gap. LLMs can rewrite medical text in plain language, but they can also drop details, change negations or add claims the source never made, and that blocks patient-facing use.
 
**Our research question.** Does a pipeline of specialized agents produce explanations that are both more readable and more faithful than a single well-prompted LLM, and which agents actually matter for each goal?
 
**Scope.** We simplify de-identified clinical notes from MTSamples, use MedlinePlus as a retrieval source for plain-language term definitions, and calibrate our Verifier against MedAESQA's human accuracy and evidence-support labels. A single-Gemini-call baseline on the same notes is our comparison point.
 
**Success criteria (from the project brief).**
 
| Criterion | Target | Status |
|-----------|--------|--------|
| Readability | ≥ 80% of outputs at Flesch-Kincaid grade ≤ 8 | **Met:** 98% at grade ≤ 8, mean grade 6.18 (50-note set) |
| Faithfulness | ≥ 85% factual fidelity against human labels | 96% final Verifier pass rate; Verifier-judged, human labels pending |
| Hallucination rate | < 10% of outputs with a clinically meaningful unsupported claim | 0% with a Verifier-flagged high-severity issue; human check pending |
| Multi-agent vs. single-agent | ≥ 15% absolute faithfulness improvement | Pending: baseline not yet scored with the same Verifier |
| Verifier agreement with humans | ≥ 80% agreement, Cohen's κ ≥ 0.6 | Calibration script in `notebooks/calibrate_verifier.py`; results pending |
 
---
 
## 🧩 **Pipeline Architecture**
 
```
Clinical note
   │
   ▼
Extractor ──► atomic clinical facts (text, type, exact source quote)
   │
   ▼
Simplifier ──► plain-language draft, with MedlinePlus passages retrieved for term definitions (RAG)
   │
   ▼
Readability ──► rewrite toward the target grade level, protecting every clinical fact
   │
   ▼
┌─► Verifier ──► checks faithfulness, omissions, unsupported additions, reading level
│     │ passes ──────────────────────────────────┐
│     ▼ fails                                    │
└── Refiner ──► fixes only what was flagged      │   (at most 2 refinements)
                                                 ▼
                                   Final Verifier ──► scores the text that is shown
```
 
| Agent | Role | Owners |
|-------|------|--------|
| Extractor | Pulls atomic facts with types and exact source quotes; atoms whose quote is not in the note are rejected | Lauren, Aliaa |
| Simplifier | Plain-language rewrite using retrieved MedlinePlus definitions; patient facts come only from the note | Aanchal |
| Verifier | LLM-as-judge for faithfulness, omissions, unsupported additions and reading level | Shayna, Jia |
| Refiner | Applies only the fixes the Verifier flagged, within the two-round cap | Rudra |
| Readability | Revises the draft toward the target grade while preserving facts, negation and uncertainty | Rudra, Arshiya |

 
Design decisions, following the project's technical review:
 
- **Deterministic flow, bounded loop.** The agents run in a fixed order, and the only loop is Verifier↔Refiner, capped at two refinements. There is no open-ended agent recursion.
- **Source of truth.** The original note is the only source of patient facts. MedlinePlus text may only explain terminology.
- **Final check.** The last Refiner output would otherwise never be re-verified, so a final Verifier pass scores the text that is actually shown.
- **Ablation switches.** `build_pipeline(use_extractor=..., use_readability=..., use_refine_loop=..., final_check=...)` and `use_rag=...` let the same code run each ablation.
 
There are two implementations in this repo:
 
- `pipeline/` is the Google ADK pipeline described above (`SequentialAgent` plus a bounded `LoopAgent`).
- `agents/` is a stepwise workbench that calls Gemini directly and lets you run one agent at a time in a local Gradio UI.
 
---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts

### Agent pipeline and local UI

The agents call Gemini directly through `google-genai`; orchestration and
handoffs are managed by the project code rather than an agent framework. The
shared `PipelineCase` validates Extractor atoms and adapts them for the
Simplifier, Readability, Verifier, and Refiner. See the [Simplifier README](agents/simplifier/README.md)
and [Readability README](agents/readability/README.md) for details.

Install dependencies and run the local workbench from the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$secureKey = Read-Host -AsSecureString "Gemini API key"
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
$env:FAITHFULMED_MODEL = "gemini-3.5-flash-lite"
.\.venv\Scripts\python.exe -m agents.ui
```

Open the localhost URL printed by Gradio (normally `http://127.0.0.1:7860`).
Use **Run next in sequence** to proceed through Extractor → Simplifier →
Readability → Verifier, with Refiner inserted when Verifier reports issues.
Or select and run an individual agent. Each result shows that agent's exact
input, output, and next handoff. After Refiner, run Verifier again; refinement
is capped at two runs. Reset starts a fresh sequence. Changing the note or
settings requires rerunning Extractor to prevent stale inputs.

Dataset examples are read from this machine and are not sent until an agent is
run. If MedlinePlus retrieval is enabled, its query is also sent to Gemini for
embedding. Use synthetic or approved de-identified notes only, and keep the
interface bound to localhost. Every run requires human review; a passing
Verifier is not proof of clinical correctness. The optional MedlinePlus index is
local and not committed; retrieved definitions may help explain terminology
but never establish patient-specific facts.

The Readability output is measured independently using Flesch-Kincaid grade
(the primary <= 8 target), Flesch Reading Ease, SMOG, Coleman-Liau, Automated
Readability Index, Gunning Fog, Dale-Chall, sentence length, and difficult-word
ratio. These are complementary estimates, not guarantees; difficult-word ratio
is not a medical-jargon detector. `assess_candidate` checks protected facts and
keeps a failed rewrite from silently replacing its input.

Run the synthetic pipeline or offline tests:

```powershell
.\.venv\Scripts\python.exe -m agents.run_pipeline
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The pipeline and handoff tests use injected fake executors and need no Gemini
key. `python -m agents.evaluate_verifier_cases` runs live synthetic cases and
uses Gemini API quota.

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
