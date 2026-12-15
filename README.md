# FaithfulMed: A Multi-Agent System for Faithful, Patient-Friendly Medical Explanations

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Aanchal Puri     | @aanchalpuri  | Developed the vector retrieval index using Gemini embeddings and ChromaDB (RAG pipeline) over the MedlinePlus glossary and health guidelines. Chained the 5 agents into one end-to-end Google ADK pipeline (pipeline/): modified input and output handoffs between agents, retry and timeout handling, and the batch runner that evaluates the pipeline over the MTSamples set.  |
| Arshiya Salehi   | @arshiya-salehi | Developing the UI and connecting the agent to work with each other, and also worked on Synthia data generation. |
| Rudra Patel      | @rudra-045    | Developed and tested the Refiner Agent to improve medical explanations using feedback from the Verifier Agent. Integrated the Verifier–Refiner loop into the multi-agent pipeline, troubleshooting agent communication and output handling. Contributed to clinical fact annotation and factual accuracy evaluation, comparing baseline and multi-agent outputs to identify missing, incorrect, or preserved medical information. |
| Jia Panjwani     | @jiap6        | .... |
| Aliaa Mahgoub    | @AliaaMahgoub | Performed MedlinePlus exploratory data analysis. Contributed to vector retrieval index with Aanchal. Developed and tested atom extraction with the extractor agent. Manually annotated baseline results to obtain error analysis, including creating the system for these annotations to code and quantify qualitative results.|
| Shayna Jain      | @shaynajain   | Conducted exploratory data analysis on MedAESQA and developed the MTSamples evaluation dataset and single-agent Gemini baseline. Co-developed and tested the Verifier agent, contributed to the Refiner implementation and verification-refinement loop, and developed an LLM-assisted annotation pipeline to evaluate approximately 3,000 atomic clinical facts across baseline and multi-agent outputs. Contributed to stratified sampling for human validation, comparative performance analysis, and the final presentation. |
| Lauren Cullari   | @lcullari     | Did an exploratory data analysis on MedAESQA, curated the ~50 sample dataset for the single-agent baseline using MTSamples with Shayna. |

---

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

## 📊 **Data**
 
| Dataset | Use in this project |
|---------|---------------------|
| **MTSamples** (~5,000 de-identified transcribed medical reports) | Source notes to simplify |
| **MedAESQA** (40 health questions with human accuracy and evidence-support judgments) | Verifier calibration and faithfulness evaluation |
| **MedlinePlus glossary and health guidelines** | RAG knowledge base for the Simplifier |
| **PLABA, MedQuAD, Synthea** | Planned or supporting: gold plain-language pairs, consumer-health tone, synthetic FHIR records |
 
**The evaluation set.** `data/mtsamples_baseline_outputs.csv` holds 50 MTSamples notes. They were selected by dropping notes with no transcription, keeping notes of 100 to 800 words, removing duplicates, taking the 10 most common specialties, and sampling 5 notes per specialty with a fixed seed (42). The same file also contains the single-prompt baseline output for each note, generated with `gemini-3.5-flash-lite` and asked to simplify to an 8th-grade level. **This set is frozen:** every before-and-after comparison uses these notes, so do not edit it.
 
**Licensing and handling.** MTSamples is de-identified; handle it with care and do not re-post raw records (the batch results omit the original note text for that reason). MedAESQA is CC BY 4.0. PLABA is research-use only and must be cited, not redistributed.
 
---
 
## 🧠 **Model Development**
 
- **Models.** Gemini via the Google AI Studio API. Current defaults: `gemini-3.1-flash-lite` for the Extractor; `gemini-3.5-flash-lite` for the Simplifier and Verifier (the Simplifier imports the Verifier's model constant); the Refiner follows the pipeline model, and Readability follows `FAITHFULMED_MODEL`. These are set in code and can change. The final leaderboard will compare Gemini with Gemma and one external open model.
- **Retrieval.** `gemini-embedding-001` at 768 dimensions with ChromaDB. Queries are built from the Extractor's atoms (one query per atom, up to 6), or per sentence when there are no atoms. Claimed definitions are only kept if the term really appears in the cited passage.
- **Structured output.** Extractor, Simplifier and Verifier return schema-validated JSON. The pipeline normalizes the Verifier's pass flags so a check with issues can never be marked as passed.
- **Reliability.** Every model call has a 90-second timeout and retries on 429, 500 and 503 errors with exponential backoff.
- **Evaluation.** Readability is measured independently with `textstat` (Flesch-Kincaid grade as the primary target of grade 8 or below, plus SMOG and others). Faithfulness comes from the Verifier, which is being calibrated against MedAESQA human labels with Cohen's κ.
 
---
 
## 📈 **Results & Key Findings**
 
**Full pipeline over the 50-note MTSamples set** (all agents on, target grade 8):
 
| Metric | Result | Target |
|--------|--------|--------|
| Mean Flesch-Kincaid grade | 6.18 | n/a |
| Outputs at grade ≤ 8 | 98% | ≥ 80% |
| Final Verifier pass rate | 96% | n/a |
| Mean refine rounds per note | 1.02 | at most 2 |
| Outputs with a high-severity issue | 0% | n/a |
| Mean latency per note | 70 s | n/a |

## 🚀 **Next Steps**
 
1. Score the single-prompt baseline with the same Verifier and metrics, and compare it with the pipeline run above.
2. Run the ablation table: drop the Extractor, retrieval, Readability and the Verifier↔Refiner loop one at a time.
3. Finish Verifier calibration against MedAESQA (target κ ≥ 0.6).
4. Build the leaderboard across Gemini, Gemma and one external open model (faithfulness, readability, latency, cost, openness).
5. Error analysis by content type (lab values, drug names, procedures): which errors appear and which agent catches them.
6. Finish the hosted demo with per-agent traces.
 
**Known limitations**
 
- Faithfulness results are Verifier-judged only; human labels and Verifier calibration (κ) are still pending.
- Evaluated on one 50-note set so far, one run per note. Outputs vary between runs.
- The Simplifier and Verifier currently share a model, so the judge may favor its own wording. Splitting them is planned.
- Flesch-Kincaid is a rough measure on medical text: drug names and parenthetical definitions raise the grade.
- Long MTSamples notes (hundreds of words, many sections) are harder than the demo note and may need longer outputs or more refinement rounds.
- Two orchestration implementations (`pipeline/` and `agents/`) exist and need to be reconciled so every reported number comes from one code path.
- Free-tier rate limits (about 15 requests per minute per model) limit how fast evaluations can run.
- ADK reports `LoopAgent` and `SequentialAgent` deprecation warnings (it is moving toward `Workflow`). They are harmless for now.
- Not clinically validated. Outputs always need human review.
 
---
 
## 📝 **License**
 
Data sources keep their own licenses: MedAESQA is CC BY 4.0, PLABA is research-use only, and MTSamples is de-identified and should not be re-posted.
 
---

## 📄 **References**
 
- MedAESQA: evidence-supported medical QA with human judgments. <https://osf.io/ydbzq> · <https://github.com/deepaknlp/MedAESQA>
- MTSamples transcribed medical reports. <https://www.mtsamples.com/>
- PLABA: Attal et al., *Scientific Data*, 2023. <https://osf.io/rnpmf/>
- MedQuAD consumer health Q&A. <https://github.com/abachaa/MedQuAD>
- MedlinePlus, U.S. National Library of Medicine. <https://medlineplus.gov/>
- Synthea synthetic patient generator. <https://synthetichealth.github.io/synthea/>
- Google Agent Development Kit. <https://google.github.io/adk-docs>
- Gemini API and `google-genai` SDK. <https://ai.google.dev/gemini-api/docs>
 
---
 
## 🙏 **Acknowledgements**
 
Thank you to our Challenge Advisor, Sarita Anand Joshi, and our AI Studio Coach, Rohil Saraf, for guidance throughout the project, to Google for hosting the challenge, and to Break Through Tech for the AI Studio program.
 
