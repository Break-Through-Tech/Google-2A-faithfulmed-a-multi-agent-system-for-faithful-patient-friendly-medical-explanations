"""FaithfulMed workbench for the Google ADK pipeline."""

from __future__ import annotations

import csv
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import gradio as gr
import matplotlib.pyplot as plt
from gradio.themes import Soft

from agents.readability.metrics import measure_readability
from pipeline.benchmarks import REPORT_DIR, SUITES, run_suite
from pipeline.pipeline import run_pipeline, run_pipeline_stage


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
BENCHMARK_HEADERS = [
    "case_id",
    "variant",
    "category",
    "expected_issue",
    "detected_issue",
    "fact_coverage",
    "flesch_kincaid_grade",
    "word_count",
    "duration_seconds",
    "model_calls",
    "input_tokens",
    "output_tokens",
    "estimated_cost_usd",
]
STAGES = (
    "Extractor",
    "Simplifier",
    "Readability",
    "Verifier",
    "Refiner",
    "Final Verifier",
)
SYNTHETIC_SOURCE = (
    "The patient reports a dry cough for three days. No fever or shortness of "
    "breath is reported. A viral upper respiratory infection is suspected. "
    "The plan is rest, fluids, and follow-up if symptoms worsen or persist."
)
_MAX_REPLAY_FILE_BYTES = 50 * 1024 * 1024

CUSTOM_CSS = """
:root {
  --fm-bg: #f4f2ea;
  --fm-line: #d8ded7;
  --fm-green: #2e5b4f;
  --fm-amber: #b36a3c;
  --fm-text: #1f2d28;
  --fm-muted: #64736a;
}
.gradio-container {
  max-width: 1540px !important;
  background:
    radial-gradient(ellipse at 10% 0%, rgba(46, 91, 79, .08), transparent 34%),
    radial-gradient(ellipse at 92% 8%, rgba(179, 106, 60, .07), transparent 32%),
    var(--fm-bg) !important;
  color: var(--fm-text) !important;
}
.fm-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 18px 22px; margin: 8px 0 18px; border: 1px solid var(--fm-line);
  border-radius: 20px; background: rgba(255, 255, 255, .92);
}
.fm-brand { display:flex; align-items:center; }
.fm-brand h1 { font-size:22px; margin:0; color:var(--fm-green); }
.fm-brand p { margin:3px 0 0; color:var(--fm-muted); font-size:13px; }
.fm-badges { display:flex; flex-wrap:wrap; gap:8px; justify-content:flex-end; }
.fm-badge {
  border:1px solid var(--fm-line); border-radius:999px; padding:7px 11px;
  color:var(--fm-green); background:#f7f8f3; font-size:12px;
}
.fm-panel {
  border:1px solid var(--fm-line); border-radius:18px; padding:18px;
  background:rgba(255, 255, 255, .9);
}
.fm-cards { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; }
.fm-card {
  min-height:118px; padding:16px; border:1px solid var(--fm-line);
  border-radius:16px; background:linear-gradient(145deg,#ffffff,#f8f8f2);
}
.fm-card-label { color:var(--fm-muted); font-size:11px; letter-spacing:.13em; text-transform:uppercase; }
.fm-card-value { margin-top:12px; color:var(--fm-text); font-size:25px; font-weight:700; }
.fm-card-note { margin-top:5px; color:var(--fm-muted); font-size:12px; line-height:1.45; }
.fm-flow { display:grid; grid-template-columns:repeat(auto-fit,minmax(112px,1fr)); gap:8px; padding:12px 2px; }
.fm-node {
  min-width:0; padding:13px 10px; text-align:center;
  border:1px solid var(--fm-line); border-radius:14px; background:#ffffff;
}
.fm-node.done { border-color:var(--fm-green); box-shadow:inset 0 0 18px rgba(46,91,79,.08); }
.fm-node-title { font-weight:650; font-size:13px; }
.fm-node-status { margin-top:6px; color:var(--fm-muted); font-size:10px; text-transform:uppercase; }
.fm-section-title { color:var(--fm-green); font-size:11px; letter-spacing:.16em; text-transform:uppercase; }
.fm-warning {
  color:#80502f; font-size:12px; padding:8px 10px;
  border-left:3px solid var(--fm-amber); background:#faf3ea;
}
@media (max-width: 820px) {
  .fm-header { align-items:flex-start; flex-direction:column; gap:14px; }
  .fm-cards { grid-template-columns:repeat(2,minmax(0,1fr)); }
}
"""

APP_THEME = Soft(primary_hue="green", neutral_hue="stone").set(
    body_background_fill="#f4f2ea",
    body_background_fill_dark="#f4f2ea",
    body_text_color="#1f2d28",
    body_text_color_dark="#1f2d28",
    body_text_color_subdued="#64736a",
    body_text_color_subdued_dark="#64736a",
    background_fill_primary="#f4f2ea",
    background_fill_primary_dark="#f4f2ea",
    background_fill_secondary="#ffffff",
    background_fill_secondary_dark="#ffffff",
    block_background_fill="#ffffff",
    block_background_fill_dark="#ffffff",
    block_border_color="#d8ded7",
    block_border_color_dark="#d8ded7",
    block_label_background_fill="#e8eee8",
    block_label_background_fill_dark="#e8eee8",
    block_label_text_color="#2e5b4f",
    block_label_text_color_dark="#2e5b4f",
    panel_background_fill="#ffffff",
    panel_background_fill_dark="#ffffff",
    input_background_fill="#ffffff",
    input_background_fill_dark="#ffffff",
    input_border_color="#cbd5ca",
    input_border_color_dark="#cbd5ca",
    input_placeholder_color="#78867d",
    input_placeholder_color_dark="#78867d",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_dark="#ffffff",
    button_secondary_border_color="#d8ded7",
    button_secondary_border_color_dark="#d8ded7",
    button_secondary_text_color="#2e5b4f",
    button_secondary_text_color_dark="#2e5b4f",
    table_text_color="#1f2d28",
    table_text_color_dark="#1f2d28",
    table_even_background_fill="#ffffff",
    table_even_background_fill_dark="#ffffff",
    table_odd_background_fill="#f2f5ef",
    table_odd_background_fill_dark="#f2f5ef",
    table_border_color="#d8ded7",
    table_border_color_dark="#d8ded7",
    code_background_fill="#f2f1e9",
    code_background_fill_dark="#f2f1e9",
)


def load_dataset_examples(
    data_dir: Path = DATA_DIR,
    limit: int = 8,
) -> dict[str, str]:
    if limit < 1:
        raise ValueError("Dataset example limit must be at least one.")
    path = data_dir / "mtsamples_baseline_outputs.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = {"sample_name", "transcription"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        records = [
            row for row in reader if (row.get("transcription") or "").strip()
        ]
    records.sort(
        key=lambda row: len(row["transcription"]),
        reverse=True,
    )
    return {
        (
            f"MTSamples | {row.get('sample_name') or 'Unnamed note'} | "
            f"{len(row['transcription'])} chars"
        ): row["transcription"].strip()
        for row in records[:limit]
    }


def load_selected_dataset_case(
    selection: str,
    examples: Mapping[str, str],
) -> str:
    if selection not in examples:
        raise ValueError("Select an available local MTSamples example.")
    return examples[selection]


def _protected_facts(text: str, source: str) -> list[str]:
    facts = [line.strip() for line in text.splitlines() if line.strip()]
    missing = [fact for fact in facts if fact not in source]
    if missing:
        raise ValueError(
            "Each protected fact must be an exact quote from the source note. "
            f"Not found: {missing[0]!r}"
        )
    return facts


def _latest_feedback(state: dict[str, Any]) -> dict[str, Any]:
    final = state.get("final_verifier_feedback")
    if isinstance(final, dict):
        return final
    loop = state.get("verifier_feedback")
    return loop if isinstance(loop, dict) else {}


def _issue_count(feedback: dict[str, Any], category: str | None = None) -> int:
    categories = (
        [category]
        if category
        else ["faithfulness", "omissions", "unsupported_additions", "reading_level"]
    )
    return sum(
        len((feedback.get(name) or {}).get("issues") or [])
        for name in categories
    )


def _render_cards(
    source: str | None,
    final_text: str,
    state: dict[str, Any],
    duration: float | None = None,
    model_usage: list[dict[str, Any]] | None = None,
) -> str:
    feedback = _latest_feedback(state)
    if source and source.strip():
        original_grade = measure_readability(source).flesch_kincaid_grade
        original_text = f"{original_grade:.1f}"
    else:
        original_text = "N/A"
    if final_text.strip():
        final_grade = state.get("fk_grade_after")
        if not isinstance(final_grade, (int, float)):
            final_grade = measure_readability(final_text).flesch_kincaid_grade
        grade_value = (
            f"{original_text} to {float(final_grade):.1f}"
            if original_text != "N/A"
            else f"{float(final_grade):.1f}"
        )
    else:
        grade_value = "N/A"
    atoms = state.get("clinical_atoms") or []
    atom_count = state.get("clinical_atom_count")
    if not isinstance(atom_count, int):
        atom_count = len(atoms)
    unsupported_count = _issue_count(feedback, "unsupported_additions")
    refinements = len(state.get("refiner_history") or [])
    usages = model_usage if model_usage is not None else state.get("model_usage", [])
    call_count = len(usages)
    input_tokens = sum(
        item["prompt_token_count"]
        for item in usages
        if isinstance(item.get("prompt_token_count"), int)
    )
    output_tokens = sum(
        item["output_token_count"]
        for item in usages
        if isinstance(item.get("output_token_count"), int)
    )
    latency = f"{duration:.1f}s" if isinstance(duration, (int, float)) else "N/A"
    cards = [
        ("Reading level", grade_value, "Flesch-Kincaid grade; lower is easier"),
        (
            "Source facts",
            str(atom_count),
            "Extractor atoms, with quoted evidence from the source",
        ),
        (
            "Verifier flags",
            str(unsupported_count),
            "Unsupported additions flagged in the latest Verifier result",
        ),
        (
            "Self-correction",
            f"{refinements} passes",
            f"{call_count} model calls | {latency} total elapsed",
        ),
    ]
    cards_html = "".join(
        '<div class="fm-card">'
        f'<div class="fm-card-label">{html.escape(label)}</div>'
        f'<div class="fm-card-value">{html.escape(value)}</div>'
        f'<div class="fm-card-note">{html.escape(note)}</div>'
        "</div>"
        for label, value, note in cards
    )
    token_note = (
        f"{input_tokens:,} prompt / {output_tokens:,} output tokens"
        if call_count
        else "Token usage unavailable until a model run completes"
    )
    return (
        '<div class="fm-cards">'
        f"{cards_html}"
        "</div>"
        f'<div class="fm-card-note" style="padding:8px 3px">{html.escape(token_note)}</div>'
    )


def _flow_html(state: dict[str, Any]) -> str:
    checks = [
        ("Extractor", bool(state.get("extractor_output"))),
        (
            "MedlinePlus context",
            bool(state.get("retrieved_chunks")),
        ),
        ("Simplifier", bool(state.get("simplified_output"))),
        ("Readability", bool(state.get("readability_draft"))),
        ("Verifier", bool(state.get("verifier_history"))),
        ("Refiner", bool(state.get("refiner_history"))),
        (
            "Final Verifier",
            isinstance(state.get("final_verifier_feedback"), dict),
        ),
    ]
    nodes = []
    for name, complete in checks:
        note = (
            "inside Simplifier"
            if name == "MedlinePlus context"
            else "completed"
            if complete
            else "not run"
        )
        class_name = "fm-node done" if complete else "fm-node"
        nodes.append(
            f'<div class="{class_name}"><div class="fm-node-title">'
            f"{html.escape(name)}</div><div class=\"fm-node-status\">"
            f"{html.escape(note)}</div></div>"
        )
    return (
        '<div class="fm-section-title">Pipeline status</div>'
        f'<div class="fm-flow">{"".join(nodes)}</div>'
        '<div class="fm-warning">MedlinePlus retrieval runs within Simplifier. '
        "This pipeline has no separate independent fact-check agent; the Verifier "
        "checks faithfulness, omissions, unsupported additions, and readability.</div>"
    )


def _trace_rows(
    state: dict[str, Any],
    duration: float | None = None,
) -> list[list[Any]]:
    usage = state.get("model_usage") or []

    def usage_for(agent: str, pass_number: int | None = None) -> list[dict[str, Any]]:
        matching = [item for item in usage if item.get("agent") == agent]
        if pass_number is not None:
            matching = matching[pass_number - 1 : pass_number]
        return matching

    def row(
        name: str,
        agent: str,
        status: str,
        details: str,
        pass_number: int | None = None,
    ) -> list[Any]:
        calls = usage_for(agent, pass_number)
        call_time = sum(
            item["duration_seconds"]
            for item in calls
            if isinstance(item.get("duration_seconds"), (int, float))
        )
        in_tokens = sum(
            item["prompt_token_count"]
            for item in calls
            if isinstance(item.get("prompt_token_count"), int)
        )
        out_tokens = sum(
            item["output_token_count"]
            for item in calls
            if isinstance(item.get("output_token_count"), int)
        )
        return [
            name,
            status,
            details,
            round(call_time, 3) if calls else None,
            len(calls),
            in_tokens if calls else None,
            out_tokens if calls else None,
        ]

    rows = []
    if state.get("extractor_output"):
        rows.append(row(
            "Extractor",
            "extractor_agent",
            "Completed",
            f"{len(state.get('clinical_atoms') or [])} source-quoted facts",
        ))
    if state.get("simplified_output"):
        sources = state.get("sources_used") or []
        rows.append(row(
            "Simplifier",
            "simplifier_agent",
            "Completed",
            f"{len(sources)} verified reference definitions",
        ))
    if state.get("readability_draft"):
        rows.append(row(
            "Readability",
            "readability_agent",
            "Completed",
            "Draft revised for readability",
        ))
    for verifier in state.get("verifier_history") or []:
        name = verifier["agent"]
        if name == "loop_verifier":
            label = f"Verifier pass {verifier['pass']}"
        else:
            label = "Final Verifier"
        rows.append(row(
            label,
            name,
            "Accepted" if verifier["overall_pass"] else "Review needed",
            f"{_issue_count(verifier['feedback'])} issue(s)",
            verifier["pass"],
        ))
    for refinement in state.get("refiner_history") or []:
        rows.append(row(
            f"Refiner pass {refinement['pass']}",
            "Refiner",
            "Completed",
            "Applied a targeted revision",
            refinement["pass"],
        ))
    retrieved = state.get("retrieved_chunks") or []
    if retrieved:
        rows.append([
            "MedlinePlus retrieval",
            "Completed",
            f"{len(retrieved)} context passage(s); part of Simplifier",
            None,
            0,
            None,
            None,
        ])
    if duration is not None:
        rows.append([
            "Complete workflow",
            "Finished",
            "Wall-clock elapsed time",
            round(duration, 3),
            len(usage),
            None,
            None,
        ])
    return rows


def _evidence_rows(
    source: str | None,
    state: dict[str, Any],
) -> list[list[str]]:
    rows = []
    for atom in state.get("clinical_atoms") or []:
        quote = str(atom.get("source_quote") or "")
        rows.append([
            str(atom.get("type") or ""),
            str(atom.get("text") or ""),
            quote,
            "Exact source quote" if source and quote and quote in source else "Not available",
        ])
    return rows


def _finding_rows(state: dict[str, Any]) -> list[list[str]]:
    feedback = _latest_feedback(state)
    rows = []
    for category in (
        "faithfulness",
        "omissions",
        "unsupported_additions",
        "reading_level",
    ):
        for issue in (feedback.get(category) or {}).get("issues") or []:
            rows.append([
                category,
                str(issue.get("severity") or ""),
                str(issue.get("description") or ""),
                str(issue.get("source_evidence") or ""),
                str(issue.get("simplified_evidence") or ""),
            ])
    return rows


def _workflow_outputs(
    source: str | None,
    state: dict[str, Any],
    *,
    duration: float | None = None,
    status: str,
):
    final_text = str(
        state.get("final_text")
        or state.get("simplified_text")
        or ""
    )
    usage = state.get("model_usage") or []
    return (
        state,
        status,
        final_text,
        _render_cards(source, final_text, state, duration, usage),
        _flow_html(state),
        _trace_rows(state, duration),
        _evidence_rows(source, state),
        _finding_rows(state),
        state,
    )


async def run_full_ui_workflow(
    source: str,
    protected_facts_text: str,
    target_grade: int,
    use_rag: bool,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
):
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Enter a source note before starting the pipeline.")
    facts = _protected_facts(protected_facts_text, source)
    def report_progress(agent_name: str) -> None:
        label = agent_name.replace("_", " ").title()
        progress(None, desc=f"Running {label}")

    result = await run_pipeline(
        source,
        grade=int(target_grade),
        use_rag=use_rag,
        protected_facts=facts,
        verbose=False,
        progress_callback=report_progress,
    )
    state = result["state"]
    state["model_usage"] = result.get("model_usage", [])
    state["refiner_history"] = result.get("refiner_history", [])
    state["verifier_history"] = result.get("verifier_history", [])
    elapsed = result["duration_seconds"]
    verdict = result.get("final_verdict") or {}
    review = (
        "Verifier accepted this draft; human review is still required."
        if verdict.get("overall_pass")
        else "Verifier flagged this draft for human review."
    )
    progress(1.0, desc="Pipeline complete")
    return _workflow_outputs(
        source,
        state,
        duration=elapsed,
        status=f"Pipeline finished in {elapsed:.1f}s. {review}",
    )


def _set_next_stage(stage: str, state: dict[str, Any]) -> None:
    if stage == "Extractor":
        state["next_stage"] = "Simplifier"
    elif stage == "Simplifier":
        state["next_stage"] = "Readability"
    elif stage == "Readability":
        state["next_stage"] = "Verifier"
    elif stage == "Verifier":
        feedback = state.get("verifier_feedback") or {}
        if feedback.get("overall_pass"):
            state["next_stage"] = "Final Verifier"
        elif state.get("refine_rounds", 0) < 2:
            state["next_stage"] = "Refiner"
        else:
            state["next_stage"] = "Final Verifier"
    elif stage == "Refiner":
        state["next_stage"] = "Verifier"
    else:
        state["next_stage"] = None


async def run_ui_stage(
    source: str,
    protected_facts_text: str,
    target_grade: int,
    use_rag: bool,
    state: dict[str, Any] | None,
    stage: str,
):
    if not source.strip():
        raise ValueError("Enter a source note before running a pipeline stage.")
    facts = _protected_facts(protected_facts_text, source)
    current = dict(state or {})
    expected = current.get("next_stage", "Extractor")
    if stage != expected:
        raise ValueError(f"Run {expected} next; {stage} is not ready yet.")
    current["user_protected_facts"] = facts
    updated = await run_pipeline_stage(
        stage,
        source,
        current,
        grade=int(target_grade),
        use_rag=use_rag,
    )
    _set_next_stage(stage, updated)
    status = (
        f"Completed {stage}. Next: {updated['next_stage']}."
        if updated["next_stage"]
        else "Pipeline sequence complete. Human review is required."
    )
    return _workflow_outputs(source, updated, status=status)


async def run_next_ui_stage(
    source: str,
    protected_facts_text: str,
    target_grade: int,
    use_rag: bool,
    state: dict[str, Any] | None,
):
    stage = (state or {}).get("next_stage", "Extractor")
    if stage is None:
        raise ValueError("The pipeline sequence is complete. Reset to start again.")
    return await run_ui_stage(
        source,
        protected_facts_text,
        target_grade,
        use_rag,
        state,
        stage,
    )


def _resolve_file_path(file_value: Any) -> Path:
    value = getattr(file_value, "name", file_value)
    if not isinstance(value, str) or not value:
        raise ValueError("Choose a recorded JSONL or CSV result file.")
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"Recorded result file not found: {path}")
    if path.stat().st_size > _MAX_REPLAY_FILE_BYTES:
        raise ValueError("Recorded result file must be 50 MB or smaller.")
    return path


def load_replay_file(file_value: Any):
    path = _resolve_file_path(file_value)
    records: list[dict[str, Any]] = []
    if path.suffix.casefold() == ".jsonl":
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON on line {line_number} of {path.name}."
                    ) from error
                if isinstance(item, dict):
                    records.append(item)
    elif path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            records.extend(dict(row) for row in csv.DictReader(file))
    else:
        raise ValueError("Recorded replay accepts .jsonl or .csv files.")
    if not records:
        raise ValueError("The selected file contains no replayable records.")
    ids = []
    for index, item in enumerate(records):
        case_id = str(
            item.get("case_id")
            or item.get("sample_name")
            or item.get("idx")
            or index + 1
        )
        item["_replay_id"] = str(index)
        item["_replay_label"] = (
            f"{case_id} - {item.get('status', 'recorded')}"
        )
        ids.append((item["_replay_label"], str(index)))
    return gr.update(choices=ids, value=ids[0][1]), records, (
        f"Loaded {len(records)} recorded run(s) from {path.name}. "
        "Replay is local and makes no model/API calls."
    )


def render_replay(
    selected_id: str | None,
    records: list[dict[str, Any]] | None,
):
    if not records or selected_id is None:
        raise ValueError("Load a replay file and choose a recorded case.")
    try:
        record = records[int(selected_id)]
    except (ValueError, IndexError) as error:
        raise ValueError("Choose a case from the loaded replay file.") from error
    recorded_atoms = record.get("atoms")
    if recorded_atoms is None or recorded_atoms == "":
        atoms: list[dict[str, Any]] = []
        atom_count = 0
    elif isinstance(recorded_atoms, list):
        if not all(isinstance(atom, dict) for atom in recorded_atoms):
            raise ValueError("Recorded atoms must be a list of fact objects.")
        atoms = recorded_atoms
        atom_count = len(atoms)
    else:
        try:
            atom_count = int(recorded_atoms)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Recorded atoms must be a list of fact objects or a count."
            ) from error
        if atom_count < 0:
            raise ValueError("Recorded atom count cannot be negative.")
        atoms = []
    state = {
        "clinical_atoms": atoms,
        "clinical_atom_count": atom_count,
        "sources_used": record.get("sources_used") or [],
        "verifier_history": record.get("verifier_history") or [],
        "refiner_history": record.get("refiner_history") or [],
        "final_verifier_feedback": record.get("final_verdict"),
        "verifier_feedback": record.get("loop_verdict"),
        "fk_grade_before": record.get("fk_grade_before"),
        "fk_grade_after": record.get("fk_grade_after"),
        "model_usage": record.get("model_usage") or [],
    }
    final_text = str(
        record.get("final_text")
        or record.get("simplified_output")
        or ""
    )
    duration = record.get("latency_s", record.get("duration_seconds"))
    try:
        duration = float(duration) if duration not in (None, "") else None
    except (TypeError, ValueError):
        duration = None
    label = record.get("_replay_label", "Recorded run")
    outputs = _workflow_outputs(
        None,
        state,
        duration=duration,
        status=f"Replaying {label}. No Gemini calls were made.",
    )
    return (
        outputs[1],
        outputs[3],
        outputs[4],
        outputs[5],
        outputs[6],
        outputs[7],
        final_text,
        outputs[8],
    )


def _case_rows(suite: str, report: dict[str, Any]) -> list[list[Any]]:
    rows = []

    def add(
        case_id: str,
        variant: str,
        metrics: dict[str, Any] | None = None,
        duration: float | None = None,
        usage: list[dict[str, Any]] | None = None,
        category: str = "",
        expected: bool | None = None,
        detected: bool | None = None,
    ) -> None:
        metrics = metrics or {}
        readability = metrics.get("readability") or {}
        usage = usage or []
        rows.append([
            case_id,
            variant,
            category,
            expected,
            detected,
            metrics.get("required_fact_coverage"),
            readability.get("flesch_kincaid_grade"),
            readability.get("word_count"),
            duration,
            len(usage),
            _token_total(usage, "prompt_token_count"),
            _token_total(usage, "output_token_count"),
            None,
        ])

    for case in report.get("cases", []):
        case_id = str(case.get("case_id", ""))
        if suite == "pipeline":
            add(case_id, "Dataset baseline", case.get("baseline"))
            add(
                case_id,
                "Full pipeline",
                case.get("pipeline_final"),
                case.get("pipeline_duration_seconds"),
                case.get("model_usage"),
            )
        elif suite == "ablations":
            for variant, result in case.get("variants", {}).items():
                add(
                    case_id,
                    variant,
                    result.get("metrics"),
                    result.get("duration_seconds"),
                    result.get("model_usage"),
                )
        elif suite == "medaesqa":
            add(
                case_id,
                f"Verifier - {case.get('candidate_model_id', '')}",
                category=str(case.get("category", "")),
                expected=case.get("expected_issue"),
                detected=case.get("detected_issue"),
                duration=case.get("duration_seconds"),
                usage=case.get("model_usage"),
            )
        else:
            add(
                case_id,
                "Verifier",
                category=str(case.get("category", "")),
                expected=case.get("expected_issue"),
                detected=case.get("detected_issue"),
                duration=case.get("duration_seconds"),
                usage=case.get("model_usage"),
            )
    if suite == "medaesqa":
        for case in report.get("extractor_questions", []):
            add(
                str(case.get("case_id", "")),
                "Extractor vs. expert nuggets",
                case.get("metrics"),
                case.get("duration_seconds"),
                case.get("model_usage"),
            )
    return rows


def _token_total(usage: list[dict[str, Any]], field: str) -> int | None:
    values = [
        item[field]
        for item in usage
        if isinstance(item.get(field), int)
    ]
    return sum(values) if values else None


def _style_axes(fig, axes) -> None:
    fig.patch.set_facecolor("#f4f2ea")
    for axis in axes:
        axis.set_facecolor("#ffffff")
        axis.tick_params(colors="#64736a")
        axis.title.set_color("#1f2d28")
        axis.xaxis.label.set_color("#64736a")
        axis.yaxis.label.set_color("#64736a")
        for spine in axis.spines.values():
            spine.set_color("#d8ded7")
        axis.grid(alpha=0.35, color="#c4cec4")


def _benchmark_figures(suite: str, report: dict[str, Any]):
    summary = report.get("summary") or {}
    if suite in {"pipeline", "ablations"}:
        if suite == "pipeline":
            labels = ["Dataset baseline", "Full pipeline"]
            metrics = [
                (
                    "Required-fact phrase coverage",
                    [
                        summary.get("mean_baseline_required_fact_coverage", 0.0),
                        summary.get("mean_pipeline_required_fact_coverage", 0.0),
                    ],
                ),
                (
                    "Flesch-Kincaid grade (lower is easier)",
                    [
                        summary.get("mean_baseline_flesch_kincaid_grade", 0.0),
                        summary.get("mean_pipeline_flesch_kincaid_grade", 0.0),
                    ],
                ),
                (
                    "Word count",
                    [
                        summary.get("mean_baseline_word_count", 0.0),
                        summary.get("mean_pipeline_word_count", 0.0),
                    ],
                ),
            ]
        else:
            labels = list(summary)
            metrics = [
                (
                    "Required-fact phrase coverage",
                    [
                        summary[name].get("mean_required_fact_coverage", 0.0)
                        for name in labels
                    ],
                ),
                (
                    "Flesch-Kincaid grade (lower is easier)",
                    [
                        summary[name].get("mean_flesch_kincaid_grade", 0.0)
                        for name in labels
                    ],
                ),
            ]
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
        axes_list = list(axes) if hasattr(axes, "__iter__") else [axes]
        _style_axes(fig, axes_list)
        for axis, (title, values) in zip(axes_list, metrics):
            palette = ["#2e5b4f", "#8ba18d", "#b36a3c", "#668a85"]
            axis.bar(
                labels,
                values,
                color=[palette[index % len(palette)] for index in range(len(values))],
            )
            axis.set_title(title)
            axis.tick_params(axis="x", rotation=24)
        fig.tight_layout()
        return fig, None

    scores = report.get("scores") or {}
    overall = scores.get("overall") or {}
    score_names = [
        key for key in ("accuracy", "precision", "recall", "f1", "cohen_kappa")
        if isinstance(overall.get(key), (int, float))
    ]
    fig, axis = plt.subplots(figsize=(7, 4))
    _style_axes(fig, [axis])
    axis.bar(score_names, [overall[key] for key in score_names], color="#2e5b4f")
    axis.set_ylim(-1, 1)
    axis.set_title("Verifier agreement with labeled cases")
    fig.tight_layout()

    confusion = scores.get("confusion_matrix") or {}
    matrix = confusion.get("rows_actual_columns_predicted") or []
    labels = confusion.get("labels") or []
    if len(matrix) != 2 or len(labels) != 2:
        return fig, None
    matrix_fig, matrix_axis = plt.subplots(figsize=(5, 4))
    matrix_fig.patch.set_facecolor("#f4f2ea")
    matrix_axis.set_facecolor("#ffffff")
    image = matrix_axis.imshow(matrix, cmap="YlGn")
    matrix_axis.set_xticks(range(2), [f"Predicted {label}" for label in labels])
    matrix_axis.set_yticks(range(2), [f"Actual {label}" for label in labels])
    matrix_axis.tick_params(colors="#64736a")
    matrix_axis.set_title("Verifier confusion matrix", color="#1f2d28")
    for row_index, row_values in enumerate(matrix):
        for column_index, value in enumerate(row_values):
            matrix_axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="#1f2d28",
                fontsize=14,
                fontweight="bold",
            )
    matrix_fig.colorbar(image, ax=matrix_axis, fraction=0.046, pad=0.04)
    matrix_fig.tight_layout()
    return fig, matrix_fig


def _apply_cost_estimate(
    report: dict[str, Any],
    input_price: float | None,
    output_price: float | None,
) -> None:
    if input_price is None and output_price is None:
        return
    if input_price is None or output_price is None:
        raise ValueError("Enter both input and output token prices.")
    if input_price < 0 or output_price < 0:
        raise ValueError("Token prices cannot be negative.")
    records = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if {"agent", "duration_seconds"} <= value.keys():
                records.append(value)
                prompt = value.get("prompt_token_count")
                output = value.get("output_token_count")
                if isinstance(prompt, int) and isinstance(output, int):
                    value["estimated_cost_usd"] = round(
                        prompt * input_price / 1_000_000
                        + output * output_price / 1_000_000,
                        8,
                    )
                return
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(report)
    summary = report.get("usage_summary") or {}
    prompt_count = summary.get("prompt_token_count")
    output_count = summary.get("output_token_count")
    if (
        records
        and all(
            isinstance(record.get("prompt_token_count"), int)
            and isinstance(record.get("output_token_count"), int)
            for record in records
        )
        and isinstance(prompt_count, int)
        and isinstance(output_count, int)
    ):
        summary["estimated_cost_usd"] = round(
            prompt_count * input_price / 1_000_000
            + output_count * output_price / 1_000_000,
            6,
        )
        summary["cost_rates_usd_per_million_tokens"] = {
            "input": input_price,
            "output": output_price,
        }
        summary["cost_note"] = (
            "Estimate uses entered rates. Verify model-specific billing and "
            "cached-input pricing with the provider."
        )


async def run_benchmark_suite(
    suite: str,
    case_limit: int | float | None,
    target_grade: int,
    use_rag: bool,
    input_price: int | float | None = None,
    output_price: int | float | None = None,
):
    if case_limit is None:
        limit = 0
    elif float(case_limit).is_integer():
        limit = int(case_limit)
    else:
        raise ValueError("Case limit must be a whole number.")
    if limit < 0:
        raise ValueError("Case limit cannot be negative.")
    if (input_price is None) != (output_price is None):
        raise ValueError("Enter both token prices to estimate cost.")
    report = await run_suite(
        suite,
        limit or None,
        grade=int(target_grade),
        use_rag=use_rag,
    )
    _apply_cost_estimate(
        report,
        float(input_price) if input_price is not None else None,
        float(output_price) if output_price is not None else None,
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORT_DIR / (
        f"{suite}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    )
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if suite == "medaesqa":
        note = (
            "Uses frozen MedAESQA human labels and expert nuggets; labels do not "
            "rate pipeline-generated clinical explanations."
        )
        summary = {
            "verifier": report.get("scores", {}).get("overall", {}),
            "extractor": report.get("extractor_summary", {}),
            "usage": report.get("usage_summary", {}),
        }
    elif suite == "verifier":
        note = "Synthetic verifier controls are engineering checks, not clinical validation."
        summary = report.get("scores", {})
    else:
        note = report.get("note", "Review results; this is not clinical validation.")
        summary = report.get("summary", {})
    metadata = {
        key: value
        for key, value in report.items()
        if key not in {"cases", "extractor_questions", "summary", "scores"}
    }
    case_count = report.get("case_count", len(report.get("cases", [])))
    if suite == "medaesqa":
        case_count = report.get("scores", {}).get("case_count", case_count)
    status = (
        f"Completed {suite} on {case_count} case(s). {note} "
        f"Report saved to {output_path}."
    )
    main_plot, confusion_plot = _benchmark_figures(suite, report)
    return (
        status,
        metadata,
        summary,
        main_plot,
        confusion_plot,
        _case_rows(suite, report),
        report,
        str(output_path),
    )


def create_demo() -> gr.Blocks:
    examples = load_dataset_examples()
    choices = list(examples)
    with gr.Blocks(
        title="FaithfulMed Pipeline Workbench",
    ) as demo:
        gr.HTML(
            '<div class="fm-header"><div class="fm-brand">'
            '<div><h1>FaithfulMed</h1>'
            '<p>Faithful, patient-friendly medical explanations | Google ADK pipeline</p>'
            '</div></div><div class="fm-badges"><span class="fm-badge">'
            'LOCAL WORKBENCH</span><span class="fm-badge">Human review required</span>'
            '</div></div>'
        )
        gr.Markdown(
            "Use synthetic or approved de-identified notes only. Live runs send "
            "the note to Gemini; replaying saved results is local and makes no API calls."
        )
        with gr.Tabs():
            with gr.Tab("Live pipeline"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, min_width=350):
                        gr.Markdown("### Input report")
                        example_choice = gr.Dropdown(
                            choices=choices,
                            value=None,
                            label="Optional local MTSamples example",
                            interactive=bool(choices),
                        )
                        load_example = gr.Button(
                            "Load selected example",
                            interactive=bool(choices),
                        )
                        source = gr.Textbox(
                            label="Paste or review source note",
                            value=SYNTHETIC_SOURCE,
                            lines=11,
                        )
                        protected = gr.Textbox(
                            label="Optional critical facts (exact source quote, one per line)",
                            lines=3,
                        )
                        target = gr.Slider(
                            1,
                            12,
                            value=8,
                            step=1,
                            label="Target reading grade",
                        )
                        use_rag = gr.Checkbox(
                            label="Use local MedlinePlus retrieval in Simplifier",
                            value=False,
                        )
                        run_full = gr.Button("Run full pipeline", variant="primary")
                        with gr.Accordion("Step-by-step pipeline controls", open=False):
                            stage = gr.Dropdown(
                                choices=list(STAGES),
                                value="Extractor",
                                label="Next stage",
                            )
                            with gr.Row():
                                run_selected = gr.Button("Run selected stage")
                                run_next = gr.Button("Run next stage")
                                reset = gr.Button("Reset run")
                        state = gr.State({})
                    with gr.Column(scale=4, min_width=520):
                        status = gr.Markdown("Ready. Start with a synthetic note or load a local example.")
                        cards = gr.HTML(
                            '<div class="fm-cards"></div>',
                            label="Run summary",
                        )
                        flow = gr.HTML(
                            _flow_html({}),
                            label="Pipeline stages",
                        )
                        final_text = gr.Textbox(
                            label="Final patient-friendly explanation",
                            lines=9,
                            interactive=False,
                        )
                        with gr.Accordion("Per-agent reasoning trace", open=True):
                            trace = gr.Dataframe(
                                headers=[
                                    "Stage",
                                    "Status",
                                    "Details",
                                    "Model seconds",
                                    "Calls",
                                    "Input tokens",
                                    "Output tokens",
                                ],
                                interactive=False,
                                label="Pipeline stage measurements",
                            )
                        with gr.Accordion("Evidence and review findings", open=False):
                            gr.Markdown(
                                "Extractor quotes are checked against the source. "
                                "They are not independent clinician judgments for every sentence."
                            )
                            evidence = gr.Dataframe(
                                headers=["Fact type", "Extracted fact", "Source quote", "Quote check"],
                                interactive=False,
                                label="Source-quoted extracted facts",
                                wrap=True,
                            )
                            findings = gr.Dataframe(
                                headers=[
                                    "Verifier check",
                                    "Severity",
                                    "Finding",
                                    "Source evidence",
                                    "Explanation evidence",
                                ],
                                interactive=False,
                                label="Verifier findings",
                                wrap=True,
                            )
                        with gr.Accordion("Full pipeline state", open=False):
                            full_state = gr.JSON(label="Pipeline state and measurements")

                live_outputs = [
                    state,
                    status,
                    final_text,
                    cards,
                    flow,
                    trace,
                    evidence,
                    findings,
                    full_state,
                ]
                load_example.click(
                    fn=lambda selection: load_selected_dataset_case(selection, examples),
                    inputs=[example_choice],
                    outputs=[source],
                )
                run_full.click(
                    fn=run_full_ui_workflow,
                    inputs=[source, protected, target, use_rag],
                    outputs=live_outputs,
                )
                run_selected.click(
                    fn=run_ui_stage,
                    inputs=[source, protected, target, use_rag, state, stage],
                    outputs=live_outputs,
                )
                run_next.click(
                    fn=run_next_ui_stage,
                    inputs=[source, protected, target, use_rag, state],
                    outputs=live_outputs,
                )
                reset.click(
                    fn=lambda: (
                        {},
                        "Ready. Start with a synthetic note or load a local example.",
                        "",
                        '<div class="fm-cards"></div>',
                        _flow_html({}),
                        [],
                        [],
                        [],
                        {},
                    ),
                    outputs=live_outputs,
                )

            with gr.Tab("Replay recorded run"):
                gr.Markdown(
                    "Load a saved `pipeline_outputs*.jsonl` or `pipeline_results*.csv` "
                    "file. Replay is local; it does not call Gemini."
                )
                with gr.Row():
                    replay_file = gr.File(
                        label="Saved pipeline results",
                        file_types=[".jsonl", ".csv"],
                        type="filepath",
                    )
                    load_replay = gr.Button("Load replay file", variant="primary")
                replay_state = gr.State([])
                replay_status = gr.Markdown("No recorded results loaded.")
                replay_case = gr.Dropdown(label="Recorded case", choices=[])
                replay_button = gr.Button("Replay selected case")
                replay_cards = gr.HTML()
                replay_flow = gr.HTML()
                replay_text = gr.Textbox(
                    label="Recorded patient-friendly explanation",
                    lines=9,
                    interactive=False,
                )
                replay_trace = gr.Dataframe(
                    headers=[
                        "Stage",
                        "Status",
                        "Details",
                        "Model seconds",
                        "Calls",
                        "Input tokens",
                        "Output tokens",
                    ],
                    interactive=False,
                    label="Recorded stage trace",
                )
                replay_evidence = gr.Dataframe(
                    headers=["Fact type", "Extracted fact", "Source quote", "Quote check"],
                    interactive=False,
                    label="Recorded source facts",
                    wrap=True,
                )
                replay_findings = gr.Dataframe(
                    headers=[
                        "Verifier check",
                        "Severity",
                        "Finding",
                        "Source evidence",
                        "Explanation evidence",
                    ],
                    interactive=False,
                    label="Recorded verifier findings",
                    wrap=True,
                )
                replay_raw = gr.JSON(label="Recorded run metadata")
                load_replay.click(
                    fn=load_replay_file,
                    inputs=[replay_file],
                    outputs=[replay_case, replay_state, replay_status],
                )
                replay_button.click(
                    fn=render_replay,
                    inputs=[replay_case, replay_state],
                    outputs=[
                        replay_status,
                        replay_cards,
                        replay_flow,
                        replay_trace,
                        replay_evidence,
                        replay_findings,
                        replay_text,
                        replay_raw,
                    ],
                )

            with gr.Tab("Benchmarks"):
                gr.Markdown(
                    "Pipeline evaluation runs against the paired MTSamples baseline, "
                    "the frozen MedAESQA human-label subset, synthetic Verifier controls, "
                    "or pipeline ablations. Benchmarks make live Gemini calls. "
                    "A case limit of 0 runs the full suite; begin with 1-3 cases."
                )
                gr.Markdown(
                    "The MedAESQA labels judge machine answers against expert answers; "
                    "they are not clinician ratings of FaithfulMed-generated notes. "
                    "MTSamples fact coverage is a phrase-match proxy, not a human "
                    "faithfulness score."
                )
                with gr.Row():
                    benchmark_suite = gr.Dropdown(
                        choices=list(SUITES),
                        value="pipeline",
                        label="Evaluation suite",
                    )
                    benchmark_limit = gr.Number(
                        value=1,
                        minimum=0,
                        precision=0,
                        label="Case limit (0 = all)",
                    )
                    benchmark_grade = gr.Slider(
                        1,
                        12,
                        value=8,
                        step=1,
                        label="Target grade",
                    )
                    benchmark_rag = gr.Checkbox(
                        label="Use MedlinePlus retrieval",
                        value=False,
                    )
                with gr.Row():
                    input_price = gr.Number(
                        value=None,
                        minimum=0,
                        label="Input price (USD / 1M tokens, optional)",
                    )
                    output_price = gr.Number(
                        value=None,
                        minimum=0,
                        label="Output price (USD / 1M tokens, optional)",
                    )
                benchmark_run = gr.Button("Run evaluation", variant="primary")
                benchmark_status = gr.Markdown("No evaluation run in this session.")
                benchmark_metadata = gr.JSON(label="Benchmark metadata")
                benchmark_summary = gr.JSON(label="Scorecard and paired comparison")
                benchmark_plot = gr.Plot(label="Metrics and comparisons")
                confusion_plot = gr.Plot(label="Verifier confusion matrix")
                benchmark_cases = gr.Dataframe(
                    headers=BENCHMARK_HEADERS,
                    interactive=False,
                    label="Per-case results",
                    wrap=True,
                )
                report_file = gr.File(label="Download JSON report")
                with gr.Accordion("Full benchmark report", open=False):
                    full_report = gr.JSON()
                benchmark_run.click(
                    fn=run_benchmark_suite,
                    inputs=[
                        benchmark_suite,
                        benchmark_limit,
                        benchmark_grade,
                        benchmark_rag,
                        input_price,
                        output_price,
                    ],
                    outputs=[
                        benchmark_status,
                        benchmark_metadata,
                        benchmark_summary,
                        benchmark_plot,
                        confusion_plot,
                        benchmark_cases,
                        full_report,
                        report_file,
                    ],
                )
    return demo


if __name__ == "__main__":
    create_demo().launch(
        server_name="127.0.0.1",
        inbrowser=True,
        show_error=True,
        theme=APP_THEME,
        css=CUSTOM_CSS,
    )
