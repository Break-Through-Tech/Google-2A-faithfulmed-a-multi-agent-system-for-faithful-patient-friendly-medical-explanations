"""Pipeline-backed evaluation suites for the FaithfulMed workbench."""

from __future__ import annotations

import csv
import hashlib
import io
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from agents.benchmark_metrics import (
    score_binary_cases,
    score_nugget_extraction,
    score_text,
)
from agents.medaesqa_eval import (
    MEDAESQA_EVAL_VERSION,
    MEDAESQA_PATH,
    load_frozen_medaesqa,
    select_balanced_answers,
)
from pipeline.pipeline import run_pipeline, run_pipeline_stage
from pipeline.verifier import make_verifier_input


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "reports" / "pipeline_benchmarks"
MTSAMPLES_PATH = DATA_DIR / "mtsamples_baseline_outputs.csv"
BENCHMARK_VERSION = "pipeline-evaluation-v1"
SUITES = ("pipeline", "medaesqa", "verifier", "ablations")
ABLATION_VARIANTS = (
    "dataset_baseline",
    "full_pipeline",
    "without_extractor",
    "without_readability",
    "without_refiner",
    "without_verifier",
    "without_retrieval",
)


def _git_value(*args: str) -> str | None:
    result = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _base_report(
    suite: str,
    *,
    limit: int | None,
    grade: int,
    use_rag: bool,
) -> dict[str, Any]:
    return {
        "suite": suite,
        "benchmark_version": BENCHMARK_VERSION,
        "model": "Gemini via Google ADK pipeline",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": _git_value("branch", "--show-current"),
        "git_commit": _git_value("rev-parse", "HEAD"),
        "python_version": platform.python_version(),
        "case_limit": limit or 0,
        "target_grade": grade,
        "use_retrieval": use_rag,
        "clinical_validation": False,
    }


def _load_mtsamples(
    path: Path = MTSAMPLES_PATH,
) -> tuple[list[dict[str, str]], str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"MTSamples dataset not found at {path}. See data/README.md."
        )
    raw = path.read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    required = {"sample_name", "transcription", "simplified_transcription"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    records = [
        row
        for row in reader
        if (row.get("transcription") or "").strip()
        and (row.get("simplified_transcription") or "").strip()
    ]
    return records, fingerprint


def _required_fact_phrases(atoms: list[dict[str, Any]]) -> list[list[str]]:
    phrases: list[list[str]] = []
    for atom in atoms:
        text = atom.get("text") or atom.get("concept")
        quote = atom.get("source_quote")
        candidates = [
            value.strip()
            for value in (text, quote)
            if isinstance(value, str) and value.strip()
        ]
        if candidates:
            phrases.append(list(dict.fromkeys(candidates)))
    return phrases


def _usage_totals(records: list[dict[str, Any]]) -> dict[str, Any]:
    def total(field: str) -> int | None:
        values = [
            record[field]
            for record in records
            if isinstance(record.get(field), int)
        ]
        return sum(values) if values else None

    durations = [
        record["duration_seconds"]
        for record in records
        if isinstance(record.get("duration_seconds"), (int, float))
    ]
    return {
        "model_call_count": len(records),
        "prompt_token_count": total("prompt_token_count"),
        "output_token_count": total("output_token_count"),
        "total_token_count": total("total_token_count"),
        "calls_missing_total_token_count": sum(
            record.get("total_token_count") is None for record in records
        ),
        "summed_model_call_duration_seconds": round(sum(durations), 3),
        "estimated_cost_usd": None,
        "cost_note": (
            "The API does not return billing cost. Enter model-specific provider "
            "rates in the UI for an estimate."
        ),
    }


def _collect_usage(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        if {"agent", "duration_seconds"} <= value.keys():
            return [value]
        return [
            record
            for child in value.values()
            for record in _collect_usage(child)
        ]
    if isinstance(value, list):
        return [record for child in value for record in _collect_usage(child)]
    return []


async def _run_pipeline_suite(
    limit: int | None,
    grade: int,
    use_rag: bool,
) -> dict[str, Any]:
    rows, fingerprint = _load_mtsamples()
    selected = rows[:limit]
    outcomes = []
    for index, row in enumerate(selected):
        result = await run_pipeline(
            row["transcription"],
            grade=grade,
            use_rag=use_rag,
            verbose=False,
        )
        atoms = result.get("atoms") or []
        facts = _required_fact_phrases(atoms)
        baseline = score_text(row["simplified_transcription"], facts, grade)
        candidate = score_text(result["final_text"], facts, grade)
        outcomes.append({
            "case_id": f"mts-{index + 1:03d}",
            "sample_name": row.get("sample_name", ""),
            "status": "success",
            "baseline": baseline,
            "pipeline_final": candidate,
            "paired_delta": {
                "required_fact_coverage": (
                    candidate["required_fact_coverage"]
                    - baseline["required_fact_coverage"]
                ),
                "flesch_kincaid_grade": (
                    candidate["readability"]["flesch_kincaid_grade"]
                    - baseline["readability"]["flesch_kincaid_grade"]
                ),
                "word_count": (
                    candidate["readability"]["word_count"]
                    - baseline["readability"]["word_count"]
                ),
            },
            "pipeline_duration_seconds": result["duration_seconds"],
            "model_usage": result.get("model_usage", []),
            "verifier_pass": (
                (result.get("final_verdict") or {}).get("overall_pass")
            ),
            "refine_rounds": result.get("refine_rounds", 0),
        })

    report = _base_report(
        "pipeline",
        limit=limit,
        grade=grade,
        use_rag=use_rag,
    )
    report.update({
        "benchmark_set": "mtsamples-paired-baseline-v1",
        "source_dataset": "MTSamples local paired simplification set",
        "source_dataset_path": str(MTSAMPLES_PATH.relative_to(PROJECT_ROOT)),
        "source_dataset_sha256": fingerprint,
        "case_count": len(outcomes),
        "cases": outcomes,
        "summary": {
            "mean_baseline_required_fact_coverage": _mean(
                outcomes, "baseline", "required_fact_coverage"
            ),
            "mean_pipeline_required_fact_coverage": _mean(
                outcomes, "pipeline_final", "required_fact_coverage"
            ),
            "mean_baseline_flesch_kincaid_grade": _mean(
                outcomes, "baseline", "readability", "flesch_kincaid_grade"
            ),
            "mean_pipeline_flesch_kincaid_grade": _mean(
                outcomes, "pipeline_final", "readability", "flesch_kincaid_grade"
            ),
            "mean_baseline_word_count": _mean(
                outcomes, "baseline", "readability", "word_count"
            ),
            "mean_pipeline_word_count": _mean(
                outcomes, "pipeline_final", "readability", "word_count"
            ),
            "pipeline_verifier_pass_rate": _rate(outcomes, "verifier_pass"),
            "mean_refine_rounds": _mean(outcomes, "refine_rounds"),
        },
        "usage_summary": _usage_totals(_collect_usage(outcomes)),
        "note": (
            "Each pipeline output is paired with the local single-prompt "
            "simplified_transcription for the same source note. Fact coverage "
            "uses the pipeline Extractor's source-quoted atoms as a heuristic; "
            "it is not a human faithfulness judgment."
        ),
    })
    return report


async def _run_medaesqa_suite(
    limit: int | None,
    grade: int,
    use_rag: bool,
) -> dict[str, Any]:
    questions, answers, fingerprint = load_frozen_medaesqa(MEDAESQA_PATH)
    selected_answers = select_balanced_answers(answers, limit)
    selected_ids = {answer["question_id"] for answer in selected_answers}
    selected_questions = [
        question for question in questions
        if question["question_id"] in selected_ids
    ]

    extractor_results = []
    usage_records: list[dict[str, Any]] = []
    for question in selected_questions:
        started = perf_counter()
        state = await run_pipeline_stage(
            "Extractor",
            question["expert_answer"],
            grade=grade,
            use_rag=use_rag,
        )
        duration = round(perf_counter() - started, 3)
        usage = state.get("model_usage", [])
        usage_records.extend(usage)
        extractor_results.append({
            "case_id": f"q{question['question_id']}-expert-nuggets",
            "question_id": question["question_id"],
            "metrics": score_nugget_extraction(
                question["gold_nuggets"],
                state.get("atoms", []),
            ),
            "duration_seconds": duration,
            "model_usage": usage,
        })

    verifier_results = []
    for answer in selected_answers:
        started = perf_counter()
        state = await run_pipeline_stage(
            "Verifier",
            answer["expert_answer"],
            state={
                "simplified_text": answer["answer"],
                "clinical_atoms": [],
                "verifier_input": make_verifier_input(
                    answer["expert_answer"],
                    answer["answer"],
                    clinical_atoms=[],
                    target_grade_level=grade,
                ),
            },
            grade=grade,
            use_rag=use_rag,
        )
        duration = round(perf_counter() - started, 3)
        usage = state.get("model_usage", [])
        usage_records.extend(usage)
        feedback = state["verifier_feedback"]
        faithfulness = feedback["faithfulness"]
        verifier_results.append({
            "case_id": answer["case_id"],
            "question_id": answer["question_id"],
            "candidate_model_id": answer["model_id"],
            "category": "faithfulness",
            "expected_issue": answer["expected_issue"],
            "detected_issue": (
                not faithfulness["passed"] or bool(faithfulness["issues"])
            ),
            "duration_seconds": duration,
            "model_usage": usage,
        })

    report = _base_report(
        "medaesqa",
        limit=limit,
        grade=grade,
        use_rag=use_rag,
    )
    report.update({
        "benchmark_set": MEDAESQA_EVAL_VERSION,
        "source_dataset": "MedAESQA",
        "source_dataset_sha256": fingerprint,
        "human_label_definition": (
            "The labels judge whether each MedAESQA machine answer is accurate. "
            "The pipeline Verifier compares it with the expert-curated answer; "
            "this does not rate FaithfulMed-generated clinical-note explanations."
        ),
        "frozen_question_ids": [question["question_id"] for question in questions],
        "selected_question_ids": sorted(selected_ids),
        "selected_verifier_case_ids": [answer["case_id"] for answer in selected_answers],
        "human_label_distribution": {
            "accurate_yes": sum(not answer["expected_issue"] for answer in answers),
            "inaccurate_no": sum(answer["expected_issue"] for answer in answers),
        },
        "extractor_questions": extractor_results,
        "extractor_summary": {
            "question_count": len(extractor_results),
            "mean_exact_match_precision": _mean(
                extractor_results, "metrics", "exact_match_precision"
            ),
            "mean_exact_match_recall": _mean(
                extractor_results, "metrics", "exact_match_recall"
            ),
            "mean_exact_match_f1": _mean(
                extractor_results, "metrics", "exact_match_f1"
            ),
        },
        "cases": verifier_results,
        "scores": score_binary_cases(verifier_results),
        "usage_summary": _usage_totals(usage_records),
        "note": (
            "Extractor metrics use exact nugget matching. Verifier metrics use "
            "the frozen human answer-accuracy labels and are not clinical validation."
        ),
    })
    return report


async def _run_verifier_controls(
    limit: int | None,
    grade: int,
    use_rag: bool,
) -> dict[str, Any]:
    from agents.benchmark_cases import VERIFIER_BENCHMARK_CASES

    cases = VERIFIER_BENCHMARK_CASES[:limit]
    outcomes = []
    usage_records = []
    for case in cases:
        state = await run_pipeline_stage(
            "Verifier",
            case["source_text"],
            state={
                "simplified_text": case["candidate_text"],
                "clinical_atoms": [],
                "verifier_input": make_verifier_input(
                    case["source_text"],
                    case["candidate_text"],
                    clinical_atoms=[],
                    target_grade_level=grade,
                ),
            },
            grade=grade,
            use_rag=use_rag,
        )
        feedback = state["verifier_feedback"]
        check = feedback[case["category"]]
        usage = state.get("model_usage", [])
        usage_records.extend(usage)
        outcomes.append({
            "case_id": case["case_id"],
            "category": case["category"],
            "expected_issue": case["expected_issue"],
            "detected_issue": not check["passed"] or bool(check["issues"]),
            "duration_seconds": sum(
                item["duration_seconds"]
                for item in usage
                if isinstance(item.get("duration_seconds"), (int, float))
            ),
            "model_usage": usage,
        })

    report = _base_report(
        "verifier",
        limit=limit,
        grade=grade,
        use_rag=use_rag,
    )
    report.update({
        "benchmark_set": "synthetic-verifier-controls-v1",
        "cases": outcomes,
        "scores": score_binary_cases(outcomes),
        "usage_summary": _usage_totals(usage_records),
        "note": (
            "Synthetic positive and negative controls are engineering checks, "
            "not a substitute for human-labeled clinical evaluation."
        ),
    })
    return report


async def _run_ablations(
    limit: int | None,
    grade: int,
    use_rag: bool,
) -> dict[str, Any]:
    rows, fingerprint = _load_mtsamples()
    selected = rows[:limit]
    variants = {
        "without_extractor": {"use_extractor": False},
        "without_readability": {"use_readability": False},
        "without_refiner": {"use_refine_loop": False},
        "without_verifier": {
            "use_refine_loop": False,
            "final_check": False,
        },
        "without_retrieval": {},
    }
    results = []
    usage_records = []
    for index, row in enumerate(selected):
        full = await run_pipeline(
            row["transcription"],
            grade=grade,
            use_rag=use_rag,
            verbose=False,
        )
        facts = _required_fact_phrases(full.get("atoms") or [])
        per_variant: dict[str, Any] = {}
        candidate_outputs = {
            "dataset_baseline": row["simplified_transcription"],
            "full_pipeline": full["final_text"],
        }
        for name, options in variants.items():
            if name == "without_retrieval":
                result = await run_pipeline(
                    row["transcription"],
                    grade=grade,
                    use_rag=False,
                    verbose=False,
                )
            else:
                result = await run_pipeline(
                    row["transcription"],
                    grade=grade,
                    use_rag=use_rag,
                    verbose=False,
                    **options,
                )
            candidate_outputs[name] = result["final_text"]
            usage_records.extend(result.get("model_usage", []))
            per_variant[name] = {
                "duration_seconds": result["duration_seconds"],
                "model_usage": result.get("model_usage", []),
                "refine_rounds": result.get("refine_rounds", 0),
                "verifier_pass": (
                    (result.get("final_verdict") or {}).get("overall_pass")
                ),
            }

        per_variant["full_pipeline"] = {
            "duration_seconds": full["duration_seconds"],
            "model_usage": full.get("model_usage", []),
            "refine_rounds": full.get("refine_rounds", 0),
            "verifier_pass": (
                (full.get("final_verdict") or {}).get("overall_pass")
            ),
        }
        usage_records.extend(full.get("model_usage", []))
        for name in ABLATION_VARIANTS:
            per_variant.setdefault(name, {})
            per_variant[name]["metrics"] = score_text(
                candidate_outputs[name],
                facts,
                grade,
            )
        baseline_coverage = per_variant["dataset_baseline"]["metrics"][
            "required_fact_coverage"
        ]
        for result in per_variant.values():
            result["required_fact_coverage_change_vs_baseline"] = (
                result["metrics"]["required_fact_coverage"] - baseline_coverage
            )
        results.append({
            "case_id": f"mts-{index + 1:03d}",
            "sample_name": row.get("sample_name", ""),
            "variants": per_variant,
        })

    report = _base_report(
        "ablations",
        limit=limit,
        grade=grade,
        use_rag=use_rag,
    )
    report.update({
        "benchmark_set": "mtsamples-pipeline-ablations-v1",
        "source_dataset": "MTSamples local paired simplification set",
        "source_dataset_sha256": fingerprint,
        "cases": results,
        "ablation_variants": list(ABLATION_VARIANTS),
        "summary": {
            variant: {
                "mean_required_fact_coverage": _mean(
                    results, "variants", variant, "metrics", "required_fact_coverage"
                ),
                "mean_flesch_kincaid_grade": _mean(
                    results,
                    "variants",
                    variant,
                    "metrics",
                    "readability",
                    "flesch_kincaid_grade",
                ),
                "mean_word_count": _mean(
                    results, "variants", variant, "metrics", "readability", "word_count"
                ),
                "mean_duration_seconds": _mean(
                    results, "variants", variant, "duration_seconds"
                ),
            }
            for variant in ABLATION_VARIANTS
        },
        "usage_summary": _usage_totals(usage_records),
        "note": (
            "Ablations use the Extractor facts from each full-pipeline run as "
            "heuristic coverage targets. The dataset baseline is paired by note. "
            "The pipeline always includes a Simplifier; no without-Simplifier "
            "variant is reported. These scores are not human faithfulness judgments."
        ),
    })
    return report


def _mean(results: list[dict[str, Any]], *path: str) -> float:
    values = []
    for result in results:
        value: Any = result
        for key in path:
            if not isinstance(value, dict) or key not in value:
                value = None
                break
            value = value[key]
        if isinstance(value, (int, float)):
            values.append(float(value))
    return sum(values) / len(values) if values else 0.0


def _rate(results: list[dict[str, Any]], key: str) -> float | None:
    values = [result[key] for result in results if isinstance(result.get(key), bool)]
    return sum(values) / len(values) if values else None


async def run_suite(
    suite: str,
    limit: int | None = None,
    *,
    grade: int = 8,
    use_rag: bool = False,
) -> dict[str, Any]:
    """Run one pipeline evaluation suite; zero/None means all available cases."""
    if suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}; choose from {SUITES}.")
    if limit is not None and limit < 0:
        raise ValueError("Case limit must be zero (all cases) or a positive integer.")
    if not 1 <= grade <= 12:
        raise ValueError("Target grade must be between 1 and 12.")
    selected_limit = limit or None
    started = perf_counter()
    if suite == "pipeline":
        report = await _run_pipeline_suite(selected_limit, grade, use_rag)
    elif suite == "medaesqa":
        report = await _run_medaesqa_suite(selected_limit, grade, use_rag)
    elif suite == "verifier":
        report = await _run_verifier_controls(selected_limit, grade, use_rag)
    else:
        report = await _run_ablations(selected_limit, grade, use_rag)
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["elapsed_seconds"] = round(perf_counter() - started, 3)
    return report
