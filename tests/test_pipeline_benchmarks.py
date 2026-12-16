import asyncio
import unittest
from unittest.mock import patch

from pipeline.benchmarks import _run_ablations, _run_pipeline_suite, run_suite


ROWS = [{
    "sample_name": "Synthetic test case",
    "transcription": "The patient has a cough for three days.",
    "simplified_transcription": "You have a cough for three days.",
}]
ATOM = {
    "text": "cough for three days",
    "type": "symptom",
    "source_quote": "a cough for three days",
}


class PipelineBenchmarkTests(unittest.TestCase):
    def test_medaesqa_suite_routes_extraction_and_verification_stages(self):
        question = {
            "question_id": "116",
            "expert_answer": "The patient has a dry cough.",
            "gold_nuggets": ["dry cough"],
        }
        answer = {
            "case_id": "q116-M1",
            "question_id": "116",
            "expert_answer": question["expert_answer"],
            "answer": "The patient has no cough.",
            "model_id": "M1",
            "expected_issue": True,
        }

        async def fake_run_stage(stage, note, state=None, **kwargs):
            self.assertEqual(note, question["expert_answer"])
            self.assertFalse(kwargs["use_rag"])
            if stage == "Extractor":
                self.assertIsNone(state)
                return {"atoms": [{"text": "dry cough"}], "model_usage": []}
            if state is None:
                self.fail("Verifier stage should receive its source/candidate state.")
            self.assertEqual(state["simplified_text"], answer["answer"])
            return {
                "verifier_feedback": {
                    "faithfulness": {
                        "passed": False,
                        "issues": [{"description": "Contradicts the expert answer."}],
                    }
                },
                "model_usage": [],
            }

        with (
            patch(
                "pipeline.benchmarks.load_frozen_medaesqa",
                return_value=([question], [answer], "fixture-hash"),
            ),
            patch(
                "pipeline.benchmarks.select_balanced_answers",
                return_value=[answer],
            ),
            patch("pipeline.benchmarks.run_pipeline_stage", side_effect=fake_run_stage),
        ):
            report = asyncio.run(run_suite("medaesqa", 1))

        self.assertEqual(report["extractor_summary"]["mean_exact_match_recall"], 1.0)
        self.assertEqual(report["scores"]["overall"]["true_positive"], 1)
        self.assertEqual(report["selected_question_ids"], ["116"])

    def test_verifier_suite_builds_confusion_matrix_without_model_calls(self):
        cases = [{
            "case_id": "positive-control",
            "category": "faithfulness",
            "expected_issue": True,
            "source_text": "The patient denies chest pain.",
            "candidate_text": "The patient has chest pain.",
        }]

        async def fake_run_stage(stage, note, state=None, **kwargs):
            self.assertEqual(stage, "Verifier")
            self.assertEqual(note, cases[0]["source_text"])
            if state is None:
                self.fail("Verifier stage should receive its candidate state.")
            self.assertEqual(state["simplified_text"], cases[0]["candidate_text"])
            self.assertEqual(kwargs["grade"], 8)
            return {
                "verifier_feedback": {
                    "faithfulness": {
                        "passed": False,
                        "issues": [{"description": "The negation changed."}],
                    }
                },
                "model_usage": [],
            }

        with (
            patch(
                "agents.benchmark_cases.VERIFIER_BENCHMARK_CASES",
                cases,
            ),
            patch("pipeline.benchmarks.run_pipeline_stage", side_effect=fake_run_stage),
        ):
            report = asyncio.run(run_suite("verifier", 1))

        self.assertEqual(report["scores"]["overall"]["true_positive"], 1)
        self.assertEqual(
            report["scores"]["confusion_matrix"]["rows_actual_columns_predicted"],
            [[1, 0], [0, 0]],
        )

    def test_pairs_pipeline_with_same_note_baseline_and_metadata(self):
        async def fake_run_pipeline(note, **kwargs):
            self.assertEqual(note, ROWS[0]["transcription"])
            self.assertFalse(kwargs["verbose"])
            return {
                "final_text": "You have a cough for three days.",
                "atoms": [ATOM],
                "duration_seconds": 2.0,
                "model_usage": [{
                    "agent": "simplifier_agent",
                    "duration_seconds": 1.0,
                    "prompt_token_count": 120,
                    "output_token_count": 30,
                    "total_token_count": 150,
                }],
                "final_verdict": {"overall_pass": True},
                "refine_rounds": 0,
            }

        with (
            patch("pipeline.benchmarks._load_mtsamples", return_value=(ROWS, "abc123")),
            patch("pipeline.benchmarks.run_pipeline", side_effect=fake_run_pipeline),
        ):
            report = asyncio.run(_run_pipeline_suite(1, 8, False))

        self.assertEqual(report["case_count"], 1)
        case = report["cases"][0]
        self.assertEqual(case["case_id"], "mts-001")
        self.assertEqual(case["baseline"]["required_fact_coverage"], 1.0)
        self.assertEqual(case["pipeline_final"]["required_fact_coverage"], 1.0)
        self.assertEqual(report["usage_summary"]["total_token_count"], 150)
        self.assertEqual(report["source_dataset_sha256"], "abc123")

    def test_ablation_report_has_paired_variants_and_readability_metrics(self):
        calls = []

        async def fake_run_pipeline(note, **kwargs):
            self.assertEqual(note, ROWS[0]["transcription"])
            calls.append(kwargs)
            return {
                "final_text": (
                    "You have a cough for three days."
                    if kwargs.get("use_extractor", True)
                    else "Cough."
                ),
                "atoms": [ATOM],
                "duration_seconds": 1.0,
                "model_usage": [],
                "final_verdict": {"overall_pass": True},
                "refine_rounds": 0,
            }

        with (
            patch("pipeline.benchmarks._load_mtsamples", return_value=(ROWS, "abc123")),
            patch("pipeline.benchmarks.run_pipeline", side_effect=fake_run_pipeline),
        ):
            report = asyncio.run(_run_ablations(1, 8, False))

        variants = report["cases"][0]["variants"]
        self.assertEqual(set(variants), {
            "dataset_baseline",
            "full_pipeline",
            "without_extractor",
            "without_readability",
            "without_refiner",
            "without_verifier",
            "without_retrieval",
        })
        self.assertEqual(len(calls), 6)
        self.assertIn("mean_flesch_kincaid_grade", report["summary"]["full_pipeline"])
        self.assertIn("not human faithfulness judgments", report["note"])


if __name__ == "__main__":
    unittest.main()
