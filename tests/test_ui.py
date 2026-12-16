import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gradio as gr

from pipeline.ui import (
    create_demo,
    load_replay_file,
    render_replay,
    run_benchmark_suite,
    run_full_ui_workflow,
    run_next_ui_stage,
    run_ui_stage,
)


SOURCE = "The patient reports a cough. No fever is reported."


class PipelineUserInterfaceTests(unittest.TestCase):
    def test_requires_protected_facts_to_be_source_quotes(self):
        with self.assertRaisesRegex(ValueError, "exact quote"):
            asyncio.run(run_full_ui_workflow(
                SOURCE,
                "The patient has pneumonia.",
                8,
                False,
            ))

    def test_full_workflow_calls_the_pipeline_api_and_builds_review_views(self):
        usage = [{
            "agent": "extractor_agent",
            "duration_seconds": 0.4,
            "prompt_token_count": 100,
            "output_token_count": 20,
            "total_token_count": 120,
        }]
        pipeline_state = {
            "clinical_atoms": [{
                "text": "No fever is reported",
                "type": "negative_finding",
                "source_quote": "No fever is reported",
            }],
            "final_text": "The patient has a cough. No fever is reported.",
            "final_verifier_feedback": {
                "overall_pass": True,
                "unsupported_additions": {"passed": True, "issues": []},
                "faithfulness": {"passed": True, "issues": []},
            },
            "refiner_history": [],
            "verifier_history": [],
        }
        result = {
            "state": pipeline_state,
            "final_text": pipeline_state["final_text"],
            "final_verdict": pipeline_state["final_verifier_feedback"],
            "duration_seconds": 1.2,
            "model_usage": usage,
            "refiner_history": [],
            "verifier_history": [],
        }

        with patch("pipeline.ui.run_pipeline", return_value=result) as run:
            outputs = asyncio.run(run_full_ui_workflow(
                SOURCE,
                "No fever is reported",
                8,
                False,
                progress=gr.Progress(track_tqdm=False),
            ))

        run_args = run.await_args
        self.assertIsNotNone(run_args)
        if run_args is None:
            self.fail("Pipeline should be called for a valid source note.")
        self.assertEqual(run_args.args[0], SOURCE)
        self.assertEqual(run_args.kwargs["protected_facts"], ["No fever is reported"])
        self.assertEqual(outputs[2], pipeline_state["final_text"])
        self.assertIn("human review is still required", outputs[1])
        self.assertIn("No fever is reported", outputs[6][0][2])
        self.assertEqual(len(outputs), 9)

    def test_step_controls_enforce_pipeline_order(self):
        with self.assertRaisesRegex(ValueError, "Run Extractor next"):
            asyncio.run(run_ui_stage(
                SOURCE,
                "",
                8,
                False,
                {},
                "Verifier",
            ))

        starting_state = {"model_usage": [], "user_protected_facts": []}
        after_extractor = {
            **starting_state,
            "extractor_output": {"atoms": []},
            "clinical_atoms": [],
            "model_usage": [],
        }
        with patch(
            "pipeline.ui.run_pipeline_stage",
            return_value=after_extractor,
        ) as run_stage:
            result = asyncio.run(run_next_ui_stage(
                SOURCE,
                "",
                8,
                False,
                starting_state,
            ))

        stage_args = run_stage.await_args
        self.assertIsNotNone(stage_args)
        if stage_args is None:
            self.fail("Pipeline stage should run when controls are in order.")
        self.assertEqual(stage_args.args[0], "Extractor")
        self.assertEqual(result[0]["next_stage"], "Simplifier")

    def test_step_controls_complete_refiner_loop_in_order(self):
        calls = []

        async def fake_run_stage(stage, note, state=None, **kwargs):
            calls.append(stage)
            updated = dict(state or {})
            if stage == "Extractor":
                updated["extractor_output"] = {"atoms": []}
            elif stage == "Simplifier":
                updated["simplified_output"] = {"text": "The patient has a cough."}
                updated["simplified_text"] = "The patient has a cough."
            elif stage == "Readability":
                updated["readability_draft"] = "The patient has a cough."
            elif stage == "Verifier":
                attempt = updated.get("verifier_attempts", 0) + 1
                updated["verifier_attempts"] = attempt
                overall_pass = attempt > 1
                updated["verifier_feedback"] = {"overall_pass": overall_pass}
                updated.setdefault("verifier_history", []).append({
                    "agent": "loop_verifier",
                    "pass": attempt,
                    "overall_pass": overall_pass,
                    "feedback": {},
                })
            elif stage == "Refiner":
                updated["refine_rounds"] = updated.get("refine_rounds", 0) + 1
                updated["refiner_history"] = [{"pass": updated["refine_rounds"]}]
            elif stage == "Final Verifier":
                updated["final_verifier_feedback"] = {"overall_pass": True}
                updated.setdefault("verifier_history", []).append({
                    "agent": "final_verifier",
                    "pass": 1,
                    "overall_pass": True,
                    "feedback": {},
                })
            return updated

        async def exercise_all_stages():
            state = None
            expected_next = [
                "Simplifier",
                "Readability",
                "Verifier",
                "Refiner",
                "Verifier",
                "Final Verifier",
                None,
            ]
            for next_stage in expected_next:
                outputs = await run_next_ui_stage(
                    SOURCE,
                    "",
                    8,
                    False,
                    state,
                )
                state = outputs[0]
                self.assertEqual(state["next_stage"], next_stage)

        with patch("pipeline.ui.run_pipeline_stage", side_effect=fake_run_stage):
            asyncio.run(exercise_all_stages())

        self.assertEqual(calls, [
            "Extractor",
            "Simplifier",
            "Readability",
            "Verifier",
            "Refiner",
            "Verifier",
            "Final Verifier",
        ])

    def test_replay_file_load_and_render_do_not_need_model_calls(self):
        record = {
            "idx": 3,
            "sample_name": "Saved sample",
            "status": "success",
            "final_text": "Recorded explanation.",
            "atoms": [{
                "text": "Cough",
                "type": "symptom",
                "source_quote": "cough",
            }],
            "latency_s": 2.5,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pipeline_outputs.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            choices, records, status = load_replay_file(str(path))

        self.assertIn("no model/API calls", status)
        self.assertEqual(records[0]["final_text"], "Recorded explanation.")
        rendered = render_replay("0", records)
        self.assertEqual(len(rendered), 8)
        self.assertIn("Recorded explanation", rendered[6])
        self.assertEqual(rendered[0], "Replaying Saved sample - success. No Gemini calls were made.")
        self.assertEqual(choices["value"], "0")

    def test_csv_replay_load_and_render(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pipeline_results.csv"
            path.write_text(
                "idx,status,final_text\n5,success,Recorded CSV explanation\n",
                encoding="utf-8",
            )
            _, records, status = load_replay_file(str(path))

        rendered = render_replay("0", records)
        self.assertIn("no model/API calls", status)
        self.assertEqual(rendered[6], "Recorded CSV explanation")

    def test_csv_replay_renders_batch_atom_count(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pipeline_results.csv"
            path.write_text(
                "idx,sample_name,status,simplified_output,atoms,latency_s\n"
                '5,Recorded sample,success,"Recorded batch explanation",3,1.2\n',
                encoding="utf-8",
            )
            _, records, status = load_replay_file(str(path))

        rendered = render_replay("0", records)
        self.assertIn("no model/API calls", status)
        self.assertEqual(rendered[6], "Recorded batch explanation")
        self.assertIn("fm-card-value\">3<", rendered[1])

    def test_benchmark_callback_saves_costed_metadata_and_case_rows(self):
        report = {
            "suite": "verifier",
            "benchmark_version": "test-v1",
            "cases": [{
                "case_id": "negation-control",
                "category": "faithfulness",
                "expected_issue": True,
                "detected_issue": True,
                "duration_seconds": 0.4,
                "model_usage": [{
                    "agent": "loop_verifier",
                    "duration_seconds": 0.4,
                    "prompt_token_count": 100,
                    "output_token_count": 20,
                    "total_token_count": 120,
                }],
            }],
            "scores": {
                "overall": {"accuracy": 1.0, "precision": 1.0},
                "confusion_matrix": {
                    "labels": ["issue", "no_issue"],
                    "rows_actual_columns_predicted": [[1, 0], [0, 0]],
                },
            },
            "usage_summary": {
                "prompt_token_count": 100,
                "output_token_count": 20,
            },
        }

        async def fake_run_suite(suite, limit, *, grade, use_rag):
            self.assertEqual((suite, limit, grade, use_rag), ("verifier", 1, 8, False))
            return report

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch("pipeline.ui.run_suite", side_effect=fake_run_suite),
                patch("pipeline.ui.REPORT_DIR", Path(temp_dir)),
            ):
                result = asyncio.run(
                    run_benchmark_suite("verifier", 1, 8, False, 2, 10)
                )
                saved = json.loads(Path(result[-1]).read_text(encoding="utf-8"))

        self.assertEqual(saved["usage_summary"]["estimated_cost_usd"], 0.0004)
        self.assertEqual(result[5][0][0], "negation-control")
        self.assertIsNotNone(result[3])
        self.assertIsNotNone(result[4])

    def test_creates_workbench_with_benchmark_views(self):
        config = create_demo().get_config_file()
        config_text = repr(config)
        for expected in (
            "Live pipeline",
            "Replay recorded run",
            "Benchmarks",
            "Run full pipeline",
            "Verifier confusion matrix",
            "Per-case results",
            "Source-quoted extracted facts",
        ):
            self.assertIn(expected, config_text)


if __name__ == "__main__":
    unittest.main()
