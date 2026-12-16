import os
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from google.adk.agents.context import Context
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions.state import State

from pipeline.pipeline import (
    _ACTIVE_MODEL_CALLS,
    MODEL,
    _prefer_gemini_api_key,
    _track_model_call_end,
    _track_model_call_start,
    apply_refinement,
    make_readability,
)


class PipelineTelemetryTests(unittest.TestCase):
    def test_prefers_gemini_key_when_both_key_variables_are_set(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "preferred-test-key", "GOOGLE_API_KEY": "legacy-test-key"},
            clear=True,
        ):
            _prefer_gemini_api_key()

            self.assertEqual(os.environ["GEMINI_API_KEY"], "preferred-test-key")
            self.assertNotIn("GOOGLE_API_KEY", os.environ)

    def test_keeps_google_key_when_gemini_key_is_not_configured(self):
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "legacy-test-key"},
            clear=True,
        ):
            _prefer_gemini_api_key()

            self.assertEqual(os.environ["GOOGLE_API_KEY"], "legacy-test-key")

    def test_readability_uses_pipeline_model_unless_explicitly_overridden(self):
        with patch.dict(os.environ):
            os.environ.pop("FAITHFULMED_MODEL", None)
            self.assertEqual(make_readability().model, MODEL)

            os.environ["FAITHFULMED_MODEL"] = "test-readability-model"
            self.assertEqual(make_readability().model, "test-readability-model")

    def test_refiner_history_is_committed_to_adk_state(self):
        state_delta = {}
        context = SimpleNamespace(
            state=State(
                {
                    "refiner_skipped": False,
                    "_refiner_input_text": "Original draft.",
                    "simplified_text": "Revised draft.",
                    "refine_rounds": 0,
                    "original_text": "Synthetic source text.",
                    "target_grade_level": 8,
                    "clinical_atoms": [],
                },
                state_delta,
            ),
        )

        apply_refinement(cast(CallbackContext, context))

        self.assertEqual(state_delta["refiner_history"], [{
            "pass": 1,
            "before_text": "Original draft.",
            "after_text": "Revised draft.",
        }])

    def test_records_model_duration_and_available_token_counts(self):
        state_delta = {}
        context = SimpleNamespace(
            agent_name="extractor_agent",
            state=State(
                {"model_usage": [], _ACTIVE_MODEL_CALLS: {}},
                state_delta,
            ),
        )
        response = SimpleNamespace(
            model_version="gemini-test",
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=25,
                total_token_count=125,
            ),
        )

        _track_model_call_start(cast(Context, context), cast(LlmRequest, None))
        _track_model_call_end(cast(Context, context), cast(LlmResponse, response))

        self.assertEqual(len(context.state["model_usage"]), 1)
        self.assertEqual(len(state_delta["model_usage"]), 1)
        usage = context.state["model_usage"][0]
        self.assertEqual(usage["agent"], "extractor_agent")
        self.assertEqual(usage["model"], "gemini-test")
        self.assertGreaterEqual(usage["duration_seconds"], 0)
        self.assertEqual(usage["prompt_token_count"], 100)
        self.assertEqual(usage["output_token_count"], 25)
        self.assertEqual(usage["total_token_count"], 125)
        self.assertEqual(context.state[_ACTIVE_MODEL_CALLS], {})
        self.assertEqual(state_delta[_ACTIVE_MODEL_CALLS], {})

    def test_keeps_usage_unavailable_when_provider_omits_it(self):
        state_delta = {}
        context = SimpleNamespace(
            agent_name="Verifier",
            state=State(
                {"model_usage": [], _ACTIVE_MODEL_CALLS: {}},
                state_delta,
            ),
        )

        _track_model_call_start(cast(Context, context), cast(LlmRequest, None))
        _track_model_call_end(
            cast(Context, context),
            cast(LlmResponse, SimpleNamespace(model_version=None, usage_metadata=None)),
        )

        usage = context.state["model_usage"][0]
        self.assertEqual(len(state_delta["model_usage"]), 1)
        self.assertIsNone(usage["prompt_token_count"])
        self.assertIsNone(usage["output_token_count"])
        self.assertIsNone(usage["total_token_count"])


if __name__ == "__main__":
    unittest.main()
