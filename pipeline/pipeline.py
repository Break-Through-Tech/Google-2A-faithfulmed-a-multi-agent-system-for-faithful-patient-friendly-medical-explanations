"""FaithfulMed pipeline: Extractor -> Simplifier -> Readability -> [Verifier <-> Refiner x<=2]
(-> optional final Verifier check).

The team's files stay as they are in this folder and are used here:
    pipeline/readability.py  -> root_agent (an ADK LlmAgent) is copied and wired in below
    pipeline/refiner.py      -> REFINER_INSTRUCTION (the prompt) is used by an ADK Refiner agent
                                built below, because its AgentDefinition is not an ADK agent
Run from the repo root with:  python -m pipeline.pipeline

build_pipeline() takes flags so the same code runs every ablation:
    use_extractor=False     -> Simplifier gets no atoms (falls back to sentence queries)
    use_readability=False   -> no separate Readability step
    use_refine_loop=False   -> no Verifier/Refiner loop
State flag use_rag=False (see run_pipeline) disables retrieval.
"""

import asyncio
import json
import os
import re
from time import perf_counter
from typing import Any, Callable, List, Optional, Protocol, cast

import textstat
from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.context import Context
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field

# Relative imports only (no plain-script fallback), so a failed import shows its real error.
from .extractor import EXTRACTOR_INSTRUCTIONS, MODEL as EXTRACTOR_MODEL, validate_output
from .simplifier import (
    ATOMS_KEY, SimplifierOutput, TEMPERATURE, _coerce_atoms, _grade, _user_text,
    format_context, prepare_verifier_input, retrieve_for_simplifier, simplifier_instruction,
)
from .verifier import (
    MODEL, VERIFIER_INSTRUCTIONS, Issue, VerifierOutput, check_verifier_output, make_verifier_input,
)

try:
    from .readability import root_agent as team_readability_agent
except ImportError as exc:
    raise ImportError(
        "pipeline/readability.py could not be imported. It does "
        "`from .observability import configure_cloud_observability`, so pipeline/observability.py "
        "must exist too. Copy it from the teammate who wrote the Readability agent."
    ) from exc

try:
    from .refiner import REFINER_INSTRUCTION
except ImportError as exc:
    raise ImportError(
        "pipeline/refiner.py could not be imported. Check the original import "
        "error and ensure the pipeline dependencies are installed."
    ) from exc


def _prefer_gemini_api_key() -> None:
    if os.environ.get("GEMINI_API_KEY", "").strip():
        os.environ.pop("GOOGLE_API_KEY", None)


_prefer_gemini_api_key()

APP_NAME = "faithfulmed"
LLM_TIMEOUT_MS = 90_000  # fail instead of hanging forever on a stuck model call
REFINER_MODEL = MODEL    # change here to run the Refiner on a different model
_ACTIVE_MODEL_CALLS = "_active_model_call_starts"


class _TextstatReadability(Protocol):
    def flesch_kincaid_grade(self, text: str) -> float: ...


_textstat = cast(_TextstatReadability, textstat)


def _track_model_call_start(context: Context, _: LlmRequest) -> None:
    starts = {
        agent_name: list(agent_starts)
        for agent_name, agent_starts in (
            context.state.get(_ACTIVE_MODEL_CALLS) or {}
        ).items()
    }
    starts.setdefault(context.agent_name, []).append(perf_counter())
    context.state[_ACTIVE_MODEL_CALLS] = starts
    return None


def _append_state_record(state: Any, key: str, record: dict[str, Any]) -> None:
    records = list(state.get(key, []))
    records.append(record)
    state[key] = records


def _track_model_call_end(context: Context, response: LlmResponse) -> None:
    starts = {
        agent_name: list(agent_starts)
        for agent_name, agent_starts in (
            context.state.get(_ACTIVE_MODEL_CALLS) or {}
        ).items()
    }
    agent_starts = starts.get(context.agent_name, [])
    started_at = agent_starts.pop() if agent_starts else None
    if not agent_starts and context.agent_name in starts:
        del starts[context.agent_name]
    context.state[_ACTIVE_MODEL_CALLS] = starts

    usage = response.usage_metadata
    _append_state_record(context.state, "model_usage", {
        "agent": context.agent_name,
        "model": response.model_version,
        "duration_seconds": (
            round(perf_counter() - started_at, 3)
            if started_at is not None
            else None
        ),
        "prompt_token_count": (
            usage.prompt_token_count if usage is not None else None
        ),
        "output_token_count": (
            usage.candidates_token_count if usage is not None else None
        ),
        "total_token_count": (
            usage.total_token_count if usage is not None else None
        ),
    })
    return None


# helping with 503 errors
def _http_options() -> types.HttpOptions:
    """Per-call timeout plus retries on overload/rate-limit errors."""
    return types.HttpOptions(
        timeout=LLM_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(
            attempts=5,            # includes the first try
            initial_delay=2.0,     # seconds
            max_delay=30.0,
            exp_base=2.0,
            http_status_codes=[429, 500, 503],
        ),
    )


def _load(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _clean(text: str) -> str:
    """Strip whitespace and any stray markdown code fence around model output."""
    text = text.strip()
    text = re.sub(r"^```\w*\n", "", text)
    text = re.sub(r"\n```$", "", text)
    return text.strip()


def _rebuild_verifier_input(state) -> None:
    """simplified_text changed: re-point the Verifier at the new draft."""
    state["verifier_input"] = make_verifier_input(
        original_text=state.get("original_text", ""),
        simplified_text=state["simplified_text"],
        clinical_atoms=_coerce_atoms(state.get(ATOMS_KEY)),
        target_grade_level=_grade(state.get("target_grade_level")),
    )


# ---------------------------------------------------------------------------- Extractor

class ExtractedAtom(BaseModel):
    text: str
    type: str
    source_quote: str


class ExtractorOutput(BaseModel):
    atoms: List[ExtractedAtom] = Field(default_factory=list)
    not_found_types: List[str] = Field(default_factory=list)


def extractor_instruction(ctx: ReadonlyContext) -> str:
    note = ctx.state.get("original_text", "")
    return EXTRACTOR_INSTRUCTIONS + "\n\nINPUT JSON:\n" + json.dumps({"clinical_note": note})


def set_original_text(callback_context: CallbackContext) -> Optional[types.Content]:
    state = callback_context.state
    text = state.get("original_text") or _user_text(callback_context)
    if not text:
        raise ValueError("Pipeline needs original_text in state or in the user message.")
    state["original_text"] = text
    return None


def validate_extraction(callback_context: CallbackContext) -> Optional[types.Content]:
    """Reuse extractor.validate_output: drops atoms whose source_quote isn't in the note
    and recomputes not_found_types. Validated atoms become the Simplifier's clinical_atoms."""
    state = callback_context.state
    raw = _load(state.get("extractor_output"))
    if raw is None:
        return None  # call was cancelled or returned nothing
    result = validate_output(raw, state["original_text"])
    atoms = list(result["atoms"])
    for index, fact in enumerate(state.get("user_protected_facts") or [], start=1):
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("Protected facts must be non-empty text.")
        fact = fact.strip()
        if fact not in state["original_text"]:
            raise ValueError(
                f"Protected fact must be quoted in the source note: {fact!r}."
            )
        if not any(atom["text"] == fact for atom in atoms):
            atoms.append({
                "text": fact,
                "type": "user_protected",
                "source_quote": fact,
                "id": f"user-protected-{index}",
            })
    state[ATOMS_KEY] = atoms
    state["extraction_report"] = {
        k: result[k] for k in ("not_found_types", "rejected_atoms", "warnings")
    }
    return None


def make_extractor() -> LlmAgent:
    return LlmAgent(
        name="extractor_agent",
        model=EXTRACTOR_MODEL,
        description="Extracts atomic, source-quoted clinical facts.",
        instruction=extractor_instruction,
        generate_content_config=types.GenerateContentConfig(
            temperature=0.0,
            http_options=_http_options(),
        ),
        output_schema=ExtractorOutput,
        output_key="extractor_output",
        include_contents="none",
        before_agent_callback=set_original_text,
        after_agent_callback=validate_extraction,
        before_model_callback=_track_model_call_start,
        after_model_callback=_track_model_call_end,
    )


# ---------------------------------------------------------------------------- Simplifier

def after_simplifier(callback_context: CallbackContext) -> Optional[types.Content]:
    """Build verifier_input (simplifier.py) and expose the draft as state["simplified_text"]."""
    prepare_verifier_input(callback_context)
    out = _load(callback_context.state.get("simplified_output"))
    callback_context.state["simplified_text"] = out["simplified_text"]
    return None


def make_simplifier() -> LlmAgent:
    """Fresh instance each call (an ADK agent can only have one parent)."""
    return LlmAgent(
        name="simplifier_agent",
        model=MODEL,
        description="Rewrites clinical text in plain language, grounded in MedlinePlus.",
        instruction=simplifier_instruction,
        generate_content_config=types.GenerateContentConfig(
            temperature=TEMPERATURE,
            http_options=_http_options(),
        ),
        output_schema=SimplifierOutput,
        output_key="simplified_output",
        include_contents="none",
        before_agent_callback=retrieve_for_simplifier,
        after_agent_callback=after_simplifier,
        before_model_callback=_track_model_call_start,
        after_model_callback=_track_model_call_end,
    )


# --------------------------------------------------------------------------- Readability
# The team's agent (pipeline/readability.py) is used unchanged. Its prompt is ADK state-templated:
# each `{key?}` is filled from session state, and a missing key becomes an EMPTY string without an
# error. prepare_readability() sets every key it reads explicitly:
#     draft, target_grade, atoms, protected_facts, retrieved_context
# and it writes its output to state["readability_draft"].

# Extractor atom types whose wording the Readability agent must never change.
PROTECTED_TYPES = {
    "medication", "lab_value", "vital_sign", "negative_finding", "follow_up", "treatment",
    "user_protected",
}


def prepare_readability(callback_context: CallbackContext) -> Optional[types.Content]:
    """Map this pipeline's state onto the placeholders in the team's Readability prompt."""
    state = callback_context.state
    text = state.get("simplified_text", "")
    grade = _grade(state.get("target_grade_level"))
    if "fk_grade_before" not in state:
        state["fk_grade_before"] = _textstat.flesch_kincaid_grade(text) if text.strip() else 0.0

    raw_atoms = state.get(ATOMS_KEY) or []
    state["draft"] = text
    state["target_grade"] = str(grade)
    state["atoms"] = "\n".join(f"- {a['concept']}" for a in _coerce_atoms(raw_atoms))
    state["protected_facts"] = "\n".join(
        f"- {a['text']}"
        for a in raw_atoms
        if isinstance(a, dict) and a.get("type") in PROTECTED_TYPES
    )
    state["retrieved_context"] = format_context(state.get("retrieved_chunks") or [])
    return None


def apply_readability(callback_context: CallbackContext) -> Optional[types.Content]:
    """Copy the Readability output back to simplified_text so the Verifier checks it."""
    state = callback_context.state
    text = _clean(state.get("readability_draft") or "")
    if not text:
        raise RuntimeError("Readability agent produced no readability_draft.")
    state["simplified_text"] = text
    _rebuild_verifier_input(state)
    return None


def make_readability() -> LlmAgent:
    """Fresh copy of the team's agent (an ADK agent can only have one parent)."""
    update = {
        "model": os.getenv("FAITHFULMED_MODEL", MODEL),
        "before_agent_callback": prepare_readability,
        "after_agent_callback": apply_readability,
        "include_contents": "none",
        "generate_content_config": types.GenerateContentConfig(http_options=_http_options()),
        "before_model_callback": _track_model_call_start,
        "after_model_callback": _track_model_call_end,
    }
    clone = getattr(team_readability_agent, "clone", None)
    if callable(clone):  # newer ADK versions
        cloned_agent = clone(update=update)
        if isinstance(cloned_agent, LlmAgent):
            return cloned_agent
    copied_agent = team_readability_agent.model_copy(
        update={**update, "parent_agent": None}
    )
    if not isinstance(copied_agent, LlmAgent):
        raise TypeError("Could not create an ADK Readability agent.")
    return copied_agent


# ----------------------------------------------------------------------------- Verifier

def verifier_instruction(ctx: ReadonlyContext) -> str:
    """The Verifier expects JSON input; take it from state so it always sees the latest draft."""
    return VERIFIER_INSTRUCTIONS + "\n\nINPUT JSON:\n" + ctx.state.get("verifier_input", "")


def make_verifier(name: str, output_key: str, escalate_on_pass: bool) -> LlmAgent:
    def after(callback_context: CallbackContext) -> Optional[types.Content]:
        raw = _load(callback_context.state.get(output_key))
        if raw is None:
            return None  # call was cancelled or returned nothing

        result = check_verifier_output(raw)
        state = callback_context.state
        fk = _textstat.flesch_kincaid_grade(state.get("simplified_text", ""))
        target = _grade(state.get("target_grade_level"))
        if fk > target:
            result.reading_level.passed = False
            result.reading_level.estimated_grade = fk
            result.reading_level.issues.append(Issue(
                description=f"Measured Flesch-Kincaid grade {fk:.1f} is above target {target}.",
                severity="medium"))
            result.refiner_instructions.append(
                "Shorten sentences and use simpler words to reach the target grade. Keep every fact.")
            result.overall_pass = False
        state[output_key] = result.model_dump()
        history = state.get("verifier_history", [])
        _append_state_record(state, "verifier_history", {
            "agent": name,
            "pass": sum(item["agent"] == name for item in history) + 1,
            "overall_pass": result.overall_pass,
            "feedback": result.model_dump(mode="json"),
        })
        fk = _textstat.flesch_kincaid_grade(state.get("simplified_text", ""))
        if "fk_grade_before" not in state:
            state["fk_grade_before"] = fk  # grade of the first draft
        if not escalate_on_pass:
            state["fk_grade_after"] = fk  # final check: grade of the text actually shown
        if escalate_on_pass and result.overall_pass:
            callback_context.actions.escalate = True  # ends the LoopAgent early
        return None

    return LlmAgent(
        name=name,
        model=MODEL,
        description="Checks medical simplifications for accuracy and readability.",
        instruction=verifier_instruction,
        generate_content_config=types.GenerateContentConfig(
            http_options=_http_options(),
        ),
        output_schema=VerifierOutput,
        output_key=output_key,
        include_contents="none",
        after_agent_callback=after,
        before_model_callback=_track_model_call_start,
        after_model_callback=_track_model_call_end,
    )


# ------------------------------------------------------------------------------- Refiner
# The team's prompt (REFINER_INSTRUCTION in pipeline/refiner.py) expects an input JSON with
# original_text, simplified_text and verifier_feedback, which refiner_instruction() appends.

def refiner_instruction(ctx: ReadonlyContext) -> str:
    s = ctx.state
    payload = {
        "original_text": s.get("original_text", ""),
        "simplified_text": s.get("simplified_text", ""),
        "verifier_feedback": _load(s.get("verifier_feedback")) or {},
    }
    return REFINER_INSTRUCTION + "\n\nINPUT JSON:\n" + json.dumps(payload, indent=2)


def skip_if_passed(callback_context: CallbackContext) -> Optional[types.Content]:
    """before_agent_callback: nothing flagged -> skip the model call."""
    state = callback_context.state
    state["_refiner_input_text"] = state.get("simplified_text", "")
    feedback = _load(state.get("verifier_feedback"))
    if not feedback or feedback.get("overall_pass"):
        state["refiner_skipped"] = True
        text = state.get("simplified_text", "")
        state["final_text"] = text
        return types.Content(role="model", parts=[types.Part(text=text)])
    state["refiner_skipped"] = False
    return None


def apply_refinement(callback_context: CallbackContext) -> Optional[types.Content]:
    """The Refiner overwrote simplified_text: clean it up and re-point the Verifier at it."""
    state = callback_context.state
    if state.get("refiner_skipped"):
        return None
    text = _clean(state.get("simplified_text") or "")
    if not text:
        raise RuntimeError("Refiner produced no text.")
    state["simplified_text"] = text
    state["final_text"] = text
    state["refine_rounds"] = state.get("refine_rounds", 0) + 1
    _append_state_record(state, "refiner_history", {
        "pass": state["refine_rounds"],
        "before_text": state.get("_refiner_input_text", ""),
        "after_text": text,
    })
    state["_refiner_input_text"] = ""
    _rebuild_verifier_input(state)
    return None


def make_refiner() -> LlmAgent:
    """Fresh instance each call (an ADK agent can only have one parent)."""
    return LlmAgent(
        name="Refiner",
        model=REFINER_MODEL,
        description="Applies the fixes the Verifier flagged, including readability issues.",
        instruction=refiner_instruction,
        generate_content_config=types.GenerateContentConfig(http_options=_http_options()),
        output_key="simplified_text",
        include_contents="none",
        before_agent_callback=skip_if_passed,
        after_agent_callback=apply_refinement,
        before_model_callback=_track_model_call_start,
        after_model_callback=_track_model_call_end,
    )


# ----------------------------------------------------------------------------- Assembly

def build_pipeline(
    use_extractor: bool = True,
    use_readability: bool = True,
    use_refine_loop: bool = True,
    final_check: bool = True,
    max_iterations: int = 2,
) -> SequentialAgent:
    steps = []
    if use_extractor:
        steps.append(make_extractor())
    steps.append(make_simplifier())
    if use_readability:
        steps.append(make_readability())
    if use_refine_loop:
        steps.append(
            LoopAgent(
                name="refine_loop",
                sub_agents=[
                    make_verifier("loop_verifier", "verifier_feedback", escalate_on_pass=True),
                    make_refiner(),
                ],
                max_iterations=max_iterations,
            )
        )
    if final_check:
        # The loop's last Refiner output is never re-verified, and the Refiner's edits can drift:
        # one last Verifier pass scores the text that is actually shown. Not part of the loop.
        steps.append(make_verifier("final_verifier", "final_verifier_feedback", escalate_on_pass=False))
    return SequentialAgent(name="FaithfulMed", sub_agents=steps)


async def run_pipeline(
    note: str,
    grade: int = 8,
    use_rag: bool = True,
    protected_facts: list[str] | None = None,
    verbose: bool = True,
    progress_callback: Callable[[str], None] | None = None,
    **build_kwargs: Any,
) -> dict:
    agent = build_pipeline(**build_kwargs)
    service = InMemorySessionService()
    session = await service.create_session(
        app_name=APP_NAME,
        user_id="eval",
        state={
            "original_text": note,
            "target_grade_level": grade,
            "use_rag": use_rag,
            "user_protected_facts": list(protected_facts or []),
            "model_usage": [],
            _ACTIVE_MODEL_CALLS: {},
            "verifier_history": [],
            "refiner_history": [],
        },
    )
    runner = Runner(agent=agent, app_name=APP_NAME, session_service=service)
    message = types.Content(role="user", parts=[types.Part(text=note)])

    t0 = perf_counter()
    async for event in runner.run_async(
        user_id="eval", session_id=session.id, new_message=message
    ):
        if verbose:
            print(f"[{perf_counter() - t0:5.1f}s] {event.author}", flush=True)
        if progress_callback is not None:
            progress_callback(event.author)

    session = (
        await service.get_session(app_name=APP_NAME, user_id="eval", session_id=session.id)
    )
    if session is None:
        raise RuntimeError("Pipeline session disappeared before completion.")
    state = session.state
    if _ACTIVE_MODEL_CALLS in state:
        del state[_ACTIVE_MODEL_CALLS]
    return {
        "final_text": state.get("simplified_text", ""),
        "atoms": state.get(ATOMS_KEY, []),
        "sources_used": state.get("sources_used", []),
        "refine_rounds": state.get("refine_rounds", 0),
        "loop_verdict": state.get("verifier_feedback"),
        "final_verdict": state.get("final_verifier_feedback"),
        "fk_grade_before": state.get("fk_grade_before"),
        "fk_grade_after": state.get("fk_grade_after"),
        "duration_seconds": round(perf_counter() - t0, 3),
        "model_usage": state.get("model_usage", []),
        "verifier_history": state.get("verifier_history", []),
        "refiner_history": state.get("refiner_history", []),
        "state": state,  # full trace for the demo / error analysis
    }


async def run_pipeline_stage(
    stage: str,
    note: str,
    state: dict[str, Any] | None = None,
    grade: int = 8,
    use_rag: bool = True,
) -> dict[str, Any]:
    """Run one pipeline component while preserving serializable session state."""
    stage_agents: dict[str, Callable[[], LlmAgent]] = {
        "Extractor": make_extractor,
        "Simplifier": make_simplifier,
        "Readability": make_readability,
        "Verifier": lambda: make_verifier(
            "loop_verifier", "verifier_feedback", escalate_on_pass=False
        ),
        "Refiner": make_refiner,
        "Final Verifier": lambda: make_verifier(
            "final_verifier", "final_verifier_feedback", escalate_on_pass=False
        ),
    }
    if stage not in stage_agents:
        raise ValueError(f"Unknown pipeline stage: {stage!r}.")

    initial_state = dict(state or {})
    initial_state.update({
        "original_text": note,
        "target_grade_level": grade,
        "use_rag": use_rag,
    })
    initial_state.setdefault("model_usage", [])
    initial_state.setdefault(_ACTIVE_MODEL_CALLS, {})
    initial_state.setdefault("verifier_history", [])
    initial_state.setdefault("refiner_history", [])

    service = InMemorySessionService()
    session = await service.create_session(
        app_name=APP_NAME,
        user_id="workbench",
        state=initial_state,
    )
    runner = Runner(
        agent=stage_agents[stage](),
        app_name=APP_NAME,
        session_service=service,
    )
    message = types.Content(role="user", parts=[types.Part(text=note)])
    async for _ in runner.run_async(
        user_id="workbench",
        session_id=session.id,
        new_message=message,
    ):
        pass

    updated_session = (
        await service.get_session(
            app_name=APP_NAME,
            user_id="workbench",
            session_id=session.id,
        )
    )
    if updated_session is None:
        raise RuntimeError("Pipeline stage session disappeared before completion.")
    updated = updated_session.state
    if _ACTIVE_MODEL_CALLS in updated:
        del updated[_ACTIVE_MODEL_CALLS]
    return updated


if __name__ == "__main__":
    demo_note = (
        "The patient reports a dry cough for three days. No fever or shortness of breath "
        "is reported. A viral upper respiratory infection is suspected. The plan is rest, "
        "fluids, and follow-up if symptoms worsen or persist."
    )
    out = asyncio.run(run_pipeline(demo_note))
    print("FINAL TEXT:\n" + out["final_text"])
    print("\nREFINE ROUNDS:", out["refine_rounds"])
    print("FINAL VERDICT PASS:", (out["final_verdict"] or {}).get("overall_pass"))
    print("FK GRADE:", out["fk_grade_before"], "->", out["fk_grade_after"])