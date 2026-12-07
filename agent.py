"""Bounded tool-using agent loop for Detective Dot.

The language model only *chooses* actions. This controller validates each
action, runs the supplied tools itself, and sends the real observations back
to the model before any final report is accepted.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from typing import Callable

from tools import TOOL_DESCRIPTIONS, inspect_case, run_checks

SUPPORTED_CASES = ("calculator", "task_counter", "average")
MAX_TOOL_CALLS = 4
MAX_MODEL_CALLS = 5
TOOLS: dict[str, Callable] = {"inspect_case": inspect_case, "run_checks": run_checks}
REQUIRED_EVIDENCE = ("inspect_case", "run_checks")
VALID_STATUSES = ("passed", "not_passed", "timeout", "did_not_run")
OBSERVATION_CHAR_LIMIT = 4000


class ModelUnavailable(Exception):
    """Raised by a model adapter when the model service cannot answer.

    kind is one of: "not_configured", "quota", "timeout", "service".
    """

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


class MalformedAction(Exception):
    pass


# ---------------------------------------------------------------------------
# Model wrapper that reuses replies to byte-identical requests (saves quota).
# ---------------------------------------------------------------------------
class CachingLLM:
    def __init__(self, llm: Callable, store: dict, name: str):
        self.llm = llm
        self.store = store
        self.name = name
        self.last_was_cached = False

    def __call__(self, system_prompt: str, messages: list[dict]) -> str:
        key = hashlib.sha256(
            json.dumps([self.name, system_prompt, messages], sort_keys=True).encode()
        ).hexdigest()
        if key in self.store:
            self.last_was_cached = True
            return self.store[key]
        self.last_was_cached = False
        reply = self.llm(system_prompt, messages)
        self.store[key] = reply
        return reply


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_action(text: str) -> dict:
    """Extract one JSON action object from the model reply."""
    if not text or not text.strip():
        raise MalformedAction("The reply was empty.")
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise MalformedAction("No JSON object was found.")
    try:
        action = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise MalformedAction(f"The JSON could not be parsed ({exc.msg}).") from exc
    if not isinstance(action, dict) or not isinstance(action.get("action"), str):
        raise MalformedAction('The object has no string "action" field.')
    return action


def output_excerpt(output: str, max_lines: int = 8) -> str:
    """Short, real excerpt of pytest output: failures, assertion lines, summary."""
    lines = [ln.rstrip() for ln in (output or "").splitlines() if ln.strip()]
    keep = [
        ln
        for ln in lines
        if ln.startswith(("FAILED", "ERROR", "E "))
        or re.search(r"\d+ (passed|failed|error)", ln)
        or "timed out" in ln.lower()
    ]
    if not keep:
        keep = lines[-max_lines:]
    return "\n".join(keep[:max_lines])


def summarize_observation(tool: str, observation: dict) -> str:
    if "tool_error" in observation:
        return f"Tool could not run: {observation['tool_error']}"
    if tool == "inspect_case":
        n_rules = len(observation.get("requirements", []))
        n_tests = observation.get("test_code", "").count("def test_")
        return f"Read {n_rules} written requirements, the source code and {n_tests} supplied tests."
    status = observation.get("status")
    code = observation.get("exit_code", "n/a")
    return f"Tests status: {status} (exit code {code}).\n{output_excerpt(observation.get('output', ''))}"


def _observation_for_model(observation: dict) -> str:
    text = json.dumps(observation, indent=1)
    if len(text) > OBSERVATION_CHAR_LIMIT:
        text = text[:OBSERVATION_CHAR_LIMIT] + "\n... [truncated by the application]"
    return text


def _initial_message(case_id: str, task: str) -> str:
    return (
        f"Selected case_id: {case_id}\n"
        f"User request: {task}\n\n"
        f"Available tools (JSON descriptions):\n{json.dumps(TOOL_DESCRIPTIONS, indent=1)}\n\n"
        f"Budget: at most {MAX_TOOL_CALLS} tool calls and {MAX_MODEL_CALLS} replies.\n"
        "Reply with exactly one JSON action object."
    )


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# The bounded loop
# ---------------------------------------------------------------------------
def run_buddy(
    case_id: str,
    task: str,
    llm: Callable[[str, list[dict]], str],
    system_prompt: str,
    model_name: str = "unknown",
    max_tool_calls: int = MAX_TOOL_CALLS,
    max_model_calls: int = MAX_MODEL_CALLS,
) -> dict:
    run = {
        "mode": "live",
        "started_at": _now(),
        "model": model_name,
        "case_id": case_id,
        "task": task,
        "trace": [],
        "evidence": {"inspect_case": None, "run_checks": None},
        "tool_errors": {},
        "report": None,
        "status": "running",
        "message": "",
        "counts": {"model_calls": 0, "tool_calls": 0},
    }
    trace = run["trace"]

    if case_id not in SUPPORTED_CASES:
        run["status"] = "invalid_case"
        run["message"] = f"'{case_id}' is not a supported classroom case. Choose one of: {', '.join(SUPPORTED_CASES)}."
        return run

    messages = [{"role": "user", "text": _initial_message(case_id, task)}]

    def feedback(text: str) -> None:
        messages.append({"role": "user", "text": text})

    while run["counts"]["model_calls"] < max_model_calls:
        step = {"step": len(trace) + 1}
        t0 = time.time()
        try:
            reply = llm(system_prompt, messages)
        except ModelUnavailable as exc:
            run["status"] = "model_unavailable"
            run["message"] = exc.message
            trace.append({**step, "kind": "model_error", "action": "(no action)", "reason": exc.message,
                          "result": f"Model service problem ({exc.kind}). No tool was run for this step."})
            break
        run["counts"]["model_calls"] += 1
        step["model_seconds"] = round(time.time() - t0, 2)
        step["cached_model_reply"] = bool(getattr(llm, "last_was_cached", False))
        messages.append({"role": "model", "text": reply})

        try:
            action = parse_action(reply)
        except MalformedAction as exc:
            trace.append({**step, "kind": "malformed", "action": "(unreadable reply)", "reason": str(exc),
                          "result": "Rejected by the controller; the model was asked to reply with one JSON action."})
            feedback(f"Your last reply was not a valid action: {exc} Reply with exactly one JSON object.")
            continue

        name = action.get("action")
        reason = str(action.get("reason", ""))[:300]

        # ---- final answer ------------------------------------------------
        if name == "final_report":
            missing = [t for t in REQUIRED_EVIDENCE
                       if run["evidence"][t] is None and t not in run["tool_errors"]]
            if missing:
                trace.append({**step, "kind": "rejected", "action": "final_report", "reason": reason,
                              "result": "Rejected: a report needs evidence from " + " and ".join(missing) + " first."})
                feedback("You cannot finish yet. Missing evidence from: " + ", ".join(missing) + ". Call that tool.")
                continue
            run["report"] = build_report(case_id, run["evidence"], action.get("report"), run["tool_errors"])
            run["status"] = "completed"
            trace.append({**step, "kind": "final", "action": "final_report", "reason": reason,
                          "result": "Final report accepted. The test status shown below comes from the tool, not from the model."})
            break

        # ---- tool request ------------------------------------------------
        if name not in TOOLS:
            trace.append({**step, "kind": "rejected", "action": str(name)[:60], "reason": reason,
                          "result": "Rejected: unknown action. Allowed: inspect_case, run_checks, final_report."})
            feedback("Unknown action. Allowed actions: inspect_case, run_checks, final_report.")
            continue
        requested_case = action.get("case_id")
        if requested_case != case_id:
            trace.append({**step, "kind": "rejected", "action": f"{name}({requested_case!r})", "reason": reason,
                          "result": f"Rejected: only the selected case '{case_id}' may be investigated."})
            feedback(f"Only case_id '{case_id}' is allowed in this run.")
            continue
        if run["counts"]["tool_calls"] >= max_tool_calls:
            trace.append({**step, "kind": "rejected", "action": f"{name}({case_id})", "reason": reason,
                          "result": f"Rejected: the tool limit of {max_tool_calls} was reached."})
            feedback("Tool limit reached. Write the final_report now from the evidence you already have.")
            continue

        try:
            observation = TOOLS[name](case_id)
        except Exception as exc:  # a tool failing to start is not a defect in the sample program
            observation = {"case_id": case_id, "tool_error": f"{type(exc).__name__}: {exc}"}
        run["counts"]["tool_calls"] += 1
        if "tool_error" in observation:
            run["tool_errors"][name] = observation["tool_error"]
        else:
            run["evidence"][name] = observation
            run["tool_errors"].pop(name, None)
        trace.append({**step, "kind": "tool", "action": f"{name}({case_id})", "reason": reason,
                      "result": summarize_observation(name, observation)})
        remaining_tools = max_tool_calls - run["counts"]["tool_calls"]
        remaining_replies = max_model_calls - run["counts"]["model_calls"]
        feedback(
            f"OBSERVATION from {name}:\n{_observation_for_model(observation)}\n\n"
            f"Remaining budget: {remaining_tools} tool calls, {remaining_replies} replies. "
            + ("You must give the final_report in your next reply." if remaining_replies <= 1 else "")
        )

    if run["status"] == "running":
        run["status"] = "step_limit"
        run["message"] = (
            f"The buddy reached its limit of {max_model_calls} model calls without an accepted final report. "
            "Below is only the raw tool evidence, with no model conclusion."
        )
    if run["status"] != "completed" and (run["evidence"]["run_checks"] is not None or run["tool_errors"]):
        run["report"] = build_report(case_id, run["evidence"], None, run["tool_errors"])

    # Fill in "what happens next" for each step from the step that followed it.
    for i, item in enumerate(trace):
        if i + 1 < len(trace):
            nxt = trace[i + 1]
            item["next"] = f"Next, the model chose: {nxt['action']}"
        else:
            item["next"] = {
                "completed": "Run finished with an evidence-based report.",
                "model_unavailable": "Run stopped: the model service did not answer. Nothing below is a fresh model conclusion.",
                "step_limit": "Run stopped at the step limit.",
            }.get(run["status"], "Run stopped.")
    return run


def build_report(case_id: str, evidence: dict, model_report, tool_errors: dict | None = None) -> dict:
    """Combine ground-truth tool evidence with the model's explanation.

    The observed status, command and output excerpt always come from the tool.
    """
    checks = evidence.get("run_checks") or {}
    inspect = evidence.get("inspect_case") or {}
    observed = checks.get("status", "did_not_run")
    report = {
        "case_id": case_id,
        "requirements": inspect.get("requirements", []),
        "observed_status": observed,
        "exit_code": checks.get("exit_code"),
        "command": checks.get("command"),
        "output_excerpt": output_excerpt(checks.get("output", "")) if checks else "",
        "model_explanation": None,
        "tool_errors": dict(tool_errors or {}),
        "warnings": [],
    }
    if observed == "did_not_run" and report["tool_errors"].get("run_checks"):
        report["output_excerpt"] = "Test tool failed to start: " + report["tool_errors"]["run_checks"]
        report["warnings"].append(
            "The test tool could not run. This is a problem with the tool or environment, "
            "not a confirmed defect in the sample program."
        )
    if isinstance(model_report, dict):
        fields = ("requirement", "observed_status", "finding", "evidence",
                  "beginner_explanation", "next_step", "limitation")
        report["model_explanation"] = {f: str(model_report.get(f, "")).strip()[:800] for f in fields}
        claimed = report["model_explanation"]["observed_status"]
        if claimed and claimed != observed:
            report["warnings"].append(
                f"The buddy's wording said '{claimed}', but the real tool result is '{observed}'. Trust the tool result."
            )
        finding = report["model_explanation"]["finding"].lower()
        if observed != "passed" and re.search(r"\ball (tests|checks) pass", finding):
            report["warnings"].append("The buddy's finding sounds like everything passed, but the real tests did not pass.")
    elif model_report is not None:
        report["warnings"].append("The model's report was not in the expected format, so only tool evidence is shown.")
    return report
