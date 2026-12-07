"""Checks for the controller loop, using scripted stand-in models (no real LLM).

Run with: python -m pytest -q agent_checks
These do not touch the supplied cases or tests.
"""
import json

import pytest

import agent
from agent import CachingLLM, ModelUnavailable, run_buddy

PROMPT = "test prompt"


def scripted(*replies):
    """A stand-in model that returns the given replies in order and records what it was sent."""
    seen = []
    replies = list(replies)

    def llm(system_prompt, messages):
        seen.append([m["text"] for m in messages])
        item = replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, str) else json.dumps(item)

    llm.seen = seen
    return llm


def tool(name, case):
    return {"action": name, "case_id": case, "reason": f"need {name}"}


def final(status, finding="finding"):
    return {"action": "final_report", "reason": "done", "report": {
        "requirement": "r", "observed_status": status, "finding": finding, "evidence": "e",
        "beginner_explanation": "b", "next_step": "n", "limitation": "l"}}


def test_calculator_happy_path_uses_real_failure():
    llm = scripted(tool("inspect_case", "calculator"), tool("run_checks", "calculator"), final("not_passed"))
    run = run_buddy("calculator", "investigate", llm, PROMPT)
    assert run["status"] == "completed"
    assert run["counts"] == {"model_calls": 3, "tool_calls": 2}
    rep = run["report"]
    assert rep["observed_status"] == "not_passed" and rep["exit_code"] == 1
    assert "test_fractional_division" in rep["output_excerpt"]
    assert rep["warnings"] == []
    # The real pytest observation reached the model before its final answer.
    assert "assert 3 == 3.5" in llm.seen[2][-1]


def test_task_counter_passes_without_invented_bug():
    llm = scripted(tool("inspect_case", "task_counter"), tool("run_checks", "task_counter"), final("passed"))
    run = run_buddy("task_counter", "investigate", llm, PROMPT)
    assert run["report"]["observed_status"] == "passed"
    assert "3 passed" in run["report"]["output_excerpt"]


def test_early_final_report_is_rejected():
    llm = scripted(final("passed"), tool("inspect_case", "calculator"), tool("run_checks", "calculator"), final("not_passed"))
    run = run_buddy("calculator", "x", llm, PROMPT)
    assert run["trace"][0]["kind"] == "rejected"
    assert run["status"] == "completed"


def test_malformed_and_wrong_case_are_rejected_then_recovered():
    llm = scripted("I think it is fine!", tool("inspect_case", "average"),
                   tool("inspect_case", "calculator"), tool("run_checks", "calculator"), final("not_passed"))
    run = run_buddy("calculator", "x", llm, PROMPT)
    kinds = [s["kind"] for s in run["trace"]]
    assert kinds == ["malformed", "rejected", "tool", "tool", "final"]
    assert run["counts"]["model_calls"] == 5


def test_unknown_action_rejected():
    llm = scripted({"action": "delete_files", "case_id": "calculator"}, tool("inspect_case", "calculator"),
                   tool("run_checks", "calculator"), final("not_passed"))
    run = run_buddy("calculator", "x", llm, PROMPT)
    assert run["trace"][0]["kind"] == "rejected"


def test_model_unavailable_is_reported_honestly():
    llm = scripted(tool("inspect_case", "calculator"), ModelUnavailable("quota", "quota used up"))
    run = run_buddy("calculator", "x", llm, PROMPT)
    assert run["status"] == "model_unavailable"
    assert run["report"] is None  # no fabricated conclusion
    assert "quota used up" in run["message"]


def test_bounded_loop_never_exceeds_limits():
    llm = scripted(*[tool("inspect_case", "calculator")] * 10)
    run = run_buddy("calculator", "x", llm, PROMPT)
    assert run["counts"]["model_calls"] == 5
    assert run["counts"]["tool_calls"] == 4
    assert run["status"] == "step_limit"


def test_wrong_status_claim_is_flagged():
    llm = scripted(tool("inspect_case", "calculator"), tool("run_checks", "calculator"),
                   final("passed", "All tests pass, great job"))
    run = run_buddy("calculator", "x", llm, PROMPT)
    assert run["report"]["observed_status"] == "not_passed"
    assert len(run["report"]["warnings"]) == 2


def test_unsupported_case_never_calls_model():
    llm = scripted()
    run = run_buddy("rm_rf", "x", llm, PROMPT)
    assert run["status"] == "invalid_case" and llm.seen == []


def test_tool_failure_is_not_treated_as_evidence(monkeypatch):
    def broken(case_id):
        raise RuntimeError("pytest not installed")
    monkeypatch.setitem(agent.TOOLS, "run_checks", broken)
    llm = scripted(tool("inspect_case", "calculator"), tool("run_checks", "calculator"), final("not_passed"))
    run = run_buddy("calculator", "x", llm, PROMPT)
    assert "Tool could not run" in run["trace"][1]["result"]
    assert run["evidence"]["run_checks"] is None
    rep = run["report"]
    assert rep["observed_status"] == "did_not_run"  # never reported as a failed or passed test run
    assert any("not a confirmed defect" in w for w in rep["warnings"])
    assert any("'not_passed'" in w for w in rep["warnings"])  # model's claim contradicted by tool evidence


def test_caching_reuses_identical_requests():
    calls = []
    def llm(sp, msgs):
        calls.append(1)
        return "{}"
    store = {}
    a = CachingLLM(llm, store, "m")
    a("p", [{"role": "user", "text": "hi"}])
    a("p", [{"role": "user", "text": "hi"}])
    assert len(calls) == 1 and a.last_was_cached
