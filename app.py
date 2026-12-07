"""Detective Dot: a small Bug Detective agent for beginner Python programs.

Run locally with:  python -m streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from agent import (
    MAX_MODEL_CALLS,
    MAX_TOOL_CALLS,
    CachingLLM,
    ModelUnavailable,
    run_buddy,
)
from llm_gemini import DEFAULT_MODEL, make_gemini_llm, outage_llm

ROOT = Path(__file__).resolve().parent
REPLAY_DIR = ROOT / "replays"
DEFAULT_TASK = "Investigate this program and explain the most important result to a beginner."
CASE_LABELS = {
    "calculator": "calculator  (required case)",
    "task_counter": "task_counter  (required case)",
    "average": "average  (optional extra, from the lecture exercise)",
}
STATUS_TEXT = {
    "passed": "✅ The supplied checks passed",
    "not_passed": "❌ At least one supplied check did not pass",
    "timeout": "⏱️ The checks timed out, so they did not finish",
    "did_not_run": "⚠️ The checks did not run",
}

st.set_page_config(page_title="Detective Dot", page_icon="🔍", layout="centered")
st.markdown(
    """
    <style>
    .notebook {border-left: 4px solid #c0392b; padding: 0.6rem 1rem; margin: 0.4rem 0;
               background: rgba(250, 240, 200, 0.18); border-radius: 6px;}
    .replay-banner {background: #7d3c98; color: white; padding: 0.7rem 1rem; border-radius: 6px;
                    font-weight: 600; margin-bottom: 0.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# State and helpers
# ---------------------------------------------------------------------------
def init_state() -> None:
    st.session_state.setdefault("task", DEFAULT_TASK)
    st.session_state.setdefault("result", None)


def reset() -> None:
    st.session_state["task"] = DEFAULT_TASK
    st.session_state["result"] = None


@st.cache_resource
def reply_cache() -> dict:
    """Model replies to byte-identical requests, shared across visitors to save quota."""
    return {}


def load_system_prompt() -> str:
    return (ROOT / "system_prompt.txt").read_text(encoding="utf-8")


def get_llm(simulate_outage: bool):
    if simulate_outage:
        return outage_llm, "simulated-outage"
    model = st.secrets.get("GEMINI_MODEL", DEFAULT_MODEL) if _has_secrets() else DEFAULT_MODEL
    key = st.secrets.get("GEMINI_API_KEY") if _has_secrets() else None
    llm = make_gemini_llm(key, model)  # raises ModelUnavailable if not configured
    return CachingLLM(llm, reply_cache(), model), model


def _has_secrets() -> bool:
    try:
        return len(st.secrets) >= 0
    except Exception:
        return False


def list_replays() -> list[Path]:
    return sorted(REPLAY_DIR.glob("*.json")) if REPLAY_DIR.exists() else []


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def show_trace(run: dict) -> None:
    st.subheader("🗒️ Activity trace")
    st.caption(
        f"Limits: at most {MAX_TOOL_CALLS} tool runs and {MAX_MODEL_CALLS} model calls. "
        f"This run used {run['counts']['tool_calls']} tool runs and {run['counts']['model_calls']} model calls."
    )
    for item in run["trace"]:
        with st.container(border=True):
            cached = " · ♻️ reused an identical earlier model reply" if item.get("cached_model_reply") else ""
            st.markdown(f"**Step {item['step']} · Action:** `{item['action']}`{cached}")
            if item.get("reason"):
                st.markdown(f"**Reason:** {item['reason']}")
            st.markdown("**Result:**")
            st.code(item.get("result", ""), language=None)
            st.markdown(f"**What happens next:** {item.get('next', '')}")


def show_report(run: dict) -> None:
    report = run.get("report")
    if not report:
        return
    st.subheader("📋 Case report")
    st.markdown(f"**Selected case:** `{report['case_id']}`")

    st.markdown("#### 🔎 Observed evidence (from the real tools)")
    st.markdown(f"**Test status:** {STATUS_TEXT.get(report['observed_status'], report['observed_status'])}")
    if report.get("command"):
        st.markdown(f"**Command run:** `{report['command']}` · exit code `{report.get('exit_code')}`")
    if report.get("output_excerpt"):
        st.markdown("**Excerpt of the actual test output:**")
        st.code(report["output_excerpt"], language=None)
    with st.expander("Written requirements for this case"):
        for rule in report.get("requirements", []):
            st.markdown(f"- {rule}")

    for warning in report.get("warnings", []):
        st.warning(warning)

    explanation = report.get("model_explanation")
    if explanation:
        st.markdown("#### 🕵️ Detective Dot's explanation")
        st.markdown(f"**Relevant requirement:** {explanation['requirement']}")
        st.markdown(f"**Most important finding:** {explanation['finding']}")
        if explanation.get("evidence"):
            st.markdown(f"**Clue it relied on:** {explanation['evidence']}")
        if explanation.get("beginner_explanation"):
            st.markdown(f'<div class="notebook">{_escape(explanation["beginner_explanation"])}</div>',
                        unsafe_allow_html=True)
        st.markdown("#### 💡 Suggestion (not yet verified)")
        st.markdown(f"**Suggested next step:** {explanation['next_step']}")
        st.caption("This is a suggestion. A developer decides whether the requirement or the code should change.")
        st.markdown(f"**One limitation:** {explanation['limitation']}")
    else:
        st.info("No model explanation is available for this run, so only the real tool evidence is shown.")
    st.caption("Passing the supplied tests does not prove a program is perfect; it only shows these checks passed.")


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def show_run(run: dict, is_replay: bool = False) -> None:
    if is_replay:
        st.markdown(
            f'<div class="replay-banner">📼 SAVED REPLAY: this is an earlier run recorded at '
            f"{_escape(run.get('started_at', 'unknown time'))} with model {_escape(run.get('model', 'unknown'))}. "
            "It is NOT a fresh run.</div>",
            unsafe_allow_html=True,
        )
    status = run["status"]
    if status == "completed":
        st.success("Investigation finished.")
    elif status == "model_unavailable":
        st.error(f"🔌 {run['message']}")
        st.info("You can open the **Replay a saved run** tab to see an earlier, clearly labeled result.")
    elif status == "invalid_case":
        st.error(run["message"])
    else:
        st.warning(run.get("message") or "The run stopped early.")
    st.markdown(f"**Request:** {run['task']}")
    show_trace(run)
    show_report(run)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
init_state()

st.title("🔍 Detective Dot")
st.markdown(
    "Detective Dot is a Bug Detective that investigates one small classroom Python program by reading its "
    "requirements and running its real tests. It then explains, in beginner-friendly words, what the "
    "evidence shows and what you could check next."
)

with st.sidebar:
    st.header("How to use")
    st.markdown("1. Pick a case.\n2. Keep or edit the request.\n3. Click **Run my buddy**.\n4. Click **Reset** to start over.")
    st.header("Words to know")
    st.markdown(
        "- **Test**: a small program that checks one requirement.\n"
        "- **pytest**: the tool that runs Python tests.\n"
        "- **Exit code**: 0 means all tests passed; any other number means something did not pass.\n"
        "- **Assertion**: the line in a test that compares the actual result with the required one."
    )
    with st.expander("Tester tools"):
        simulate_outage = st.checkbox(
            "Simulate a model service outage",
            help="Only for testing the error handler. No real model is called while this is on.",
        )

live_tab, replay_tab = st.tabs(["🔍 Live investigation", "📼 Replay a saved run"])

with live_tab:
    case_id = st.selectbox("Classroom case", list(CASE_LABELS), format_func=CASE_LABELS.get)
    st.text_area("What should Detective Dot do?", key="task", height=90)
    col_run, col_reset = st.columns(2)
    run_clicked = col_run.button("Run my buddy", type="primary", use_container_width=True)
    col_reset.button("Reset", on_click=reset, use_container_width=True)

    if run_clicked:
        task = (st.session_state["task"] or "").strip() or DEFAULT_TASK
        try:
            llm, model_name = get_llm(simulate_outage)
        except ModelUnavailable as exc:
            st.session_state["result"] = {
                "mode": "live", "status": "model_unavailable", "message": exc.message, "case_id": case_id,
                "task": task, "trace": [], "report": None, "counts": {"model_calls": 0, "tool_calls": 0},
            }
        else:
            with st.spinner("Detective Dot is investigating..."):
                st.session_state["result"] = run_buddy(
                    case_id, task, llm, load_system_prompt(), model_name=model_name
                )

    result = st.session_state.get("result")
    if result is not None:
        if result["case_id"] != case_id:
            st.info(
                f"The last result was for `{result['case_id']}`, so it is hidden. "
                "Click **Run my buddy** to investigate the selected case."
            )
        else:
            show_run(result)
            st.download_button(
                "Download this run (JSON)",
                data=json.dumps(result, indent=2),
                file_name=f"run_{result['case_id']}.json",
                mime="application/json",
                help="Save a real run to the replays/ folder of the repository to offer it as a saved replay.",
            )

with replay_tab:
    st.markdown(
        "Use this if the live model is temporarily unavailable. A replay shows an **earlier** run exactly as it "
        "was recorded. It never counts as a fresh investigation."
    )
    replays = list_replays()
    if not replays:
        st.info("No saved replay has been added yet.")
    else:
        choice = st.selectbox("Saved run", replays, format_func=lambda p: p.stem)
        if st.button("Show saved replay"):
            show_run(json.loads(choice.read_text(encoding="utf-8")), is_replay=True)
