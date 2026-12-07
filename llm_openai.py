"""OpenAI adapter: turns the OpenAI Python SDK into llm(system_prompt, messages) -> str."""

from __future__ import annotations

from agent import ModelUnavailable

DEFAULT_MODEL = "gpt-5.4-mini"  # Override with OPENAI_MODEL in secrets; record the name you use.
TIMEOUT_SECONDS = 60

# The controller stores model turns with role "model"; OpenAI calls that role "assistant".
_ROLES = {"user": "user", "model": "assistant", "assistant": "assistant"}


def make_openai_llm(api_key: str | None, model: str = DEFAULT_MODEL):
    if not api_key:
        raise ModelUnavailable("not_configured", "No model credential is configured on the server.")
    try:
        import openai
    except ImportError as exc:  # dependency missing on the host
        raise ModelUnavailable("not_configured", f"The model SDK is not installed ({exc}).") from exc

    client = openai.OpenAI(api_key=api_key, timeout=TIMEOUT_SECONDS, max_retries=1)

    def call(system_prompt: str, messages: list[dict]) -> str:
        chat = [{"role": "system", "content": system_prompt}]
        chat += [{"role": _ROLES.get(m["role"], "user"), "content": m["text"]} for m in messages]
        try:
            response = client.chat.completions.create(
                model=model,
                messages=chat,
                response_format={"type": "json_object"},
            )
        except openai.RateLimitError as exc:
            raise ModelUnavailable("quota", "The model quota or rate limit is used up for now. Try again later, or open a saved replay.") from exc
        except openai.APITimeoutError as exc:
            raise ModelUnavailable("timeout", f"The model did not answer within {TIMEOUT_SECONDS} seconds.") from exc
        except openai.InternalServerError as exc:
            raise ModelUnavailable("service", f"The model service had an error (HTTP {exc.status_code}). Try again shortly.") from exc
        except openai.APIStatusError as exc:  # 400/401/403/404 etc.: bad key, model name or request
            raise ModelUnavailable("not_configured", f"The model service rejected the request (HTTP {exc.status_code}). Check the model name and key.") from exc
        except Exception as exc:  # network or unexpected SDK failure
            raise ModelUnavailable("service", f"Could not reach the model service ({type(exc).__name__}).") from exc
        return response.choices[0].message.content or ""

    return call


def outage_llm(system_prompt: str, messages: list[dict]) -> str:
    """Used only by the 'simulate outage' tester switch, to exercise the error handler."""
    raise ModelUnavailable("service", "Simulated outage: the model service is switched off for this test.")
