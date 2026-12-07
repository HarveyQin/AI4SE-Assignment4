"""Gemini adapter: turns the Google Gen AI SDK into llm(system_prompt, messages) -> str."""

from __future__ import annotations

from agent import ModelUnavailable

DEFAULT_MODEL = "gemini-3.5-flash"  # Check that this model is free-tier eligible for your account; record the name you use.
TIMEOUT_SECONDS = 30


def make_gemini_llm(api_key: str | None, model: str = DEFAULT_MODEL):
    if not api_key:
        raise ModelUnavailable("not_configured", "No model credential is configured on the server.")
    try:
        from google import genai
        from google.genai import errors, types
    except ImportError as exc:  # dependency missing on the host
        raise ModelUnavailable("not_configured", f"The model SDK is not installed ({exc}).") from exc

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=TIMEOUT_SECONDS * 1000))
    def call(system_prompt: str, messages: list[dict]) -> str:
        contents = [types.Content(role=m["role"], parts=[types.Part(text=m["text"])]) for m in messages]
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
        except errors.ClientError as exc:
            if exc.code == 429:
                raise ModelUnavailable("quota", "The free model quota is used up for now. Try again later, or open a saved replay.") from exc
            raise ModelUnavailable("not_configured", f"The model service rejected the request (HTTP {exc.code}). Check the model name and key.") from exc
        except errors.ServerError as exc:
            raise ModelUnavailable("service", f"The model service had an error (HTTP {exc.code}). Try again shortly.") from exc
        except Exception as exc:  # timeout, network or unexpected SDK failure
            if "timeout" in type(exc).__name__.lower():
                raise ModelUnavailable("timeout", f"The model did not answer within {TIMEOUT_SECONDS} seconds.") from exc
            raise ModelUnavailable("service", f"Could not reach the model service ({type(exc).__name__}).") from exc
        return response.text or ""

    return call


def outage_llm(system_prompt: str, messages: list[dict]) -> str:
    """Used only by the 'simulate outage' tester switch, to exercise the error handler."""
    raise ModelUnavailable("service", "Simulated outage: the model service is switched off for this test.")
