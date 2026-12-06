"""Model adapter. The controller talks only to ModelSession; this file is the only place that knows about Gemini.

A session keeps the conversation history. Each send() is exactly one model call.
"""
import time
from dataclasses import dataclass, field

DEFAULT_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash"
REQUEST_TIMEOUT_SECONDS = 60
RETRY_WAIT_SECONDS = 3


@dataclass
class ToolCall:
    name: str
    args: dict
    call_id: str = None


@dataclass
class ModelReply:
    text: str = ""
    calls: list = field(default_factory=list)


@dataclass
class ToolResponse:
    """What we send back to the model for one ToolCall."""
    call: ToolCall
    payload: dict


class ModelError(Exception):
    """The model service could not be used. `kind` is one of: missing_key, auth, quota, timeout, unavailable."""

    def __init__(self, kind, message, code=None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.code = code  # HTTP status when known


class ModelSession:
    """Interface the controller depends on. Fake versions are used in tests."""

    model_name = "unknown"

    def send(self, text=None, tool_responses=()):
        raise NotImplementedError


class GeminiSession(ModelSession):
    """One investigation's conversation with Gemini.

    Resilience for Gemini's "high demand" outages:
    - A 503 is retried once after a short wait. A retry is the same logical model call,
      so the controller still counts it as one call.
    - If the *first* call still fails as unavailable, the session switches to the fallback
      model and starts the conversation there. After the first successful call the model is
      never switched, because the conversation history belongs to that model.
    `notes` records any retry or switch so the app can show it honestly.
    """

    def __init__(self, api_key, system_prompt, function_declarations, model=DEFAULT_MODEL,
                 fallback_model=FALLBACK_MODEL, retry_wait_seconds=RETRY_WAIT_SECONDS):
        if not api_key:
            raise ModelError("missing_key", "No Gemini API key is configured for this app.")
        from google import genai
        from google.genai import types

        self._types = types
        self.model_name = model
        self.fallback_model = fallback_model if fallback_model != model else None
        self.retry_wait_seconds = retry_wait_seconds
        self.notes = []
        self._has_succeeded = False
        # Keep a reference: if the client is garbage-collected it closes its connection
        # and the chat fails with "client has been closed".
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
        )
        self._config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(**d) for d in function_declarations
            ])],
            # Every turn must be a function call: a tool request or submit_report.
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
            # We run tools ourselves; never let the SDK execute anything.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        self._chat = self._make_chat(model)

    def _make_chat(self, model):
        return self._client.chats.create(model=model, config=self._config)

    def _send_once(self, parts):
        try:
            return self._chat.send_message(parts)
        except Exception as exc:  # noqa: BLE001 - translated into a user-facing ModelError
            raise _translate_error(exc) from exc

    def _send_with_retry(self, parts):
        try:
            return self._send_once(parts)
        except ModelError as err:
            if err.code != 503:
                raise
            self.notes.append(f"{self.model_name} was busy (HTTP 503); retried once after "
                              f"{self.retry_wait_seconds:g} s.")
            time.sleep(self.retry_wait_seconds)
            return self._send_once(parts)

    def send(self, text=None, tool_responses=()):
        t = self._types
        parts = [
            t.Part(function_response=t.FunctionResponse(
                id=r.call.call_id, name=r.call.name, response=r.payload))
            for r in tool_responses
        ]
        if text:
            parts.append(t.Part.from_text(text=text))
        try:
            resp = self._send_with_retry(parts)
        except ModelError as err:
            if self._has_succeeded or not self.fallback_model or err.kind not in ("unavailable", "timeout"):
                raise
            self.notes.append(f"{self.model_name} was unavailable ({err.message}); "
                              f"switched to {self.fallback_model}.")
            self.model_name, self.fallback_model = self.fallback_model, None
            self._chat = self._make_chat(self.model_name)
            resp = self._send_with_retry(parts)
        self._has_succeeded = True

        calls = [ToolCall(name=fc.name or "", args=dict(fc.args or {}), call_id=fc.id)
                 for fc in (resp.function_calls or [])]
        text_out = ""
        for cand in resp.candidates or []:
            for part in (cand.content.parts if cand.content else None) or []:
                if part.text and not part.thought:
                    text_out += part.text
        return ModelReply(text=text_out.strip(), calls=calls)


def _translate_error(exc):
    from google.genai import errors

    if isinstance(exc, errors.APIError):
        code = exc.code or 0
        msg = (exc.message or "").lower()
        if code == 429 or "quota" in msg or "resource_exhausted" in msg:
            return ModelError("quota", "The free Gemini quota is used up for now. Try again later or use a saved replay.", code)
        if code in (401, 403) or "api key" in msg:
            return ModelError("auth", "The app's Gemini API key was rejected.", code)
        if code == 503:
            return ModelError("unavailable", "Gemini is overloaded right now (HTTP 503, high demand). Try again shortly or use a saved replay.", code)
        if code >= 500:
            return ModelError("unavailable", f"The Gemini service had an error (HTTP {code}). Try again shortly or use a saved replay.", code)
        return ModelError("unavailable", f"The Gemini request failed (HTTP {code}).", code)
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return ModelError("timeout", f"The Gemini service did not answer within {REQUEST_TIMEOUT_SECONDS} seconds.")
    return ModelError("unavailable", f"Could not reach the Gemini service ({type(exc).__name__}).")
