"""Raw Groq API call. Library glue — auth, request/response plumbing only.

Deliberately NOT here: retry loops, malformed-JSON repair, or validation of
the response. That reliability handling is component 2 (LangGraph state/retry
design) and belongs in pipeline/stages/s3_score.py. This module fires one
request and hands back whatever came back, raw.

Rubric/prompt text is not written here either — pass it in as `prompt`.
"""

from groq import Groq

from pipeline.config import GROQ_API_KEY, GROQ_MODEL, GROQ_TEMPERATURE

_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set — check env/.env")
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def score_call(prompt: str, system: str | None = None) -> dict:
    """Fire one Groq chat completion call with JSON-object output.

    Returns {"content": <raw response string>, "usage": {...}}.
    Does not parse or validate `content` as JSON — the caller does that.
    """
    client = _get_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=GROQ_TEMPERATURE,
        response_format={"type": "json_object"},
    )

    choice = response.choices[0]
    return {
        "content": choice.message.content,
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        },
    }
