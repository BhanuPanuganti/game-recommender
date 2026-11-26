# llm_utils.py — Groq API (OpenAI-compatible chat completions)
#
# Why Groq: free tier (no card required), very fast inference.
# Get a key at https://console.groq.com/keys and set it as GROQ_API_KEY
# (in .env locally, or as a Secret in the Hugging Face Space settings).
#
# Optional env vars:
#   GROQ_MODEL   — model id (default: openai/gpt-oss-20b; falls back automatically
#                  if the model isn't available to your key)
#
# Every public function can also tell you whether the text came from the LLM
# or from the template fallback (with_source=True), and why the LLM wasn't used.

import logging
import os
import re
from typing import Optional, Tuple

import requests

logger = logging.getLogger(__name__)

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# Groq moved llama-3.3-70b-versatile to Enterprise-only (regular keys get
# 404 model_not_found). GPT-OSS 20B is available on the developer/free plan.
_DEFAULT_MODEL = "openai/gpt-oss-20b"
# Tried in order if the configured model is not available to this key.
_FALLBACK_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]

_INSTRUCTIONS = ("You are a concise video game expert. Answer in plain prose, "
                 "no lists, no markdown, at most 60 words.")

# Bounded in-process cache — avoids re-calling the API for identical prompts
CACHE: dict = {}
CACHE_MAX = 2000

# Why the most recent call fell back (shown in API responses for debugging)
_last_error: Optional[str] = None
# First model that actually worked for this key (skips dead models afterwards)
_working_model: Optional[str] = None


def _get_api_key() -> Optional[str]:
    # GROQ_API_KEY is the documented name. GROK_API_KEY (old typo) is still
    # accepted so an existing Space secret with that name keeps working.
    return os.environ.get("GROQ_API_KEY") or os.environ.get("GROK_API_KEY")


def _model() -> str:
    return _working_model or os.environ.get("GROQ_MODEL", _DEFAULT_MODEL)


def llm_status() -> dict:
    """Configuration status (never includes the key itself)."""
    return {
        "provider": "groq",
        "model": _model(),
        "api_key_set": bool(_get_api_key()),
        "last_error": _last_error,
    }


def _payload(model: str, prompt: str, max_tokens: int) -> dict:
    # Instructions go in the user message: Groq advises against system prompts
    # for reasoning models.
    body = {
        "model": model,
        "messages": [{"role": "user", "content": _INSTRUCTIONS + "\n\n" + prompt[:3000]}],
        "temperature": 0.6,
        "max_completion_tokens": max_tokens,
    }
    if model.startswith("openai/gpt-oss"):
        # Reasoning tokens count toward max_completion_tokens: keep reasoning short,
        # leave headroom for it, and don't send the reasoning text back.
        body["reasoning_effort"] = "low"
        body["include_reasoning"] = False
        body["max_completion_tokens"] = max_tokens + 600
    elif model.startswith("qwen/"):
        body["reasoning_effort"] = "none"
    return body


def _error_detail(response) -> str:
    try:
        err = response.json().get("error", {})
        return err.get("code") or err.get("message", "")
    except ValueError:
        return response.text[:200]


# ─────────────────────────────────────────────
# Core Call
# ─────────────────────────────────────────────
def _call(prompt: str, max_tokens: int = 200) -> Optional[str]:
    global _last_error, _working_model
    if prompt in CACHE:
        return CACHE[prompt]

    api_key = _get_api_key()
    if not api_key:
        _last_error = "GROQ_API_KEY is not set"
        logger.warning("GROQ_API_KEY not set — using template explanation.")
        return None

    candidates = [_model()] + [m for m in _FALLBACK_MODELS if m != _model()]
    for model in candidates:
        try:
            response = requests.post(
                _GROQ_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=_payload(model, prompt, max_tokens),
                timeout=20,
            )
        except requests.exceptions.RequestException as e:
            _last_error = f"Groq unreachable ({type(e).__name__})"
            logger.warning(_last_error)
            return None

        if not response.ok:
            detail = _error_detail(response)
            _last_error = f"Groq HTTP {response.status_code} ({model}): {detail}"
            logger.warning(_last_error)
            # Model retired / not on this plan -> try the next one; anything else
            # (bad key, rate limit, ...) won't be fixed by switching models.
            if response.status_code in (400, 404) and "model" in str(detail).lower():
                continue
            return None

        try:
            choice = response.json()["choices"][0]
            text = (choice["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError, ValueError) as e:
            _last_error = f"Unexpected Groq response ({type(e).__name__})"
            logger.warning(_last_error)
            return None
        if not text:
            _last_error = f"Empty answer from {model} (finish_reason={choice.get('finish_reason')})"
            logger.warning(_last_error)
            return None

        if model != _model():
            logger.info(f"Groq model '{_model()}' unavailable — using '{model}' from now on.")
        _working_model = model
        _last_error = None
        if len(CACHE) >= CACHE_MAX:
            CACHE.pop(next(iter(CACHE)))
        CACHE[prompt] = text
        return text

    return None


# ─────────────────────────────────────────────
# Clean Output
# ─────────────────────────────────────────────
def _clean(text: Optional[str], max_chars: int = 700) -> Optional[str]:
    """
    Tidy the LLM text. Long answers are TRIMMED to whole sentences instead of
    being thrown away (the old version rejected anything over 600 chars, which
    discarded many perfectly good answers and forced the template fallback).
    """
    global _last_error
    if not text:
        return None
    text = re.sub(r"[*_#`]+", "", text)            # strip stray markdown
    text = re.sub(r"\s+", " ", text).strip()
    if len(text.split()) < 3:
        _last_error = "LLM answer too short"
        return None
    if len(text) > max_chars:
        cut = text[:max_chars]
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        text = cut[: end + 1] if end > 0 else cut.rsplit(" ", 1)[0] + "…"
    elif text[-1] not in ".!?…\"'":
        # Hit max_tokens mid-sentence: drop the unfinished sentence if there's a full one
        end = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
        if end > 0:
            text = text[: end + 1]
    return text


def _tags(t) -> list:
    return [x.strip().lower() for x in str(t or "").split(",") if x.strip()]


_GENERIC = {"action", "adventure", "indie", "casual", "singleplayer"}


# ─────────────────────────────────────────────
# Game-vs-Game Explanation  (/api/explain — By Game tab)
# ─────────────────────────────────────────────
def generate_explanation(game: dict, similar_game: dict, shared_tags: list, similarity_score: float,
                         with_source: bool = False):
    tags_a = _tags(game.get("tags", ""))
    tags_b = _tags(similar_game.get("tags", ""))
    shared = [t for t in tags_a if t in set(tags_b)]          # keep game A's tag order
    strong_tags = [t for t in shared if t not in _GENERIC]

    prompt = f"""A player liked "{game['title']}" and we recommended "{similar_game['title']}".
In 2-3 sentences, explain why someone who enjoyed the first game would enjoy the second.
Mention at least one concrete gameplay mechanic or player experience they share.

Game A: {game['title']}
Tags: {", ".join(tags_a[:10])}
Description: {str(game.get('description', ''))[:250]}

Game B: {similar_game['title']}
Tags: {", ".join(tags_b[:10])}
Description: {str(similar_game.get('description', ''))[:250]}

Shared tags: {", ".join(strong_tags[:6]) or "few — the match is based on overall description and themes"}

Be specific. Avoid generic praise."""

    result = _clean(_call(prompt, max_tokens=200))
    if result:
        return (result, "llm") if with_source else result

    if strong_tags:
        top = ", ".join(strong_tags[:3])
        text = (f"Both '{game['title']}' and '{similar_game['title']}' emphasize {top}, "
                f"so they offer a similar style of play.")
    elif shared:
        text = "These games share overlapping gameplay elements and pacing, making them feel similar to play."
    else:
        text = (f"'{game['title']}' and '{similar_game['title']}' have closely matching descriptions "
                f"and themes, even though their tags differ.")
    return (text, "fallback") if with_source else text


# ─────────────────────────────────────────────
# Vibe / Genre Explanation  (/api/explain_vibe — Vibe + Genre tabs)
# ─────────────────────────────────────────────
def generate_vibe_explanation(query: str, game: dict, with_source: bool = False):
    """Explain why a game matches a vibe/genre search query.
    Never uses the raw query string as a game title in the fallback."""
    tags = _tags(game.get("tags", ""))
    strong_tags = [t for t in tags if t not in _GENERIC]
    title = game.get("title", "This game")

    if query.strip():
        ask = (f'A user searched for games matching: "{query}"\n'
               f"In 2 sentences, explain why this game fits what the user was looking for. "
               f"Be specific about gameplay or mood. Do not repeat the search query verbatim.")
    else:
        # No search context (e.g. a discovery card) — still give a useful answer
        ask = "In 2 sentences, explain what makes this game worth playing and who it suits."

    prompt = f"""{ask}

Game: {title}
Tags: {", ".join(tags[:10])}
Description: {str(game.get("description", ""))[:250]}"""

    result = _clean(_call(prompt, max_tokens=160))
    if result:
        return (result, "llm") if with_source else result

    if strong_tags:
        text = f"{title} is a strong match thanks to its emphasis on {', '.join(strong_tags[:3])}, which aligns closely with your search."
    elif tags:
        text = f"{title} fits your search with its {', '.join(tags[:3])} gameplay."
    else:
        text = f"{title} was surfaced as a close semantic match based on its overall design and gameplay style."
    return (text, "fallback") if with_source else text


# ─────────────────────────────────────────────
# Query Refinement — not wired into vibe search (FeatureExtractor cleans queries)
# ─────────────────────────────────────────────
def refine_query(raw_query: str) -> str:
    if not raw_query.strip():
        return raw_query

    words = raw_query.lower().split()
    stopwords = {"game", "like", "with", "that", "and", "the", "a", "i", "want", "something", "very"}
    keywords = [w for w in words if w not in stopwords]

    cleaned = " ".join(keywords[:12])
    if not cleaned.strip():
        return raw_query

    if len(words) > 6 and len(keywords) < 3:
        prompt = f"Convert this into a concise game search query:\n\n{raw_query}\n\nOnly output the cleaned query."
        result = _clean(_call(prompt, max_tokens=60))
        if result:
            return result

    return cleaned
