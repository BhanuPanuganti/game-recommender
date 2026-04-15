# llm_utils.py — Production-ready (Gemini + Cache + Safe)

import os
import requests
import logging
from typing import Optional

logger = logging.getLogger(__name__)

def get_api_key():
    return os.environ.get("GEMINI_API_KEY")

# Global cache (important)
CACHE = {}


# ─────────────────────────────────────────────
# 🔹 Core Call (with caching)
# ─────────────────────────────────────────────
def _call(prompt: str, max_tokens: int = 200) -> Optional[str]:

    # Check cache first
    if prompt in CACHE:
        return CACHE[prompt]

    api_key = get_api_key()

    if not api_key:
        logger.warning("GEMINI_API_KEY not set — skipping LLM call.")
        return None

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"

    try:
        response = requests.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt[:3000]}]}],
                "generationConfig": {
                    "temperature": 0.4,
                    "maxOutputTokens": max_tokens,
                },
            },
            timeout=5,
        )

        response.raise_for_status()
        data = response.json()

        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()

        # 🔥 Store in cache
        CACHE[prompt] = text

        return text

    except requests.exceptions.RequestException as e:
        logger.warning(f"Gemini API unreachable: {e}")
        return None


# ─────────────────────────────────────────────
# 🔹 Clean Output
# ─────────────────────────────────────────────
def _clean(text: Optional[str]) -> Optional[str]:
    if not text:
        return None

    text = text.strip().replace("\n", " ")

    if len(text.split()) < 3:
        return None

    if len(text) > 600:
        return None

    return text


# ─────────────────────────────────────────────
# 🔹 Explanation (ON-DEMAND ONLY)
# ─────────────────────────────────────────────
def generate_explanation(game, similar_game, shared_tags, similarity_score):

    def clean(tags):
        return [t.strip().lower() for t in str(tags).split(",") if t.strip()]

    tags_a = clean(game.get("tags", ""))
    tags_b = clean(similar_game.get("tags", ""))

    shared = list(set(tags_a) & set(tags_b))

    # 🔥 remove weak/generic tags to identify the interesting signal
    generic = {"action", "adventure", "indie", "casual"}
    strong_tags = [t for t in shared if t not in generic]

    # 🎯 CALL LLM whenever we have meaningful game data — even if no tags overlap.
    # Games can be semantically similar without sharing genre tags (e.g. similar
    # atmosphere, pacing, narrative style). The LLM uses descriptions + all tags
    # to explain the connection, not just the overlap.
    prompt = f"""Explain why these two games are similar in 2–3 sentences.
Mention at least one concrete gameplay mechanic or player experience they share.

Game A: {game['title']}
Tags: {", ".join(tags_a[:8])}
Description: {str(game.get('description', ''))[:150]}

Game B: {similar_game['title']}
Tags: {", ".join(tags_b[:8])}
Description: {str(similar_game.get('description', ''))[:150]}

{f"Shared elements: {', '.join(strong_tags[:5])}" if strong_tags else f"Similarity score: {round(similarity_score, 2)} (semantic similarity, tags may differ)"}

Focus on gameplay mechanics, player experience, and genre. Be specific. Avoid generic statements like 'both are great games'."""

    result = _call(prompt, max_tokens=150)
    result = _clean(result)

    if result:
        return result

    # 🔁 TEMPLATE FALLBACK — only reached if LLM call fails or is filtered
    if strong_tags:
        top = ", ".join(strong_tags[:3])
        return (
            f"Both '{game['title']}' and '{similar_game['title']}' emphasize {top}, "
            f"resulting in similar gameplay mechanics and player experience."
        )

    if shared:
        return (
            f"These games share overlapping gameplay elements and pacing, making them feel similar to play."
        )

    return (
        f"While different in theme, '{game['title']}' and '{similar_game['title']}' offer "
        f"a comparable player experience based on their overall design and gameplay style."
    )
# ─────────────────────────────────────────────
# 🔹 Query Refinement (MOSTLY LOCAL)
# ─────────────────────────────────────────────
def refine_query(raw_query: str) -> str:

    if not raw_query.strip():
        return raw_query

    words = raw_query.lower().split()

    # 🔥 remove filler words
    stopwords = {
        "game", "like", "with", "that", "and", "the",
        "a", "i", "want", "something", "very"
    }

    keywords = [w for w in words if w not in stopwords]

    # 🔥 local first — fall back to raw_query if all words were stopwords
    cleaned = " ".join(keywords[:12])
    if not cleaned.strip():
        return raw_query

    # 🔥 only call API for complex queries
    if len(words) > 6 and len(keywords) < 3:

        prompt = f"""
Convert this into a concise game search query:

{raw_query}

Only output the cleaned query.
"""

        result = _call(prompt, max_tokens=60)
        result = _clean(result)

        if result:
            return result

    return cleaned