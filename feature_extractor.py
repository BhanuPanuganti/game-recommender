"""
feature_extractor.py — Keyword-Based Steam Feature Extraction
==============================================================
Parses a natural language vibe query and extracts:
  1. steam_features  — steam feature tags implied by the query
  2. clean_query     — query with feature words stripped, leaving genre/mood content

Zero latency, zero API cost, zero external dependencies.

Why not LLM: ~85% of real queries contain no steam feature keywords at all
("dark souls like", "cozy farming game", etc.), so the LLM was paying per-call
to extract nothing. A keyword matcher handles the cases that actually matter
(co-op, pvp, VR, free-to-play) instantly.

Example:
  Input:  "dark atmospheric co-op RPG with friends"
  Output: {
      "steam_features": ["co-op"],
      "clean_query": "dark atmospheric RPG",
      "method": "keyword"
  }
"""

import re


# Keyword groups -> feature names they imply.
# Feature names are the keys of data_loader.FEATURE_TOKENS, which matches them
# against BOTH a game's tags and its steam_features.
_FEATURE_RULES = [
    # Co-op
    (["co-op", "coop", "co op", "cooperative", "with friends", "play together",
      "2 player", "2player", "two player"],
     ["co-op"]),

    (["online co", "online coop", "online co-op", "play online together"],
     ["co-op", "online-co-op"]),

    (["couch co", "couch coop", "local co-op", "local coop", "local co", "split screen co",
      "sofa co", "same screen"],
     ["co-op", "local-co-op"]),

    # PvP / competitive
    (["pvp", "player vs player", "player versus player", "competitive multiplayer",
      "versus mode", "fight other players"],
     ["pvp"]),

    # General multiplayer
    (["multiplayer", "multi-player", "multi player", "play with others",
      "online multiplayer"],
     ["multiplayer"]),

    # Split screen / couch
    (["split screen", "splitscreen", "split-screen", "local multiplayer",
      "same couch", "same tv"],
     ["split-screen"]),

    # MMO
    (["mmo", "massively multiplayer", "massive multiplayer", "mmorpg"],
     ["mmo"]),

    # Free to play
    (["free to play", "free-to-play", "f2p", "free game", "no cost", "costs nothing",
      "play for free"],
     ["free-to-play"]),

    # VR
    (["vr", "virtual reality", "oculus", "vr headset", "meta quest", "htc vive",
      "valve index", "psvr"],
     ["vr"]),

    # Early access
    (["early access", "in development", "still in dev", "game preview"],
     ["early-access"]),

    # Gamepad support
    (["controller", "gamepad", "joystick", "control pad"],
     ["controller"]),

    # Singleplayer (explicit)
    (["single player", "singleplayer", "single-player", "solo game", "play alone",
      "solo only"],
     ["singleplayer"]),

    # Mods
    (["mods", "modding", "moddable", "steam workshop", "mod support"],
     ["mods"]),
]

# Phrases to strip from the clean query (order matters — longest first)
_STRIP_PHRASES = [
    "massively multiplayer", "massive multiplayer",
    "online co-op", "online coop", "online co op",
    "local co-op", "local coop", "local co op",
    "couch co-op", "couch coop", "couch co op",
    "split-screen co-op", "split screen co-op",
    "split screen", "splitscreen", "split-screen",
    "free-to-play", "free to play",
    "virtual reality", "vr headset", "meta quest", "htc vive", "valve index",
    "single-player", "single player", "singleplayer",
    "multiplayer", "multi-player", "multi player",
    "co-op", "coop", "co op",
    "cooperative", "with friends", "play together", "play online together",
    "play with others", "play alone", "play for free",
    "player vs player", "player versus player",
    "competitive multiplayer",
    "early access", "in development", "still in dev", "game preview",
    "steam workshop", "mod support",
    "controller support", "gamepad support", "controller", "gamepad", "joystick",
    "mmorpg", "mmo",
    "pvp", "f2p", "vr",
    "solo game", "solo only",
    "mods", "modding", "moddable",
]


class FeatureExtractor:
    """
    Extracts Steam feature constraints from a natural language vibe query
    using keyword matching. Fast, free, and handles the cases that matter.
    """

    def extract(self, query: str) -> dict:
        """
        Parse a vibe query and return extracted features + cleaned query.

        Returns:
            {
                "steam_features": ["co-op", "online-co-op"],  # may be empty
                "clean_query": "dark atmospheric RPG",
                "method": "keyword"
            }
        """
        if not query.strip():
            return {"steam_features": [], "clean_query": query, "method": "keyword"}

        q_lower = query.lower()
        features = []

        for triggers, tags in _FEATURE_RULES:
            if any(re.search(r"\b" + re.escape(t) + r"\b", q_lower) for t in triggers):
                for tag in tags:
                    if tag not in features:
                        features.append(tag)

        # Strip matched feature phrases using word boundaries to avoid partial word removal
        clean = query
        for phrase in _STRIP_PHRASES:
            clean = re.sub(r"\b" + re.escape(phrase) + r"\b", "", clean, flags=re.IGNORECASE)

        # Collapse leftover whitespace/punctuation, then drop connectors left
        # dangling at either end by stripping ("rpg with" -> "rpg").
        clean = re.sub(r"\s+", " ", clean)
        clean = re.sub(r"\s+([,.!?])", r"\1", clean).strip(" ,.-")
        connector = r"(on|with|for|in|and|a|an|that|has|have)"
        prev = None
        while prev != clean:
            prev = clean
            clean = re.sub(r"\b" + connector + r"\s*$", "", clean, flags=re.IGNORECASE).strip(" ,.-")
            clean = re.sub(r"^" + connector + r"\b\s*", "", clean, flags=re.IGNORECASE).strip(" ,.-")

        if not clean:
            clean = query

        return {
            "steam_features": features,
            "clean_query": clean,
            "method": "keyword",
        }
