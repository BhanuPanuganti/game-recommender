"""
data_loader.py — Data Loading Utilities
=========================================
Shared utilities for loading, searching, and filtering game data.
"""

import logging
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_cache: dict = {}


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure unified column names regardless of which stage produced the file.
    """
    rename = {}
    if "app_id" in df.columns and "game_id" not in df.columns:
        rename["app_id"] = "game_id"
    if "price_final" in df.columns and "price" not in df.columns:
        rename["price_final"] = "price"
    if rename:
        df = df.rename(columns=rename)

    for col in ["title", "description", "tags"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    return df.reset_index(drop=True)


def load_metadata(filepath: str, use_cache: bool = True) -> pd.DataFrame:
    key = f"meta|{filepath}"
    if use_cache and key in _cache:
        return _cache[key]

    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    df = pd.read_csv(filepath, low_memory=False)
    df = normalize_schema(df)

    if use_cache:
        _cache[key] = df

    logger.info(f"Loaded {len(df)} games from {filepath}")
    return df


def load_embeddings(filepath: str, use_cache: bool = True) -> np.ndarray:
    key = f"emb|{filepath}"
    if use_cache and key in _cache:
        return _cache[key]

    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    embs = np.load(filepath)
    logger.info(f"Loaded embeddings {embs.shape} from {filepath}")

    if use_cache:
        _cache[key] = embs

    return embs


def get_game_by_id(df: pd.DataFrame, game_id: int) -> Optional[dict]:
    matches = df[df["game_id"] == game_id]
    if matches.empty:
        return None
    row = matches.iloc[0].to_dict()
    return {k: (None if (isinstance(v, float) and v != v) else v) for k, v in row.items()}


def get_game_index(df: pd.DataFrame, game_id: int) -> Optional[int]:
    matches = df.index[df["game_id"] == game_id].tolist()
    return matches[0] if matches else None


def _normalize_for_search(text: str) -> str:
    """
    Normalize text for search matching by lowercasing and collapsing
    punctuation differences.

    Handles common search mismatches:
      "counter strike"  -> "counter strike"  (matches "Counter-Strike")
      "half life"       -> "half life"        (matches "Half-Life")
      "garrys mod"      -> "garrys mod"       (matches "Garry's Mod")
      "blood and wine"  -> "blood and wine"   (matches "Blood & Wine")

    Both the query and stored titles are normalised the same way before
    comparison, so the original title is never modified.
    """
    text = text.lower()
    # Replace punctuation/special chars that users commonly omit with a space
    text = re.sub(r"[-–_:;'\".,&]", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def search_games(df: pd.DataFrame, query: str, top_n: int = 15) -> pd.DataFrame:
    """
    Search games by title with punctuation-normalised matching.

    Returns up to top_n results, sorted by user_reviews descending so the
    most prominent titles appear first in the dropdown.
    """
    if not query.strip():
        return df.head(top_n)

    norm_query = _normalize_for_search(query)

    # Build a normalised title series for matching (not stored, just for comparison)
    norm_titles = df["title"].apply(_normalize_for_search)
    mask = norm_titles.str.contains(re.escape(norm_query), na=False)

    results = df[mask].copy()

    # Sort by review count so popular games surface first in the dropdown
    if "user_reviews" in results.columns:
        results = results.sort_values("user_reviews", ascending=False)

    return results.head(top_n)


# ── Game Feature Filters ───────────────────────────────────────────────────────
#
# Features (co-op, PvP, VR, ...) can come from two columns:
#   steam_features — Steam's official category flags (from steam_tags.json; may be EMPTY)
#   tags           — community tags, which also carry most of these features
# A game has a feature if ANY of the feature's tokens appears in EITHER column.
# Tokens are matched exactly (after splitting on commas), not as substrings.

FEATURE_TOKENS: Dict[str, set] = {
    "singleplayer":  {"singleplayer", "single-player"},
    "multiplayer":   {"multiplayer", "multi-player", "local-multiplayer", "massively-multiplayer",
                      "asynchronous-multiplayer", "mmo", "mmorpg", "co-op", "online-co-op",
                      "local-co-op", "lan-co-op", "pvp", "online-pvp", "lan-pvp"},
    "co-op":         {"co-op", "online-co-op", "local-co-op", "lan-co-op", "co-op-campaign",
                      "shared/split-screen-co-op"},
    "online-co-op":  {"online-co-op"},
    "local-co-op":   {"local-co-op", "shared/split-screen-co-op"},
    "pvp":           {"pvp", "online-pvp", "lan-pvp", "shared/split-screen-pvp"},
    "split-screen":  {"split-screen", "shared/split-screen", "shared/split-screen-co-op",
                      "shared/split-screen-pvp", "local-multiplayer", "4-player-local"},
    "mmo":           {"mmo", "mmorpg", "massively-multiplayer"},
    "free-to-play":  {"free-to-play"},
    "early-access":  {"early-access"},
    "vr":            {"vr", "vr-supported", "vr-only", "vr-support", "asymmetric-vr"},
    "controller":    {"controller", "full-controller-support", "partial-controller-support"},
    "mods":          {"moddable", "mod", "steam-workshop"},
}

# API filter keys (bool flags in the "filters" object) -> feature name
STEAM_FEATURE_FILTERS = {
    "singleplayer": "singleplayer",
    "multiplayer":  "multiplayer",
    "co_op":        "co-op",
    "pvp":          "pvp",
    "online_co_op": "online-co-op",
    "local_co_op":  "local-co-op",
    "split_screen": "split-screen",
    "mmo":          "mmo",
    "free_to_play": "free-to-play",
    "early_access": "early-access",
    "vr":           "vr",
    "controller":   "controller",
    "mods":         "mods",
}


def game_tokens(tags, steam_features) -> set:
    """All lowercase tokens from a game's tags + steam_features."""
    out = set()
    for col in (tags, steam_features):
        if col is None or (isinstance(col, float) and col != col):
            continue
        out.update(t.strip().lower() for t in str(col).split(",") if t.strip())
    return out


def has_feature(tokens: set, feature: str) -> bool:
    return bool(tokens & FEATURE_TOKENS.get(feature, {feature}))


def feature_masks(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Precompute a boolean mask per feature over the whole catalog."""
    toks = [game_tokens(t, f) for t, f in zip(df.get("tags", [""] * len(df)),
                                               df.get("steam_features", [""] * len(df)))]
    return {f: np.fromiter((bool(t & ft) for t in toks), dtype=bool, count=len(toks))
            for f, ft in FEATURE_TOKENS.items()}


def apply_filters(df: pd.DataFrame, results: List[dict], filters: Optional[dict]) -> List[dict]:
    """
    Filter recommendation results against metadata.

    Supported filter keys:
        min_rating    float   (0-5)
        max_price     float
        tags          list[str]  — game must contain at least one of these genre tags
        min_year      int
        max_year      int
        platform      str     "Windows" / "Mac" / "Linux"

        Feature flags (bool) — matched against tags AND steam_features:
        singleplayer, multiplayer, co_op, pvp, online_co_op, local_co_op,
        split_screen, mmo, free_to_play, early_access, vr, controller, mods
    """
    if not filters:
        return results

    filtered = []
    for r in results:
        game = get_game_by_id(df, r["game_id"])
        if game is None:
            continue

        ok = True

        if "min_rating" in filters:
            if float(game.get("rating") or 0) < filters["min_rating"]:
                ok = False

        if ok and "max_price" in filters:
            if float(game.get("price") or 0) > filters["max_price"]:
                ok = False

        if ok and "tags" in filters:
            game_tags = str(game.get("tags", "")).lower()
            if not any(t.lower() in game_tags for t in filters["tags"]):
                ok = False

        if ok and "min_year" in filters:
            if int(game.get("release_year") or 0) < filters["min_year"]:
                ok = False

        if ok and "max_year" in filters:
            if int(game.get("release_year") or 9999) > filters["max_year"]:
                ok = False

        if ok and "platform" in filters:
            plat = str(game.get("platform", "")).lower()
            if filters["platform"].lower() not in plat:
                ok = False

        if ok:
            toks = game_tokens(game.get("tags"), game.get("steam_features"))
            for filter_key, feature in STEAM_FEATURE_FILTERS.items():
                if filters.get(filter_key) is True and not has_feature(toks, feature):
                    ok = False
                    break

        if ok:
            filtered.append(r)

    return filtered
