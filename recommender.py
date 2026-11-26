"""
recommender.py — Core Recommendation Engine
=============================================
Handles similar-game recommendations, genre search, and vibe search.

Uses brute-force dot-product similarity on the raw (un-normalised) embeddings, as the
multi-qa-*-dot-v1 model is trained for. At ~44k × 768 this is a few ms per query with
numpy, so FAISS isn't needed at this catalog size. Scores are raw dot products, NOT 0-1.

Dataset columns:
  game_id, title, tags, description, rating (0-5), rating_label,
  positive_ratio, price, release_year, user_reviews, discount,
  steam_deck, platform, steam_features
"""

import logging
import math
import os
import re
from difflib import SequenceMatcher
from typing import List, Optional

import numpy as np
import pandas as pd

import data_loader

logger = logging.getLogger(__name__)


class GameRecommender:
    def __init__(
        self,
        embeddings_path: str = "embeddings.npy",
        metadata_path: str = "games_enriched_raw.csv",
        embedding_model: str = "sentence-transformers/multi-qa-mpnet-base-dot-v1",
    ):
        self.embeddings_path = embeddings_path
        self.metadata_path = metadata_path
        self.embedding_model_name = embedding_model

        self.df: Optional[pd.DataFrame] = None
        self.embeddings: Optional[np.ndarray] = None
        self._vibe_model = None

        self._load()

    # ── Load ──────────────────────────────────────────────────────────────────

    def _load(self):
        self.df = data_loader.load_metadata(self.metadata_path)
        self.embeddings = data_loader.load_embeddings(self.embeddings_path)

        # Per-feature boolean masks (co-op, pvp, vr, ...) built from tags + steam_features
        self._feature_masks = data_loader.feature_masks(self.df)

        # Removed L2 Normalization here! We use raw dot-product for the multi-qa model.
        # self.embeddings is kept exactly as it was saved.

        # Pre-load the vibe model at startup so the first /api/vibe request
        # isn't penalised with a ~6s cold-start (especially important under gunicorn
        # where multiple workers would otherwise each cold-load on their first request).
        try:
            from sentence_transformers import SentenceTransformer
            self._vibe_model = SentenceTransformer(self.embedding_model_name)
            logger.info(f"Vibe model pre-loaded at startup: {self.embedding_model_name}")
        except ImportError:
            logger.warning("sentence-transformers not installed — vibe search will load model on first use.")
            self._vibe_model = None

        logger.info(f"Recommender ready: {len(self.df)} games, dim={self.embeddings.shape[1]}")

    # ── Internal ──────────────────────────────────────────────────────────────

    def _row_idx(self, game_id: int) -> Optional[int]:
        return data_loader.get_game_index(self.df, game_id)

    def _search(self, query_emb: np.ndarray, k: int) -> List[tuple]:
        """Brute-force dot product similarity. Fast enough at 40k games."""
        q = query_emb.reshape(1, -1).astype(np.float32)
        sims = (self.embeddings @ q.T).flatten()
        top = np.argsort(sims)[::-1][:k]
        return [(int(i), float(sims[i])) for i in top]

    def _search_within(self, query_emb: np.ndarray, indices: list, k: int) -> List[tuple]:
        """Brute-force dot product similarity restricted to a subset of indices."""
        if not indices:
            return []
        idx_arr = np.array(indices, dtype=np.int64)
        sims = self.embeddings[idx_arr] @ query_emb.astype(np.float32)
        top_k = min(k, len(sims))
        top_local = np.argsort(sims)[::-1][:top_k]
        return [(int(idx_arr[i]), float(sims[i])) for i in top_local]

    def _format(self, raw: List[tuple], exclude_idx: Optional[int], k: int) -> List[dict]:
        """Convert raw (index, score) pairs into result dicts."""
        results = []
        for idx, score in raw:
            if idx == exclude_idx or idx < 0 or idx >= len(self.df):
                continue
            row = self.df.iloc[int(idx)]
            results.append({
                "rank":             len(results) + 1,
                "game_id":          int(row["game_id"]),
                "title":            str(row["title"]),
                "tags":             str(row.get("tags", "")),
                "tag_count":        len([t for t in str(row.get("tags", "")).split(",") if t.strip()]),
                "rating":           float(row.get("rating") or 0),
                "rating_label":     str(row.get("rating_label", "")),
                "positive_ratio":   int(row.get("positive_ratio") or 0),
                "price":            float(row.get("price") or 0),
                "release_year":     int(row.get("release_year") or 0),
                "user_reviews":     int(row.get("user_reviews") or 0),
                "discount":         float(row.get("discount") or 0),
                "platform":         str(row.get("platform", "")),
                "steam_features":   str(row.get("steam_features", "")),
                "description":      str(row.get("description", ""))[:200],
                # Since dot product scores can go above 1.0, we just pass the raw score
                "similarity_score": round(float(score), 4),
            })
            if len(results) >= k:
                break
        return results

    # ── Public API ────────────────────────────────────────────────────────────

    def get_recommendations(
        self,
        game_id: int,
        k: int = 10,
        min_score: float = 0.0,  # Note: min_score thresholds might need tweaking for dot product
        filters: Optional[dict] = None,
    ) -> List[dict]:
        """Get k similar games by game_id using dot product similarity."""
        idx = self._row_idx(game_id)
        if idx is None:
            logger.warning(f"game_id {game_id} not found.")
            return []
        # Filters are applied after retrieval, so fetch a much bigger candidate pool
        # when they're set — otherwise a strict filter leaves only a few results.
        pool = k * 4 if not filters else max(k * 100, 1000)
        raw = self._search(self.embeddings[idx], pool)
        results = self._format(raw, exclude_idx=idx, k=pool)
        if min_score:
            results = [r for r in results if r["similarity_score"] >= min_score]
        if filters:
            results = data_loader.apply_filters(self.df, results, filters)
        return results[:k]

    def get_similar_games(self, game_name: str, k: int = 10, filters: Optional[dict] = None) -> List[dict]:
        """Find similar games by fuzzy name match. Uses search_games for fast candidate lookup."""
        # Fast: punctuation-normalised title search over full catalog
        candidates = data_loader.search_games(self.df, game_name, top_n=10)
        if candidates.empty:
            return []

        # Among candidates, pick the best fuzzy match
        query_lower = game_name.lower()
        best_id, best_score = None, 0.0
        for _, row in candidates.iterrows():
            title = str(row["title"]).lower()
            score = SequenceMatcher(None, query_lower, title).ratio()
            if query_lower in title:
                score = max(score, 0.85)
            if score > best_score:
                best_score = score
                best_id = row["game_id"]

        if best_id is None:
            return []

        matched = self.df[self.df["game_id"] == best_id].iloc[0]["title"]
        logger.info(f"Matched '{game_name}' -> '{matched}' ({best_score:.2f})")
        return self.get_recommendations(best_id, k=k, filters=filters)

    def find_similar_by_name(self, query: str, k: int = 10) -> List[dict]:
        return self.get_similar_games(query, k=k)

    def find_similar_games(self, game_id: int, k: int = 10) -> List[dict]:
        return self.get_recommendations(game_id, k=k)

    # ── Genre Search ──────────────────────────────────────────────────────────

    def genre_search(self, genre: str, k: int = 20, filters: Optional[dict] = None) -> List[dict]:
        """
        Search games by genre tag(s), sorted by quality score.

        Scoring: positive_ratio * log(user_reviews + 1)
        Supports comma-separated genres. AND logic first, OR fallback.
        Only each game's first 5 tags are matched (Steam orders tags by votes, so
        these are the tags that best describe the game).
        """
        # Stored tags are lowercase and hyphenated ("open-world"), so normalise the
        # user's input the same way ("Open World" -> "open-world").
        genres = [re.sub(r"\s+", "-", g.strip().lower()) for g in genre.split(",") if g.strip()]
        if not genres:
            return []

        def get_top_tags(tags_str):
            return [t.strip() for t in str(tags_str).lower().split(",")][:5]

        df = self.df.copy()
        df["_top_tags"] = df["tags"].fillna("").apply(get_top_tags)

        and_mask = df["_top_tags"].apply(lambda tags: all(g in tags for g in genres))
        pool = df[and_mask].copy()

        if len(pool) < 3 and len(genres) > 1:
            or_mask = df["_top_tags"].apply(lambda tags: any(g in tags for g in genres))
            pool = df[or_mask].copy()

        if pool.empty:
            return []

        pool["_score"] = (
            pool["positive_ratio"].fillna(0).astype(float) *
            pool["user_reviews"].fillna(0).astype(float).apply(lambda x: math.log(x + 1))
        )
        pool = pool.sort_values("_score", ascending=False).head(k)

        results = []
        for rank, (_, row) in enumerate(pool.iterrows(), 1):
            results.append({
                "rank":           rank,
                "game_id":        int(row["game_id"]),
                "title":          str(row["title"]),
                "tags":           str(row.get("tags", "")),
                "tag_count":      len([t for t in str(row.get("tags", "")).split(",") if t.strip()]),
                "rating":         float(row.get("rating") or 0),
                "rating_label":   str(row.get("rating_label", "")),
                "positive_ratio": int(row.get("positive_ratio") or 0),
                "price":          float(row.get("price") or 0),
                "release_year":   int(row.get("release_year") or 0),
                "user_reviews":   int(row.get("user_reviews") or 0),
                "discount":       float(row.get("discount") or 0),
                "platform":       str(row.get("platform", "")),
                "steam_features": str(row.get("steam_features", "")),
                "description":    str(row.get("description", ""))[:200],
                "quality_score":  round(float(row["_score"]), 2),
            })

        if filters:
            results = data_loader.apply_filters(self.df, results, filters)

        # Re-number ranks after filtering
        for i, r in enumerate(results, 1):
            r["rank"] = i

        return results

    # ── Vibe Search ───────────────────────────────────────────────────────────

    def vibe_search(self, description: str, k: int = 10, filters: Optional[dict] = None) -> List[dict]:
        """
        Semantic search: describe what you want in plain language.

        Pipeline:
        1. Keyword-based feature extraction — finds co-op, pvp, vr, free-to-play
           etc. in the query and strips them out to get a clean semantic query.
        2. Build candidate pool filtered by extracted features (AND → OR → full
           catalog fallback based on pool size).
        3. Embed the clean query and search by dot product similarity within the pool.
        4. Apply any additional filters.
        """
        from feature_extractor import FeatureExtractor

        extraction = FeatureExtractor().extract(description)
        steam_features = extraction["steam_features"]
        clean_query    = extraction["clean_query"]

        # FeatureExtractor strips steam-feature keywords (co-op, pvp, VR etc.)
        # and returns the clean semantic query. The sentence-transformer handles
        # the rest — no LLM refinement needed here.

        logger.info(
            f"Vibe: '{description}' | features: {steam_features} | "
            f"clean: '{clean_query}'"
        )

        # Build candidate pool
        MIN_POOL = 50
        candidate_indices = None
        filter_mode = "none"

        if steam_features:
            and_indices = self._filter_by_features(steam_features, mode="and")
            if len(and_indices) >= MIN_POOL:
                candidate_indices = and_indices
                filter_mode = "and"
                logger.info(f"AND pool: {len(and_indices)} games.")
            else:
                or_indices = self._filter_by_features(steam_features, mode="or")
                if len(or_indices) >= MIN_POOL:
                    candidate_indices = or_indices
                    filter_mode = "or"
                    logger.info(f"OR pool: {len(or_indices)} games.")
                else:
                    logger.info("Pool too small — using full catalog.")

        # Embed clean query
        if self._vibe_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._vibe_model = SentenceTransformer(self.embedding_model_name)
                logger.info(f"Vibe model loaded: {self.embedding_model_name}")
            except ImportError:
                raise ImportError("pip install sentence-transformers")

        # Removed normalization here to preserve vector magnitude!
        q_emb = self._vibe_model.encode(
            [clean_query], normalize_embeddings=False
        )[0].astype(np.float32)

        # Search
        pool = k * 3 if not filters else max(k * 100, 1000)
        if candidate_indices is not None:
            raw = self._search_within(q_emb, candidate_indices, pool)
        else:
            raw = self._search(q_emb, pool)

        results = self._format(raw, exclude_idx=None, k=pool)

        for r in results:
            r["filter_mode"]       = filter_mode
            r["extracted_features"] = steam_features
            r["clean_query"]       = clean_query

        if filters:
            results = data_loader.apply_filters(self.df, results, filters)

        return results[:k]

    def _filter_by_features(self, features: list, mode: str = "and") -> list:
        """Return iloc indices for games with the given features (tags + steam_features)."""
        masks = [self._feature_masks[f] for f in features if f in self._feature_masks]
        if not masks:
            return []
        combined = np.logical_and.reduce(masks) if mode == "and" else np.logical_or.reduce(masks)
        return np.flatnonzero(combined).tolist()

    # ── Explain / Batch ───────────────────────────────────────────────────────

    def explain_recommendation(self, game_id: int, similar_game_id: int) -> dict:
        g1 = data_loader.get_game_by_id(self.df, game_id)
        g2 = data_loader.get_game_by_id(self.df, similar_game_id)
        if not g1 or not g2:
            return {"error": "One or both games not found."}

        t1 = set(t.strip() for t in str(g1.get("tags", "")).split(",") if t.strip())
        t2 = set(t.strip() for t in str(g2.get("tags", "")).split(",") if t.strip())
        shared = sorted(t1 & t2)

        idx1 = self._row_idx(game_id)
        idx2 = self._row_idx(similar_game_id)
        sim, cos = 0.0, 0.0
        if idx1 is not None and idx2 is not None:
            a, b = self.embeddings[idx1], self.embeddings[idx2]
            sim = float(np.dot(a, b))
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            cos = sim / denom if denom else 0.0

        # LLM-powered explanation, template fallback
        from llm_utils import generate_explanation, llm_status
        explanation, source = generate_explanation(g1, g2, shared, sim, with_source=True)

        result = {
            "game":              g1["title"],
            "similar_game":      g2["title"],
            "similarity_score":  round(sim, 4),     # raw dot product (ranking score)
            "cosine_similarity": round(cos, 4),     # 0-1 scale, used for the UI meter
            "shared_tags":       shared[:15],
            "tag_overlap_count": len(shared),
            "explanation":       explanation,
            "explanation_source": source,
        }
        if source == "fallback":
            result["llm_error"] = llm_status()["last_error"]
        return result

    def batch_recommend(self, game_ids: List[int], k: int = 10) -> dict:
        return {gid: self.get_recommendations(gid, k=k) for gid in game_ids}

    @property
    def loaded_games(self) -> int:
        return len(self.df) if self.df is not None else 0

    @property
    def embedding_dim(self) -> int:
        return self.embeddings.shape[1] if self.embeddings is not None else 0