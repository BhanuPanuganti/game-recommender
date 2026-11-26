"""
01_data_prep.py — Data Preparation
====================================
Cleans games.csv and merges descriptions + tags from games_metadata.json.

Actual dataset schema:
  games.csv        -> app_id, title, date_release, win, mac, linux, rating,
                     positive_ratio, user_reviews, price_final, price_original,
                     discount, steam_deck
  games_metadata.json (newline-delimited) -> app_id, description, tags (list)

Output: metadata_clean.csv
"""

import json
import logging
import os
import re

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("pipeline.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# Map Steam text ratings to numeric scores, following Steam's own ordering:
#   Positive (80-100% positive, few reviews) ranks ABOVE Mostly Positive (70-79%).
RATING_MAP = {
    "Overwhelmingly Positive": 5.0,
    "Very Positive":           4.5,
    "Positive":                4.0,
    "Mostly Positive":         3.5,
    "Mixed":                   3.0,
    "Mostly Negative":         2.0,
    "Negative":                1.5,
    "Very Negative":           1.0,
    "Overwhelmingly Negative": 0.5,
}


class DataPreparation:
    def __init__(
        self,
        games_file: str = "games.csv",
        metadata_file: str = "games_metadata.json",
        output_file: str = "metadata_clean.csv",
    ):
        self.games_file = games_file
        self.metadata_file = metadata_file
        self.output_file = output_file
        self.df = None

    # ── Load ──────────────────────────────────────────────────────────────────

    def load_games_csv(self) -> pd.DataFrame:
        """Load games.csv with actual column names."""
        if not os.path.exists(self.games_file):
            raise FileNotFoundError(self.games_file)
        self.df = pd.read_csv(self.games_file, low_memory=False)
        logger.info(f"Loaded {len(self.df)} games from {self.games_file}")
        logger.info(f"Columns: {self.df.columns.tolist()}")
        return self.df

    def load_and_merge_metadata(self) -> pd.DataFrame:
        """
        Load newline-delimited JSON metadata and merge into main dataframe.
        Each line: {"app_id": int, "description": str, "tags": [str, ...]}
        """
        if not os.path.exists(self.metadata_file):
            logger.warning(f"{self.metadata_file} not found — no descriptions or tags will be added.")
            self.df["description"] = ""
            self.df["tags"] = ""
            return self.df

        records = []
        with open(self.metadata_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logger.warning(f"Skipping malformed JSON line: {e}")

        meta_df = pd.DataFrame(records)  # columns: app_id, description, tags
        logger.info(f"Loaded {len(meta_df)} metadata records from {self.metadata_file}")

        # tags is a list — join to comma-separated string
        meta_df["tags"] = meta_df["tags"].apply(
            lambda t: ", ".join(t) if isinstance(t, list) else str(t or "")
        )
        meta_df["description"] = meta_df["description"].fillna("").astype(str)

        # Merge on app_id
        self.df = self.df.merge(
            meta_df[["app_id", "description", "tags"]],
            on="app_id",
            how="left",
        )
        self.df["description"] = self.df["description"].fillna("")
        self.df["tags"] = self.df["tags"].fillna("")

        has_desc = (self.df["description"].str.strip() != "").sum()
        has_tags = (self.df["tags"].str.strip() != "").sum()
        logger.info(f"After merge — has description: {has_desc}/{len(self.df)}, has tags: {has_tags}/{len(self.df)}")
        return self.df

    # ── Column Standardisation ────────────────────────────────────────────────

    def standardise_columns(self) -> pd.DataFrame:
        """
        Rename dataset-specific columns to unified names used by all downstream modules.

        Dataset        -> Unified
        ─────────────────────────
        app_id         -> game_id
        price_final    -> price
        date_release   -> release_year  (extracted)
        positive_ratio -> positive_ratio (kept as-is, also used as numeric rating)
        rating         -> rating_label  (text label kept), rating (numeric)
        """
        self.df = self.df.rename(columns={
            "app_id":      "game_id",
            "price_final": "price",
        })

        # Extract year from date_release. Parse ISO (YYYY-MM-DD) first; only fall back
        # to day-first parsing for rows that didn't match, so ISO dates are never
        # misread as DD-MM.
        raw_dates = self.df["date_release"].astype(str)
        dates = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
        missing = dates.isna()
        if missing.any():
            dates[missing] = pd.to_datetime(raw_dates[missing], dayfirst=True, errors="coerce")
        self.df["release_year"] = dates.dt.year

        # Convert text rating -> numeric using the rating map
        # Also keep positive_ratio as a secondary numeric score
        self.df["rating_label"] = self.df["rating"].astype(str)
        self.df["rating"] = self.df["rating_label"].map(RATING_MAP)

        # Use positive_ratio (0-100) as fallback where text rating is missing
        if "positive_ratio" in self.df.columns:
            self.df["positive_ratio"] = pd.to_numeric(self.df["positive_ratio"], errors="coerce")
            mask = self.df["rating"].isna()
            self.df.loc[mask, "rating"] = self.df.loc[mask, "positive_ratio"] / 20  # scale to 0-5

        logger.info("Columns standardised.")
        return self.df

    # ── Cleaning ──────────────────────────────────────────────────────────────

    def remove_duplicates(self) -> pd.DataFrame:
        before = len(self.df)
        self.df = self.df.drop_duplicates(subset=["game_id"], keep="first")
        logger.info(f"Removed {before - len(self.df)} duplicates.")
        return self.df

    def normalise_text(self) -> pd.DataFrame:
        """Clean title and description text."""
        self.df["title"] = (
            self.df["title"].astype(str).str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        self.df["description"] = (
            self.df["description"].astype(str).str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        return self.df

    def normalise_tags(self) -> pd.DataFrame:
        """
        Normalise tags to lowercase, hyphenated, deduplicated.
        Tags come in as: "Action, Adventure, Parkour, Third Person"
        """
        def clean(raw):
            if not raw or str(raw).strip() in ("", "nan"):
                return ""
            parts = [t.strip() for t in str(raw).split(",") if t.strip()]
            seen, out = set(), []
            for t in parts:
                key = t.lower().replace(" ", "-")
                if key not in seen:
                    seen.add(key)
                    out.append(key)   # store normalised
            return ", ".join(out)

        self.df["tags"] = self.df["tags"].apply(clean)

        # Tag count diagnostic
        self.df["tag_count"] = self.df["tags"].apply(
            lambda x: len([t for t in x.split(",") if t.strip()])
        )
        avg = self.df["tag_count"].mean()
        empty = (self.df["tag_count"] == 0).sum()
        logger.info(f"Tags — avg per game: {avg:.1f}, games with no tags: {empty}")
        return self.df

    def handle_missing(self) -> pd.DataFrame:
        """Fill remaining nulls with safe defaults."""
        self.df["description"] = self.df["description"].fillna("")
        self.df["tags"] = self.df["tags"].fillna("")
        self.df["price"] = pd.to_numeric(self.df["price"], errors="coerce").fillna(0.0)
        self.df["rating"] = self.df["rating"].fillna(self.df["rating"].median())
        self.df["release_year"] = self.df["release_year"].fillna(
            self.df["release_year"].median()
        ).astype(int)

        # Platform string (useful for filtering)
        platform_parts = []
        for col, label in [("win", "Windows"), ("mac", "Mac"), ("linux", "Linux")]:
            if col in self.df.columns:
                platform_parts.append(
                    self.df[col].astype(str).str.upper().eq("TRUE").map({True: label, False: ""})
                )
        if platform_parts:
            self.df["platform"] = (
                pd.concat(platform_parts, axis=1)
                .apply(lambda r: ", ".join(v for v in r if v), axis=1)
            )

        return self.df

    def filter_invalid(self) -> pd.DataFrame:
        """Drop rows with no title (astype(str) turns missing titles into "nan")."""
        before = len(self.df)
        t = self.df["title"].str.strip()
        self.df = self.df[(t != "") & (t.str.lower() != "nan")]
        logger.info(f"Dropped {before - len(self.df)} rows with empty title.")
        return self.df

    def drop_sparse_games(self, min_tag_count: int = 3, min_reviews_override: int = 10000) -> pd.DataFrame:
        """
        Drop games with fewer than min_tag_count genre tags, with a popularity override.

        Two distinct categories of sparse-tag games exist:
          Type A — shovelware, asset flips, abandoned early access:
                   0-2 tags AND very few reviews -> genuinely low-signal, drop them.
          Type B — major popular titles (PUBG, Elden Ring, Apex Legends, etc.)
                   whose tags are simply missing from games_metadata.json:
                   0-2 tags BUT large review count -> keep them.
                   Their title + description alone is enough for a useful embedding.

        A game is dropped only if BOTH conditions are true:
          - tag_count < min_tag_count        (sparse metadata)
          - user_reviews < min_reviews_override  (not popular enough to override)

        Default threshold of 10,000 reviews means any game with a significant
        community presence is always kept regardless of tag sparsity.
        """
        before = len(self.df)

        sparse = self.df["tag_count"] < min_tag_count
        not_popular = self.df["user_reviews"].fillna(0) < min_reviews_override
        drop_mask = sparse & not_popular

        # Log popular games being rescued by the override
        rescued = int((sparse & ~not_popular).sum())
        if rescued > 0:
            rescued_titles = self.df[sparse & ~not_popular]["title"].tolist()
            preview = ", ".join(rescued_titles[:5])
            suffix = "..." if rescued > 5 else ""
            logger.info(
                f"Keeping {rescued} sparse-tag games with >= {min_reviews_override:,} reviews "
                f"(e.g. {preview}{suffix})"
            )

        self.df = self.df[~drop_mask]
        dropped = before - len(self.df)
        logger.info(
            f"Dropped {dropped} games with tag_count < {min_tag_count} "
            f"and user_reviews < {min_reviews_override:,} "
            f"({dropped / before * 100:.1f}% of catalog). "
            f"{len(self.df)} games remain."
        )
        return self.df

    # ── Save ──────────────────────────────────────────────────────────────────

    def save(self):
        # tag_count is a pipeline diagnostic used only for sparse filtering — not needed at runtime
        drop_cols = [c for c in ["date_release", "price_original", "win", "mac", "linux", "tag_count"] if c in self.df.columns]
        self.df = self.df.drop(columns=drop_cols)
        self.df.to_csv(self.output_file, index=False)
        logger.info(f"Saved {len(self.df)} games -> {self.output_file}")
        logger.info(f"Final columns: {self.df.columns.tolist()}")

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        logger.info("=== Stage 1: Data Preparation ===")
        self.load_games_csv()
        self.load_and_merge_metadata()
        self.standardise_columns()
        self.remove_duplicates()
        self.normalise_text()
        self.normalise_tags()
        self.handle_missing()
        self.filter_invalid()
        self.drop_sparse_games(min_tag_count=3, min_reviews_override=10000)
        self.save()
        logger.info("=== Stage 1 Complete ===")
        return self.df


if __name__ == "__main__":
    DataPreparation(
        games_file="games.csv",
        metadata_file="games_metadata.json",
        output_file="metadata_clean.csv",
    ).run()
