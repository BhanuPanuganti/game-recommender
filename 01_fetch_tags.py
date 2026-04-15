"""
01_fetch_tags.py — Tag Enrichment
===================================
Stage 2 of the pipeline.

Since the dataset already has tags from games_metadata.json (merged in Stage 1),
this stage's job is:
  1. Optionally fetch missing descriptions from the Steam API
     (only for games where description is empty after Stage 1)
  2. Optionally enrich tags from steam_tags.json if you have one
  3. Pass through cleanly if neither source is available

Your dataset: tags are already present from games_metadata.json.
Description coverage: ~86% from metadata. The remaining ~14% will be
fetched from Steam API if fetch_from_api=True, otherwise left empty
(transformer imputer will still use title + tags for those games).

Input:  metadata_clean.csv, steam_tags.json (optional)
Output: games_enriched_raw.csv
"""

import json
import logging
import os
import time
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("pipeline.log"), logging.StreamHandler()],
)

STEAM_API = "https://store.steampowered.com/api/appdetails"


class TagFetcher:
    def __init__(
        self,
        input_file: str = "metadata_clean.csv",
        output_file: str = "games_enriched_raw.csv",
        steam_tags_file: str = "steam_tags.json",
        fetch_from_api: bool = False,
    ):
        """
        Args:
            fetch_from_api: Set True only if your dataset has games with
                            empty descriptions. Hits Steam API for those games only.
                            Your dataset is ~86% covered — turning this on will
                            fetch descriptions for the remaining ~14%.
        """
        self.input_file = input_file
        self.output_file = output_file
        self.steam_tags_file = steam_tags_file
        self.fetch_from_api = fetch_from_api
        self.df: Optional[pd.DataFrame] = None

    # ── Load ──────────────────────────────────────────────────────────────────

    def load(self) -> pd.DataFrame:
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(self.input_file)
        self.df = pd.read_csv(self.input_file, low_memory=False)
        for col in ["description", "tags"]:
            if col not in self.df.columns:
                self.df[col] = ""
            self.df[col] = self.df[col].fillna("").astype(str)
        logger.info(f"Loaded {len(self.df)} games from {self.input_file}")
        return self.df

    # ── Steam Tags JSON (optional) ────────────────────────────────────────────

    def merge_steam_tags_json(self) -> pd.DataFrame:
        """
        Load steam_tags.json into a SEPARATE 'steam_features' column.

        Why NOT merged into 'tags':
          steam_tags.json contains Steam's official feature/category flags:
          single-player, co-op, pvp, steam-leaderboards, captions-available, etc.
          Only 82 unique tags, avg 5 per game, max 8.
          These are platform features, NOT descriptive genre tags.
          'single-player' appears in 45,922/50,872 games — near-zero IDF,
          would dilute the semantic embedding if mixed with genre tags.

        Stored in 'steam_features' so they can drive FILTERING (co-op only,
        pvp only, etc.) without polluting the embedding signal.

        The rich descriptive tags ("atmospheric", "roguelite", "hack-and-slash")
        come from games_metadata.json and stay untouched in the 'tags' column.
        """
        if not os.path.exists(self.steam_tags_file):
            logger.info("No steam_tags.json — steam_features column will be empty.")
            self.df["steam_features"] = ""
            return self.df

        with open(self.steam_tags_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Format: {"app_id_string": ["Tag1", "Tag2", ...]}
        game_to_features = {
            int(k): [t.lower().replace(" ", "-") for t in v]
            for k, v in data.items()
        }

        self.df["steam_features"] = self.df["game_id"].map(
            lambda gid: ", ".join(game_to_features.get(int(gid), []))
        ).fillna("")

        covered = (self.df["steam_features"].str.strip() != "").sum()
        logger.info(
            f"Steam features loaded for {covered}/{len(self.df)} games "
            f"-> stored in 'steam_features' column (separate from genre tags)."
        )
        return self.df

    # ── DLC / OST Filter ─────────────────────────────────────────────────────

    def drop_dlc_and_ost(self) -> pd.DataFrame:
        """
        Remove DLC and soundtrack entries from the catalog entirely.

        Two detection methods, applied together:

        1. steam_features column — authoritative.
           'downloadable-content' covers DLC packs, season passes, cosmetic bundles.
           'soundtrack' covers OST releases sold as separate apps.

        2. Title heuristics — catches games with no steam_features coverage.
           Patterns like '- Soundtrack', '(OST)', '- DLC', 'Season Pass', etc.
           are highly reliable indicators even without feature flags.

        Both checks are needed because steam_tags.json coverage isn't 100% —
        some DLC/OST entries have empty steam_features and would otherwise survive.
        """
        before = len(self.df)

        # Method 1: steam_features flags (authoritative)
        feat_col = self.df["steam_features"].fillna("").str.lower()
        feat_mask = (
            feat_col.str.contains("downloadable-content", regex=False) |
            feat_col.str.contains("soundtrack", regex=False)
        )

        # Method 2: title heuristics (safety net for uncovered entries)
        title_col = self.df["title"].fillna("").str.lower()
        title_mask = title_col.str.contains(
            r"\bost\b"                      # standalone "OST"
            r"|\bsoundtrack\b"              # "Soundtrack"
            r"|[-–]\s*dlc\b"               # "- DLC" or "– DLC"
            r"|\bseason pass\b"             # "Season Pass"
            r"|\bcosmetic pack\b"           # "Cosmetic Pack"
            r"|\bcontent pack\b"            # "Content Pack"
            r"|\bexpansion pass\b",         # "Expansion Pass"
            regex=True,
            case=False,
        )

        drop_mask = feat_mask | title_mask

        dropped_feat = int(feat_mask.sum())
        dropped_title = int((title_mask & ~feat_mask).sum())  # title-only catches
        total_dropped = int(drop_mask.sum())

        self.df = self.df[~drop_mask].reset_index(drop=True)

        logger.info(
            f"Dropped {total_dropped} DLC/OST entries "
            f"({dropped_feat} via steam_features, {dropped_title} via title heuristics). "
            f"{len(self.df)} games remain."
        )
        return self.df

    # ── Steam API fetch (descriptions only) ───────────────────────────────────

    def fetch_missing_descriptions(self) -> pd.DataFrame:
        """
        Fetch descriptions from Steam API for games where description is empty.
        
        When to use:
          - Your games_metadata.json has ~14% empty descriptions
          - You want the transformer to have better text to work with for those games
          - You have internet access during pipeline setup
        
        When NOT to use:
          - You already have descriptions for all games
          - You're running offline
          - You're fine with the transformer using just title + tags for sparse games
        """
        if not self.fetch_from_api:
            return self.df

        empty_mask = self.df["description"].str.strip() == ""
        to_fetch = self.df[empty_mask]
        logger.info(f"Fetching descriptions for {len(to_fetch)} games with empty descriptions...")

        for idx, row in to_fetch.iterrows():
            app_id = int(row["game_id"])
            for attempt in range(3):
                try:
                    resp = requests.get(
                        STEAM_API,
                        params={"appids": app_id, "filters": "basic"},
                        timeout=10,
                    )
                    resp.raise_for_status()
                    result = resp.json().get(str(app_id), {})
                    if result.get("success") and result.get("data"):
                        desc = result["data"].get("short_description", "")
                        if desc:
                            self.df.at[idx, "description"] = desc
                    break
                except requests.RequestException as e:
                    if attempt < 2:
                        time.sleep(2 ** attempt)
                    else:
                        logger.warning(f"Failed to fetch app_id {app_id}: {e}")
            time.sleep(0.5)  # Respect rate limits

        fetched = (self.df["description"].str.strip() != "").sum() - (empty_mask == False).sum()
        logger.info(f"Descriptions fetched via API: {max(fetched, 0)}")
        return self.df

    # ── Save ──────────────────────────────────────────────────────────────────

    def save(self):
        self.df.to_csv(self.output_file, index=False)
        logger.info(f"Saved {len(self.df)} games -> {self.output_file}")

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        logger.info("=== Stage 2: Tag Fetch & Enrichment ===")
        self.load()
        self.merge_steam_tags_json()
        self.drop_dlc_and_ost()          # steam_features now available — drop DLC/OST
        self.fetch_missing_descriptions()
        self.save()
        logger.info("=== Stage 2 Complete ===")
        return self.df


if __name__ == "__main__":
    TagFetcher(
        input_file="metadata_clean.csv",
        output_file="games_enriched_raw.csv",
        steam_tags_file="steam_tags.json",
        fetch_from_api=False,   # ← Set True if you want descriptions for the ~14% missing ones
    ).run()
