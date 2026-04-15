"""
03_evaluate.py — Evaluation
==============================
Evaluates recommendation quality using your actual dataset.

Uses tag overlap as relevance proxy (since you have no explicit user-game
relevance labels beyond recommendations.csv which has is_recommended).
Also uses recommendations.csv (is_recommended) for precision evaluation
when available.

Input:  metadata_enriched.csv, embeddings.npy, recommendations.csv (optional)
Output: evaluation_report.json
"""

import json
import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("pipeline.log"), logging.StreamHandler()],
)


class RecommendationEvaluator:
    def __init__(
        self,
        games_file: str = "games_enriched_raw.csv",
        embeddings_file: str = "embeddings.npy",
        recommendations_file: Optional[str] = "recommendations.csv",
    ):
        self.games_file = games_file
        self.embeddings_file = embeddings_file
        self.recommendations_file = recommendations_file
        self.df = None
        self.embeddings = None
        self.recs_df = None

    def load(self):
        if not os.path.exists(self.games_file):
            raise FileNotFoundError(self.games_file)
        if not os.path.exists(self.embeddings_file):
            raise FileNotFoundError(self.embeddings_file)

        self.df = pd.read_csv(self.games_file, low_memory=False)
        if "app_id" in self.df.columns and "game_id" not in self.df.columns:
            self.df = self.df.rename(columns={"app_id": "game_id"})
        self.df = self.df.reset_index(drop=True)

        self.embeddings = np.load(self.embeddings_file)

        if self.recommendations_file and os.path.exists(self.recommendations_file):
            self.recs_df = pd.read_csv(self.recommendations_file)
            # Normalise is_recommended to bool
            self.recs_df["is_recommended"] = self.recs_df["is_recommended"].astype(bool)
            logger.info(f"Loaded {len(self.recs_df)} user recommendations.")

        logger.info(f"Loaded {len(self.df)} games, embeddings {self.embeddings.shape}")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _top_k(self, game_idx: int, k: int):
        sims = self.similarity_matrix[game_idx].copy()
        sims[game_idx] = -1

        top_k_idx = np.argpartition(-sims, k)[:k]
        top_k_sorted = top_k_idx[np.argsort(-sims[top_k_idx])]

        return top_k_sorted.tolist()

    def _tag_relevant(self, idx_a: int, idx_b: int) -> float:
        if "tags" not in self.df.columns:
            return 0.0

        t_a = set(t.strip() for t in str(self.df.iloc[idx_a]["tags"]).split(",") if t.strip())
        t_b = set(t.strip() for t in str(self.df.iloc[idx_b]["tags"]).split(",") if t.strip())

        if not t_a or not t_b:
            return 0.0

        return len(t_a & t_b) / len(t_a | t_b)  # Jaccard similarity

    # ── Metrics ───────────────────────────────────────────────────────────────

    def similarity_stats(self, n: int = 300) -> dict:
        sample = np.random.choice(len(self.embeddings), min(n, len(self.embeddings)), replace=False)
        embs = self.embeddings[sample]
        
        # Temporarily normalize to calculate 0-1 similarity stats
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs_norm = embs / np.where(norms == 0, 1, norms)
        
        sim_matrix = embs_norm @ embs_norm.T
        upper = sim_matrix[np.triu_indices(len(sample), k=1)]
        return {
            "mean": round(float(np.mean(upper)), 4),
            "median": round(float(np.median(upper)), 4),
            "std": round(float(np.std(upper)), 4),
            "pct_above_0.7": round(float(np.mean(upper > 0.7)), 4),
            "pct_above_0.5": round(float(np.mean(upper > 0.5)), 4),
        }
    def precision_at_k(self, k: int = 10, n: int = 200) -> float:
        indices = np.random.choice(len(self.df), min(n, len(self.df)), replace=False)
        scores = []
        for idx in indices:
            top = self._top_k(int(idx), k)
            hits = sum(1 for j in top if self._tag_relevant(int(idx), j))
            scores.append(hits / k)
        return round(float(np.mean(scores)), 4)
    
    def hit_rate_at_k(self, k: int = 10, n: int = 200) -> float:
        indices = np.random.choice(len(self.df), min(n, len(self.df)), replace=False)
        hits = 0

        for idx in indices:
            top = self._top_k(int(idx), k)
            if any(self._tag_relevant(int(idx), j) > 0 for j in top):
                hits += 1

        return round(hits / len(indices), 4)

    def ndcg_at_k(self, k: int = 10, n: int = 200) -> float:
        indices = np.random.choice(len(self.df), min(n, len(self.df)), replace=False)
        scores = []

        for idx in indices:
            top = self._top_k(int(idx), k)

            # Continuous relevance (Jaccard)
            rels = [self._tag_relevant(int(idx), j) for j in top]

            # DCG
            dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(rels))

            # Ideal DCG (sorted relevance)
            ideal_rels = sorted(rels, reverse=True)
            idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_rels))

            scores.append(dcg / idcg if idcg > 0 else 0.0)

        return round(float(np.mean(scores)), 4)

    def map_at_k(self, k: int = 10, n: int = 200) -> float:
        indices = np.random.choice(len(self.df), min(n, len(self.df)), replace=False)
        aps = []

        for idx in indices:
            top = self._top_k(int(idx), k)
            rels = [self._tag_relevant(int(idx), j) for j in top]

            score = 0.0
            cum_rel = 0.0

            for rank, rel in enumerate(rels, 1):
                if rel > 0:
                    cum_rel += rel
                    score += cum_rel / rank

            aps.append(score / k)

        return round(float(np.mean(aps)), 4)

    def catalog_coverage(self, k: int = 10, n: int = 300) -> dict:
        indices = np.random.choice(len(self.df), min(n, len(self.df)), replace=False)
        recommended = set()
        for idx in indices:
            recommended.update(self._top_k(int(idx), k))
        return {
            "coverage": round(len(recommended) / len(self.df), 4),
            "unique_recommended": len(recommended),
            "total_games": len(self.df),
        }

    def intra_list_diversity(self, k: int = 10, n: int = 200) -> float:
        indices = np.random.choice(len(self.df), min(n, len(self.df)), replace=False)
        divs = []
        for idx in indices:
            top = self._top_k(int(idx), k)
            if len(top) < 2:
                continue
            embs = self.embeddings[top]
            
            # Temporarily normalize to get a valid 0-1 diversity percentage
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            embs_norm = embs / np.where(norms == 0, 1, norms)
            
            sim = embs_norm @ embs_norm.T
            upper = sim[np.triu_indices(len(top), k=1)]
            divs.append(1 - float(np.mean(upper)))
        return round(float(np.mean(divs)), 4) if divs else 0.0

    def user_recommendation_precision(self) -> Optional[dict]:
        """
        Use recommendations.csv (is_recommended field) to compute precision.
        For each game in recommendations.csv, check if our top-10 similar games
        include games that users actually recommended.
        """
        if self.recs_df is None:
            return None

        # Games that users positively recommended
        pos_games = set(
            self.recs_df[self.recs_df["is_recommended"] == True]["app_id"].unique()
        )
        # For games in our catalog, check if top-10 contains positively reviewed games
        matches = []
        for idx, row in self.df.iterrows():
            gid = int(row["game_id"])
            if gid not in pos_games:
                continue
            top = self._top_k(idx, 10)
            top_ids = set(int(self.df.iloc[j]["game_id"]) for j in top)
            overlap = len(top_ids & pos_games)
            matches.append(overlap / 10)

        if not matches:
            return None
        return {
            "avg_positive_games_in_top10": round(float(np.mean(matches)), 4),
            "sample_size": len(matches),
        }

    # ── Report ────────────────────────────────────────────────────────────────

    def run(self, k: int = 10, n: int = 300, output: str = "evaluation_report.json") -> dict:
        self.load()
        
        np.random.seed(42)  # Fixed seed for reproducible, comparable results across runs
        self.similarity_matrix = self.embeddings @ self.embeddings.T
        logger.info("=== Running Evaluation ===")

        report = {
            "dataset": {"games": len(self.df), "embedding_shape": list(self.embeddings.shape)},
            "similarity_stats": self.similarity_stats(n),
            f"precision_at_{k}": self.precision_at_k(k, n),
            f"ndcg_at_{k}": self.ndcg_at_k(k, n),
            f"map_at_{k}": self.map_at_k(k, n),
            f"hit_rate_at_{k}": self.hit_rate_at_k(k, n),
            "catalog_coverage": self.catalog_coverage(k, n),
            "intra_list_diversity": self.intra_list_diversity(k, n),
        }

        user_prec = self.user_recommendation_precision()
        if user_prec:
            report["user_recommendation_precision"] = user_prec

        print("\n" + "=" * 52)
        print("  EVALUATION REPORT")
        print("=" * 52)
        print(f"  Games:              {len(self.df):,}")
        print(f"  Embedding dim:      {self.embeddings.shape[1]}")
        print(f"  Precision@{k}:       {report[f'precision_at_{k}']:.4f}")
        print(f"  NDCG@{k}:            {report[f'ndcg_at_{k}']:.4f}")
        print(f"  MAP@{k}:             {report[f'map_at_{k}']:.4f}")
        print(f"  Catalog coverage:   {report['catalog_coverage']['coverage']:.2%}")
        print(f"  ILD diversity:      {report['intra_list_diversity']:.4f}")
        if user_prec:
            print(f"  User rec precision: {user_prec['avg_positive_games_in_top10']:.4f}")
        print("=" * 52 + "\n")

        with open(output, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Report saved -> {output}")
        logger.info("=== Evaluation Complete ===")
        return report


if __name__ == "__main__":
    RecommendationEvaluator(
        games_file="games_enriched_raw.csv",
        embeddings_file="embeddings.npy",
        recommendations_file="recommendations.csv",
    ).run(k=10, n=300)
