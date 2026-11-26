"""
03_evaluate.py — Evaluation
==============================
Evaluates recommendation quality of the item-to-item recommender.

Ranking is done EXACTLY as the app does it (raw dot product on the saved
embeddings, query game excluded), so the numbers describe what users see.

Ground truth
------------
1. Tag relevance (proxy): two games are "relevant" if the Jaccard similarity
   of their tag sets is >= REL_THRESHOLD (default 0.25). Sharing a single tag is
   NOT enough — on Steam almost every pair of games shares "indie"/"action"/...
   Graded relevance (the Jaccard value itself) is used for NDCG.
2. User co-likes (optional, recommendations.csv): leave-one-out per user. Take
   one game a user recommended, retrieve top-k similar games, and check whether
   the user's OTHER recommended games appear in that list.

Every metric is reported next to a RANDOM baseline (and a POPULARITY baseline
for the user metric). A number only means something relative to its baseline.

Input:  games_enriched_raw.csv, embeddings.npy, recommendations.csv (optional)
Output: evaluation_report.json
"""

import json
import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("pipeline.log"), logging.StreamHandler()],
)

REL_THRESHOLD = 0.25
BATCH = 1024


class RecommendationEvaluator:
    def __init__(
        self,
        games_file: str = "games_enriched_raw.csv",
        embeddings_file: str = "embeddings.npy",
        recommendations_file: Optional[str] = "recommendations.csv",
        rel_threshold: float = REL_THRESHOLD,
        seed: int = 42,
    ):
        self.games_file = games_file
        self.embeddings_file = embeddings_file
        self.recommendations_file = recommendations_file
        self.rel_threshold = rel_threshold
        self.rng = np.random.default_rng(seed)
        self.df: Optional[pd.DataFrame] = None
        self.embeddings: Optional[np.ndarray] = None
        self.tag_matrix: Optional[np.ndarray] = None
        self.tag_sizes: Optional[np.ndarray] = None

    # ── Load ──────────────────────────────────────────────────────────────────

    def load(self):
        if not os.path.exists(self.games_file):
            raise FileNotFoundError(self.games_file)
        if not os.path.exists(self.embeddings_file):
            raise FileNotFoundError(self.embeddings_file)
        df = pd.read_csv(self.games_file, low_memory=False)
        embs = np.load(self.embeddings_file)
        self.set_data(df, embs)

    def set_data(self, df: pd.DataFrame, embeddings: np.ndarray):
        """Attach data directly (also used for testing on synthetic data)."""
        if "app_id" in df.columns and "game_id" not in df.columns:
            df = df.rename(columns={"app_id": "game_id"})
        self.df = df.reset_index(drop=True)
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if len(self.df) != len(self.embeddings):
            raise ValueError(
                f"Row mismatch: {len(self.df)} games vs {len(self.embeddings)} embeddings. "
                "Re-run 02_build_and_embed.py on the same CSV."
            )
        self._build_tag_matrix()
        logger.info(f"Loaded {len(self.df)} games, embeddings {self.embeddings.shape}")

    def _build_tag_matrix(self):
        tag_lists = [
            sorted({t.strip() for t in str(x).split(",") if t.strip() and t.strip() != "nan"})
            for x in self.df.get("tags", pd.Series([""] * len(self.df))).fillna("")
        ]
        vocab = {t: i for i, t in enumerate(sorted({t for ts in tag_lists for t in ts}))}
        M = np.zeros((len(tag_lists), max(len(vocab), 1)), dtype=np.float32)
        for r, ts in enumerate(tag_lists):
            M[r, [vocab[t] for t in ts]] = 1.0
        self.tag_matrix = M
        self.tag_sizes = M.sum(axis=1)

    # ── Core helpers ──────────────────────────────────────────────────────────

    def _top_k_batch(self, idx: np.ndarray, k: int) -> np.ndarray:
        """Top-k by raw dot product (same as the app), excluding the query itself."""
        out = np.empty((len(idx), k), dtype=np.int64)
        for s in range(0, len(idx), BATCH):
            q = idx[s:s + BATCH]
            sims = self.embeddings[q] @ self.embeddings.T
            sims[np.arange(len(q)), q] = -np.inf
            part = np.argpartition(-sims, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sims, part, axis=1), axis=1)
            out[s:s + BATCH] = np.take_along_axis(part, order, axis=1)
        return out

    def _jaccard_rows(self, idx: np.ndarray) -> np.ndarray:
        """Jaccard of each query game vs the whole catalog (self set to -1)."""
        inter = self.tag_matrix[idx] @ self.tag_matrix.T
        union = self.tag_sizes[idx][:, None] + self.tag_sizes[None, :] - inter
        J = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        J[np.arange(len(idx)), idx] = -1.0
        return J

    def _ranking_metrics(self, top: np.ndarray, J: np.ndarray, k: int) -> Dict[str, float]:
        """Precision / Recall / Hit / NDCG / MAP @k for a set of ranked lists."""
        disc = 1.0 / np.log2(np.arange(2, k + 2))
        g = np.take_along_axis(J, top, axis=1).clip(min=0)          # graded rel
        b = (g >= self.rel_threshold).astype(np.float64)            # binary rel
        n_rel = (J >= self.rel_threshold).sum(axis=1)               # relevant in catalog

        ideal = (-np.sort(-J, axis=1))[:, :k].clip(min=0)           # IDCG over WHOLE catalog
        dcg, idcg = (g * disc).sum(1), (ideal * disc).sum(1)
        ndcg = np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)

        prec_at = np.cumsum(b, axis=1) / np.arange(1, k + 1)
        denom = np.minimum(k, n_rel)
        ap = np.divide((prec_at * b).sum(1), denom, out=np.zeros(len(b)), where=denom > 0)
        recall = np.divide(b.sum(1), n_rel, out=np.zeros(len(b)), where=n_rel > 0)

        has_rel = n_rel > 0  # queries with no relevant game anywhere can't be scored
        r = lambda x: round(float(np.mean(x[has_rel])) if has_rel.any() else 0.0, 4)
        return {
            f"precision_at_{k}": r(b.mean(1)),
            f"recall_at_{k}": r(recall),
            f"hit_rate_at_{k}": r(b.any(1).astype(float)),
            f"ndcg_at_{k}": r(ndcg),
            f"map_at_{k}": r(ap),
            "mean_jaccard_of_recs": r(g.mean(1)),
        }

    # ── Metrics ───────────────────────────────────────────────────────────────

    def tag_relevance_metrics(self, k: int, n: int) -> dict:
        N = len(self.df)
        q = self.rng.choice(N, min(n, N), replace=False)
        J = self._jaccard_rows(q)
        model_top = self._top_k_batch(q, k)

        rand_top = np.empty_like(model_top)
        for i, qi in enumerate(q):
            pool = self.rng.choice(N - 1, k, replace=False)
            rand_top[i] = np.where(pool >= qi, pool + 1, pool)   # skip self

        scorable = int(((J >= self.rel_threshold).sum(1) > 0).sum())
        return {
            "relevance": f"tag Jaccard >= {self.rel_threshold} (graded Jaccard for NDCG)",
            "queries": int(len(q)),
            "scorable_queries": scorable,
            "model": self._ranking_metrics(model_top, J, k),
            "random_baseline": self._ranking_metrics(rand_top, J, k),
        }

    def similarity_stats(self, n: int) -> dict:
        s = self.rng.choice(len(self.embeddings), min(n, len(self.embeddings)), replace=False)
        e = self.embeddings[s]
        iu = np.triu_indices(len(s), k=1)
        dot = (e @ e.T)[iu]
        en = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        cos = (en @ en.T)[iu]
        stats = lambda x: {
            "mean": round(float(x.mean()), 4), "median": round(float(np.median(x)), 4),
            "std": round(float(x.std()), 4),
        }
        return {
            "cosine": {**stats(cos),
                       "pct_above_0.5": round(float((cos > 0.5).mean()), 4),
                       "pct_above_0.7": round(float((cos > 0.7).mean()), 4)},
            "dot_product_used_for_ranking": stats(dot),
            "embedding_norm": stats(np.linalg.norm(self.embeddings, axis=1)),
        }

    def coverage_and_diversity(self, k: int) -> dict:
        """Uses EVERY game as a query, so coverage isn't capped by sample size."""
        N = len(self.df)
        counts = np.zeros(N, dtype=np.int64)
        ild_sum, ild_n = 0.0, 0
        norms = np.maximum(np.linalg.norm(self.embeddings, axis=1, keepdims=True), 1e-12)
        en = self.embeddings / norms
        iu = np.triu_indices(k, k=1)
        for s in range(0, N, BATCH):
            q = np.arange(s, min(s + BATCH, N))
            top = self._top_k_batch(q, k)
            np.add.at(counts, top.ravel(), 1)
            v = en[top]                                   # (b, k, d)
            sim = np.einsum("bkd,bjd->bkj", v, v)[:, iu[0], iu[1]]
            ild_sum += float((1 - sim.mean(1)).sum())
            ild_n += len(q)
        p = counts[counts > 0] / counts.sum()
        sorted_c = np.sort(counts)
        gini = float((2 * np.arange(1, N + 1) - N - 1) @ sorted_c / (N * sorted_c.sum()))
        return {
            "catalog_coverage": round(float((counts > 0).mean()), 4),
            "unique_recommended": int((counts > 0).sum()),
            "total_games": N,
            "max_times_recommended": int(counts.max()),
            "gini_recommendation_counts": round(gini, 4),
            "entropy_bits": round(float(-(p * np.log2(p)).sum()), 2),
            "intra_list_diversity_cosine": round(ild_sum / ild_n, 4),
        }

    def user_leave_one_out(self, k: int, n_users: int = 5000, chunksize: int = 2_000_000) -> Optional[dict]:
        """
        For a sampled user with >= 2 recommended games in the catalog: hold out one
        seed game, retrieve top-k similar games, and measure whether the user's
        other liked games appear. Baselines: random and most-reviewed games.
        """
        if not self.recommendations_file or not os.path.exists(self.recommendations_file):
            return None

        id_to_idx = pd.Series(np.arange(len(self.df)), index=self.df["game_id"].astype(np.int64))
        id_to_idx = id_to_idx[~id_to_idx.index.duplicated()]
        parts = []
        for ch in pd.read_csv(self.recommendations_file, usecols=["user_id", "app_id", "is_recommended"],
                              chunksize=chunksize):
            ch = ch[ch["is_recommended"].astype(str).str.lower().isin(["true", "1"])]
            ch = ch[ch["app_id"].isin(id_to_idx.index)]
            parts.append(ch[["user_id", "app_id"]])
        likes = pd.concat(parts, ignore_index=True).drop_duplicates()
        likes["idx"] = id_to_idx.loc[likes["app_id"].values].values
        groups = likes.groupby("user_id")["idx"].apply(np.array)
        groups = groups[groups.apply(len) >= 2]
        if groups.empty:
            return None

        users = groups.sample(min(n_users, len(groups)), random_state=42)
        seeds = np.array([self.rng.choice(g) for g in users.values])
        model_top = self._top_k_batch(seeds, k)

        game_pop = likes["idx"].value_counts()
        pop_order = game_pop.index.to_numpy()[: k + 1]
        N = len(self.df)

        def score(lists):
            hits, recs = [], []
            for lst, g, sd in zip(lists, users.values, seeds):
                others = set(g.tolist()) - {sd}
                h = len(others & set(lst.tolist()))
                hits.append(h > 0)
                recs.append(h / min(k, len(others)))
            return {f"hit_rate_at_{k}": round(float(np.mean(hits)), 4),
                    f"recall_at_{k}": round(float(np.mean(recs)), 4)}

        rand_lists = [self.rng.choice(N, k, replace=False) for _ in seeds]
        pop_lists = [np.array([i for i in pop_order if i != sd][:k]) for sd in seeds]
        return {
            "protocol": "leave-one-out on users with >=2 positively reviewed catalog games",
            "users_evaluated": int(len(users)),
            "model": score(model_top),
            "random_baseline": score(rand_lists),
            "popularity_baseline": score(pop_lists),
        }

    # ── Report ────────────────────────────────────────────────────────────────

    def run(self, k: int = 10, n: int = 1000, output: Optional[str] = "evaluation_report.json",
            load: bool = True) -> dict:
        if load:
            self.load()
        logger.info("=== Running Evaluation ===")
        report = {
            "dataset": {"games": len(self.df), "embedding_shape": list(self.embeddings.shape)},
            "k": k,
            "similarity_stats": self.similarity_stats(min(n, 500)),
            "tag_relevance": self.tag_relevance_metrics(k, n),
            "coverage_diversity": self.coverage_and_diversity(k),
        }
        user = self.user_leave_one_out(k)
        if user:
            report["user_leave_one_out"] = user

        tr = report["tag_relevance"]
        print("\n" + "=" * 64)
        print("  EVALUATION REPORT   (model vs random baseline)")
        print("=" * 64)
        print(f"  Games: {len(self.df):,}   dim: {self.embeddings.shape[1]}   "
              f"queries: {tr['queries']}   relevance: {tr['relevance']}")
        for m, v in tr["model"].items():
            print(f"  {m:<22} {v:>8.4f}   random {tr['random_baseline'][m]:>8.4f}")
        cd = report["coverage_diversity"]
        print(f"  catalog_coverage       {cd['catalog_coverage']:>8.2%}   (all {cd['total_games']:,} games as queries)")
        print(f"  ILD (cosine)           {cd['intra_list_diversity_cosine']:>8.4f}")
        if user:
            for m in user["model"]:
                print(f"  user {m:<17} {user['model'][m]:>8.4f}   random {user['random_baseline'][m]:.4f}"
                      f"   popular {user['popularity_baseline'][m]:.4f}")
        print("=" * 64 + "\n")

        if output:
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
    ).run(k=10, n=1000)
