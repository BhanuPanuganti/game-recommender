# 04_test_search.py — Improved Interactive Search Tester

import argparse
import json
import logging
import time
import data_loader

import numpy as np
from difflib import SequenceMatcher
from typing import List
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class SearchTester:
    def __init__(self, games_file="games_enriched_raw.csv", embeddings_file="embeddings.npy"):
        self.games_file = games_file
        self.embeddings_file = embeddings_file
        self.df = None
        self.embeddings = None
        self.model = None

    def load(self):
        self.df = data_loader.load_metadata(self.games_file)
        self.embeddings = data_loader.load_embeddings(self.embeddings_file)

        logger.info("Loading embedding model (for vibe search)...")
        self.model = SentenceTransformer("sentence-transformers/multi-qa-mpnet-base-dot-v1")

        logger.info(f"Loaded {len(self.df)} games, embeddings {self.embeddings.shape}")

    # ------------------------------
    # Core Search
    # ------------------------------
    def _search_emb(self, q: np.ndarray, k: int) -> List[tuple]:
        q = q.reshape(1, -1).astype(np.float32)
        sims = (self.embeddings @ q.T).flatten()

        # Fast top-k using partition then sort
        top = np.argpartition(-sims, k + 1)[:k + 1]
        top = top[np.argsort(-sims[top])]

        return [(int(i), float(sims[i])) for i in top]

    # ------------------------------
    # Name Search
    # ------------------------------
    def search_by_name(self, query: str, n: int = 5):
        # Use the vectorised search from data_loader (already written for this purpose)
        results_df = data_loader.search_games(self.df, query, top_n=n * 2)

        results = []
        q = query.lower()
        for _, row in results_df.iterrows():
            title = str(row["title"]).lower()
            score = SequenceMatcher(None, q, title).ratio()
            if q in title:
                score = max(score, 0.9)
            results.append({
                "game_id": int(row["game_id"]),
                "title": row["title"],
                "match_score": score,
                "tags": str(row.get("tags", ""))
            })

        results.sort(key=lambda x: x["match_score"], reverse=True)
        return results[:n]

    # ------------------------------
    # Similar
    # ------------------------------
    def find_similar(self, game_name: str, k: int = 10):
        matches = self.search_by_name(game_name, n=1)
        if not matches:
            return []

        best = matches[0]
        print(f"\n  Matched: '{best['title']}' ({best['match_score']:.0%})")

        idx = self.df.index[self.df["game_id"] == best["game_id"]][0]
        raw = self._search_emb(self.embeddings[idx], k)

        results = []
        top_score = max((s for i, s in raw if i != idx), default=1.0) or 1.0
        for i, score in raw:
            if i == idx or i >= len(self.df):
                continue

            row = self.df.iloc[int(i)]
            results.append({
                "rank": len(results) + 1,
                "game_id": int(row["game_id"]),
                "title": row["title"],
                "rating": row.get("rating_label", ""),
                "similarity": round(score, 2),
                "pct": round(score / top_score * 100, 1),   # relative to the top result
                "tags": str(row.get("tags", ""))[:60]
            })

            if len(results) >= k:
                break

        return results

    # ------------------------------
    # Benchmark
    # ------------------------------
    def benchmark(self, n: int = 100):
        idx_sample = np.random.choice(len(self.df), min(n, len(self.df)), replace=False)

        times = []
        for idx in idx_sample:
            t = time.perf_counter()
            self._search_emb(self.embeddings[idx], k=10)
            times.append((time.perf_counter() - t) * 1000)

        times = np.array(times)

        return {
            "queries": len(times),
            "avg_ms": round(np.mean(times), 2),
            "p95_ms": round(np.percentile(times, 95), 2),
            "qps": round(1000 / np.mean(times), 1)
        }

    # ------------------------------
    # CLI
    # ------------------------------
    def interactive(self):
        print("\n" + "=" * 60)
        print("  Game Recommender — Interactive Tester")
        print("  Commands: search | lookup | similar | vibe | explain | performance | exit")
        print("=" * 60 + "\n")

        while True:
            try:
                raw = input(">>> ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not raw:
                continue

            parts = raw.split(maxsplit=2)
            cmd = parts[0].lower()

            # ------------------------------
            # EXIT
            # ------------------------------
            if cmd == "exit":
                break

            # ------------------------------
            # AUTO LOOKUP (numeric input)
            # ------------------------------
            if raw.isdigit():
                gid = int(raw)
                g = data_loader.get_game_by_id(self.df, gid)

                if g:
                    print()
                    for k, v in g.items():
                        print(f"  {k}: {v}")
                else:
                    print(f"  Game ID not found: {gid}")
                continue

            # ------------------------------
            # SEARCH
            # ------------------------------
            if cmd == "search":
                q = " ".join(parts[1:])
                results = self.search_by_name(q)

                for r in results:
                    print(f"  [{r['game_id']}] {r['title']}  ({r['match_score']:.0%})")
                    print(f"       tags: {r['tags'][:70]}")
                continue

            # ------------------------------
            # SIMILAR
            # ------------------------------
            if cmd == "similar":
                name = parts[1] if len(parts) > 1 else ""
                k = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 10

                for r in self.find_similar(name, k):
                    print(f"  {r['rank']}. [{r['game_id']}] {r['title']}  {r['similarity']} ({r['pct']}%)  {r['rating']}")
                    print(f"       tags: {r['tags']}")
                continue

            # ------------------------------
            # VIBE
            # ------------------------------
            if cmd == "vibe":
                query = " ".join(parts[1:])
                if not query:
                    print("  Usage: vibe <describe what you want>")
                    continue

                print(f"\n  Vibe results for: '{query}'")

                q_emb = self.model.encode([query], normalize_embeddings=False)[0]
                raw_results = self._search_emb(q_emb, 10)

                for rank, (idx, score) in enumerate(raw_results[:10], 1):
                    row = self.df.iloc[int(idx)]
                    print(f"  {rank}. [{row['game_id']}] {row['title']}  {score:.2f}")
                    print(f"       tags: {str(row.get('tags',''))[:60]}")
                continue

            # ------------------------------
            # PERFORMANCE
            # ------------------------------
            if cmd == "performance":
                m = self.benchmark()
                print(f"\n  Benchmark ({m['queries']} queries):")
                for k, v in m.items():
                    print(f"    {k}: {v}")
                continue

            # ------------------------------
            # AUTO FALLBACK
            # ------------------------------
            print()

            if len(raw.split()) >= 2:
                print(f"  Interpreting as vibe query: '{raw}'\n")

                q_emb = self.model.encode([raw], normalize_embeddings=False)[0]
                raw_results = self._search_emb(q_emb, 10)

                for rank, (idx, score) in enumerate(raw_results[:10], 1):
                    row = self.df.iloc[int(idx)]
                    print(f"  {rank}. [{row['game_id']}] {row['title']}  {score:.2f}")
                    print(f"       tags: {str(row.get('tags',''))[:60]}")

            else:
                print(f"  Interpreting as search: '{raw}'\n")

                results = self.search_by_name(raw)
                for r in results:
                    print(f"  [{r['game_id']}] {r['title']}  ({r['match_score']:.0%})")
                    print(f"       tags: {r['tags'][:70]}")


# ------------------------------
# MAIN
# ------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", default="games_enriched_raw.csv")
    parser.add_argument("--embeddings", default="embeddings.npy")

    args = parser.parse_args()

    tester = SearchTester(args.games, args.embeddings)
    tester.load()
    tester.interactive()


if __name__ == "__main__":
    main()