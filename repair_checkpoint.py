"""
repair_checkpoint.py — Checkpoint Recovery Utility (V3)
=========================================================
Validates and repairs the embedding checkpoint written by 02_build_and_embed.py.

Checkpoint format (must match 02_build_and_embed.py):
    checkpoints/embedding_checkpoint_meta.pkl  -> {timestamp, model_name, games_processed, game_ids}
    checkpoints/checkpoint_embs.npy            -> float32 array (games_processed, dim)

Usage:
    python repair_checkpoint.py            # Validate the checkpoint
    python repair_checkpoint.py --repair   # Fix NaN/Inf, dtype and length mismatches in place
    python repair_checkpoint.py --resume   # Validate, then re-run 02_build_and_embed.py
"""

import argparse
import importlib.util
import logging
import os
import pickle
import shutil
from datetime import datetime
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

CHECKPOINT_DIR = "checkpoints"
META_NAME = "embedding_checkpoint_meta.pkl"
EMBS_NAME = "checkpoint_embs.npy"


class CheckpointRepair:
    def __init__(self, checkpoint_dir: str = CHECKPOINT_DIR):
        self.meta_path = os.path.join(checkpoint_dir, META_NAME)
        self.embs_path = os.path.join(checkpoint_dir, EMBS_NAME)

    def load(self) -> Tuple[Optional[dict], Optional[np.ndarray], list]:
        issues = []
        meta, embs = None, None
        if not os.path.exists(self.meta_path):
            issues.append(f"Missing {self.meta_path}")
        else:
            try:
                with open(self.meta_path, "rb") as f:
                    meta = pickle.load(f)
            except Exception as e:
                issues.append(f"Cannot read metadata: {e}")
        if not os.path.exists(self.embs_path):
            issues.append(f"Missing {self.embs_path}")
        else:
            try:
                embs = np.load(self.embs_path)
            except Exception as e:
                issues.append(f"Cannot read embeddings: {e}")
        return meta, embs, issues

    def validate(self, meta: Optional[dict], embs: Optional[np.ndarray]) -> list:
        issues = []
        if meta is None or embs is None:
            return issues
        ids = meta.get("game_ids", [])
        if not ids:
            issues.append("Metadata has no game_ids")
        if embs.ndim != 2:
            issues.append(f"Embeddings should be 2-D, got shape {embs.shape}")
            return issues
        if len(ids) != embs.shape[0]:
            issues.append(f"Shape mismatch: {embs.shape[0]} embeddings vs {len(ids)} game_ids")
        if meta.get("games_processed") != embs.shape[0]:
            issues.append(f"games_processed={meta.get('games_processed')} but {embs.shape[0]} rows")
        if embs.dtype != np.float32:
            issues.append(f"dtype is {embs.dtype}, expected float32")
        bad = int((~np.isfinite(embs)).sum())
        if bad:
            issues.append(f"{bad} NaN/Inf values")
        zero_rows = int((np.abs(embs).sum(axis=1) == 0).sum())
        if zero_rows:
            issues.append(f"{zero_rows} all-zero rows (those games will match nothing)")
        return issues

    def report(self) -> bool:
        meta, embs, issues = self.load()
        issues += self.validate(meta, embs)
        if meta:
            print(f"  model:           {meta.get('model_name')}")
            print(f"  timestamp:       {meta.get('timestamp')}")
            print(f"  games_processed: {meta.get('games_processed')}")
        if embs is not None:
            print(f"  embeddings:      {embs.shape} {embs.dtype}")
        if issues:
            print("  Issues:\n    - " + "\n    - ".join(issues))
        else:
            print("  Checkpoint is valid.")
        return not issues

    def repair(self) -> bool:
        meta, embs, issues = self.load()
        if meta is None or embs is None:
            logger.error(f"Cannot repair: {issues}")
            return False

        for p in (self.meta_path, self.embs_path):
            shutil.copy2(p, p + ".bak")
        logger.info("Backups written (*.bak).")

        embs = np.asarray(embs, dtype=np.float32)
        bad = ~np.isfinite(embs)
        if bad.any():
            embs[bad] = 0.0
            logger.info(f"Replaced {int(bad.sum())} NaN/Inf values with 0.")

        ids = list(meta.get("game_ids", []))
        n = min(len(ids), embs.shape[0])
        if len(ids) != embs.shape[0]:
            logger.warning(f"Truncating to {n} rows (embs={embs.shape[0]}, ids={len(ids)}).")
        meta["game_ids"] = ids[:n]
        meta["games_processed"] = n
        meta["timestamp"] = datetime.now().isoformat()
        meta["repaired"] = True
        embs = embs[:n]

        with open(self.meta_path, "wb") as f:
            pickle.dump(meta, f)
        np.save(self.embs_path, embs)

        remaining = self.validate(meta, embs)
        remaining = [i for i in remaining if "all-zero" not in i]
        if remaining:
            logger.error(f"Remaining issues: {remaining}")
            return False
        logger.info("Checkpoint repaired. Note: 02_build_and_embed.py only reuses it if its "
                    "game_ids match the current CSV exactly; otherwise it re-encodes everything.")
        return True


def resume():
    """Re-run the embedding stage (it reuses the checkpoint when it matches the CSV)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "02_build_and_embed.py")
    spec = importlib.util.spec_from_file_location("build_and_embed", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EmbeddingBuilder().run(resume=True)


def main():
    parser = argparse.ArgumentParser(description="Checkpoint Repair Utility")
    parser.add_argument("--checkpoint-dir", default=CHECKPOINT_DIR)
    parser.add_argument("--repair", action="store_true", help="Repair the checkpoint in place (backs up first)")
    parser.add_argument("--resume", action="store_true", help="Re-run 02_build_and_embed.py afterwards")
    args = parser.parse_args()

    cr = CheckpointRepair(args.checkpoint_dir)
    print("\nCheckpoint status:")
    ok = cr.report()
    if args.repair and not ok:
        ok = cr.repair()
    if args.resume:
        print(resume())


if __name__ == "__main__":
    main()
