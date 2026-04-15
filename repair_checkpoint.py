"""
repair_checkpoint.py — Checkpoint Recovery Utility (V2)
=========================================================
Validates and repairs corrupted embedding checkpoint files.
Run this if 02_build_and_embed.py crashes mid-generation.

Usage:
    python repair_checkpoint.py                          # Auto-detect and repair
    python repair_checkpoint.py --checkpoint path.pkl   # Specific checkpoint
    python repair_checkpoint.py --list                  # List all checkpoints
    python repair_checkpoint.py --merge a.pkl b.pkl     # Merge two checkpoints
"""

import argparse
import glob
import logging
import os
import pickle
from datetime import datetime
from typing import Optional, List

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

CHECKPOINT_DIR = "checkpoints"


class CheckpointRepair:
    """Validates, repairs, and merges embedding checkpoints."""

    def __init__(self, checkpoint_dir: str = CHECKPOINT_DIR):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    # ── Discovery ──────────────────────────────────────────────────────────────

    def list_checkpoints(self) -> List[dict]:
        """List all available checkpoints with metadata."""
        pattern = os.path.join(self.checkpoint_dir, "*.pkl")
        files = sorted(glob.glob(pattern))

        results = []
        for f in files:
            try:
                with open(f, "rb") as fh:
                    data = pickle.load(fh)
                results.append({
                    "file": f,
                    "timestamp": data.get("timestamp", "unknown"),
                    "model_name": data.get("model_name", "unknown"),
                    "games_processed": data.get("games_processed", "?"),
                    "embedding_shape": (
                        np.array(data["embeddings"]).shape
                        if "embeddings" in data
                        else "missing"
                    ),
                    "status": "valid",
                })
            except Exception as e:
                results.append({"file": f, "status": f"corrupted: {e}"})

        return results

    # ── Loading ────────────────────────────────────────────────────────────────

    def load_checkpoint(self, checkpoint_file: str) -> dict:
        """Load and return checkpoint data."""
        if not os.path.exists(checkpoint_file):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")
        with open(checkpoint_file, "rb") as f:
            return pickle.load(f)

    # ── Validation ─────────────────────────────────────────────────────────────

    def validate_checkpoint(self, checkpoint: dict) -> tuple:
        """
        Validate checkpoint integrity.

        Returns:
            (is_valid: bool, issues: list[str])
        """
        issues = []

        if "embeddings" not in checkpoint:
            issues.append("Missing 'embeddings' key")
        elif not isinstance(checkpoint["embeddings"], np.ndarray):
            try:
                checkpoint["embeddings"] = np.array(checkpoint["embeddings"], dtype=np.float32)
            except Exception as e:
                issues.append(f"Cannot convert embeddings to numpy: {e}")

        if "game_ids" not in checkpoint:
            issues.append("Missing 'game_ids' key")

        if "embeddings" in checkpoint and "game_ids" in checkpoint:
            embs = checkpoint["embeddings"]
            ids = checkpoint["game_ids"]
            if hasattr(embs, "shape") and len(ids) != embs.shape[0]:
                issues.append(
                    f"Shape mismatch: {embs.shape[0]} embeddings vs {len(ids)} game_ids"
                )

        if "embeddings" in checkpoint and isinstance(checkpoint["embeddings"], np.ndarray):
            embs = checkpoint["embeddings"]
            nan_count = int(np.isnan(embs).sum())
            inf_count = int(np.isinf(embs).sum())
            if nan_count > 0:
                issues.append(f"{nan_count} NaN values in embeddings")
            if inf_count > 0:
                issues.append(f"{inf_count} Inf values in embeddings")

        return len(issues) == 0, issues

    # ── Repair ─────────────────────────────────────────────────────────────────

    def repair_corrupted_checkpoint(self, checkpoint_file: str) -> Optional[dict]:
        """
        Attempt to repair a corrupted checkpoint.

        Strategies:
        1. Convert embeddings to proper dtype
        2. Replace NaN/Inf with zeros
        3. Truncate to matched length if game_ids and embeddings differ
        4. Reconstruct missing metadata

        Returns:
            Repaired checkpoint dict, or None if repair failed
        """
        logger.info(f"Attempting repair: {checkpoint_file}")

        try:
            checkpoint = self.load_checkpoint(checkpoint_file)
        except Exception as e:
            logger.error(f"Cannot open checkpoint: {e}")
            return None

        is_valid, issues = self.validate_checkpoint(checkpoint)
        if is_valid:
            logger.info("Checkpoint is already valid — no repair needed.")
            return checkpoint

        logger.warning(f"Issues found: {issues}")
        repaired = dict(checkpoint)

        # Strategy 1: Ensure embeddings are numpy float32
        if "embeddings" in repaired:
            try:
                repaired["embeddings"] = np.array(
                    repaired["embeddings"], dtype=np.float32
                )
            except Exception as e:
                logger.error(f"Cannot convert embeddings: {e}")
                return None

        # Strategy 2: Replace NaN/Inf
        if isinstance(repaired.get("embeddings"), np.ndarray):
            embs = repaired["embeddings"]
            nan_mask = ~np.isfinite(embs)
            if nan_mask.any():
                embs[nan_mask] = 0.0
                repaired["embeddings"] = embs
                logger.info(f"Replaced {nan_mask.sum()} NaN/Inf values with 0.")

        # Strategy 3: Truncate to matching length
        if "embeddings" in repaired and "game_ids" in repaired:
            embs = repaired["embeddings"]
            ids = repaired["game_ids"]
            min_len = min(len(ids), embs.shape[0])
            if len(ids) != embs.shape[0]:
                logger.warning(f"Truncating to {min_len} (was embs={embs.shape[0]}, ids={len(ids)})")
                repaired["embeddings"] = embs[:min_len]
                repaired["game_ids"] = ids[:min_len]
                repaired["games_processed"] = min_len

        # Strategy 4: Fill missing metadata
        if "timestamp" not in repaired:
            repaired["timestamp"] = datetime.now().isoformat()
        if "games_processed" not in repaired and "game_ids" in repaired:
            repaired["games_processed"] = len(repaired["game_ids"])

        is_valid, remaining_issues = self.validate_checkpoint(repaired)
        if is_valid:
            # Save repaired checkpoint
            repaired_file = checkpoint_file.replace(".pkl", "_repaired.pkl")
            with open(repaired_file, "wb") as f:
                pickle.dump(repaired, f)
            logger.info(f"Repaired checkpoint saved: {repaired_file}")
            return repaired
        else:
            logger.error(f"Repair failed. Remaining issues: {remaining_issues}")
            return None

    # ── Resume ─────────────────────────────────────────────────────────────────

    def resume_embedding_generation(
        self,
        checkpoint_file: str,
        games_file: str,
        embeddings_output: str,
    ) -> dict:
        """
        Resume embedding generation from a valid (or repaired) checkpoint.
        Delegates to 02_build_and_embed.py's EmbeddingBuilder.
        """
        from build_and_embed import EmbeddingBuilder

        builder = EmbeddingBuilder()
        return builder.run_pipeline(
            games_file=games_file,
            output_embedding_file=embeddings_output,
            resume=True,
        )

    # ── Merge ──────────────────────────────────────────────────────────────────

    def merge_checkpoints(self, checkpoint_files: List[str], output_file: str) -> dict:
        """
        Merge multiple partial checkpoints into one combined checkpoint.
        Useful when an embedding run was split across multiple sessions.
        """
        all_embeddings = []
        all_game_ids = []

        for f in checkpoint_files:
            try:
                ckpt = self.load_checkpoint(f)
                is_valid, issues = self.validate_checkpoint(ckpt)
                if not is_valid:
                    logger.warning(f"Skipping invalid checkpoint {f}: {issues}")
                    continue
                all_embeddings.append(ckpt["embeddings"])
                all_game_ids.extend(ckpt["game_ids"])
                logger.info(f"Merged {len(ckpt['game_ids'])} games from {f}")
            except Exception as e:
                logger.warning(f"Could not load {f}: {e}")

        if not all_embeddings:
            return {"error": "No valid checkpoints to merge"}

        merged_embeddings = np.vstack(all_embeddings)
        merged = {
            "embeddings": merged_embeddings,
            "game_ids": all_game_ids,
            "games_processed": len(all_game_ids),
            "timestamp": datetime.now().isoformat(),
            "merged_from": checkpoint_files,
        }

        with open(output_file, "wb") as f:
            pickle.dump(merged, f)

        report = {
            "merged_games": len(all_game_ids),
            "embedding_shape": str(merged_embeddings.shape),
            "output": output_file,
        }
        logger.info(f"Merge complete: {report}")
        return report


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Checkpoint Repair Utility")
    parser.add_argument("--checkpoint", help="Path to checkpoint file to repair")
    parser.add_argument("--list", action="store_true", help="List all checkpoints")
    parser.add_argument("--merge", nargs="+", help="Checkpoint files to merge")
    parser.add_argument("--merge-output", default="checkpoints/merged.pkl")
    parser.add_argument("--checkpoint-dir", default=CHECKPOINT_DIR)
    args = parser.parse_args()

    repair = CheckpointRepair(checkpoint_dir=args.checkpoint_dir)

    if args.list:
        checkpoints = repair.list_checkpoints()
        if not checkpoints:
            print("No checkpoints found.")
        for c in checkpoints:
            print(f"\n  File: {c['file']}")
            for k, v in c.items():
                if k != "file":
                    print(f"    {k}: {v}")

    elif args.merge:
        result = repair.merge_checkpoints(args.merge, args.merge_output)
        print(f"\nMerge result: {result}")

    elif args.checkpoint:
        result = repair.repair_corrupted_checkpoint(args.checkpoint)
        if result:
            print(f"\nRepair successful. games_processed={result.get('games_processed')}")
        else:
            print("\nRepair failed. Consider starting embedding generation from scratch.")

    else:
        # Auto-detect latest checkpoint and validate
        checkpoints = repair.list_checkpoints()
        if not checkpoints:
            print("No checkpoints found in", args.checkpoint_dir)
            return

        latest = checkpoints[-1]
        print(f"\nLatest checkpoint: {latest['file']}")
        print(f"Status: {latest['status']}")

        if "corrupted" in str(latest["status"]):
            print("\nAttempting repair...")
            result = repair.repair_corrupted_checkpoint(latest["file"])
            if result:
                print("Repair successful!")
            else:
                print("Repair failed.")
        else:
            print("Checkpoint is valid — no repair needed.")


if __name__ == "__main__":
    main()
