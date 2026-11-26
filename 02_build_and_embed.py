"""
02_build_and_embed.py — Embedding Generation
==============================================
Stage 3 of the pipeline.

Model: sentence-transformers/multi-qa-mpnet-base-dot-v1
  - 768-dim embeddings (vs 384 for MiniLM)
  - Trained on QA/search pairs — better at matching "describe what you want"
    style queries to relevant documents
  - Stronger contextual understanding, less susceptible to title word overlap
    (fixes the "Elden Ring → Ring of Pain" lexical matching bug)

Text construction per game:
  title × 1       — once is enough; doubling caused lexical over-anchoring
  tags  × 1       — original order, transformer attention handles weighting
  description × 1 — truncated to 300 chars

Input:  games_enriched_raw.csv
Output: embeddings.npy, checkpoints/embedding_checkpoint_meta.pkl, checkpoints/checkpoint_embs.npy
"""

import logging
import os
import pickle
import time
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
torch.backends.cudnn.benchmark = True
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("pipeline.log"), logging.StreamHandler()],
)

CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_META = os.path.join(CHECKPOINT_DIR, "embedding_checkpoint_meta.pkl")
CHECKPOINT_EMBS = os.path.join(CHECKPOINT_DIR, "checkpoint_embs.npy")


class EmbeddingBuilder:
    def __init__(
        self,
        model_name: str = "sentence-transformers/multi-qa-mpnet-base-dot-v1",
        batch_size: int = 128,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = None
        self.device = "cpu"
        self.df: Optional[pd.DataFrame] = None
        self.embeddings: Optional[np.ndarray] = None
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────

    def load_game_data(self, games_file: str = "games_enriched_raw.csv") -> pd.DataFrame:
        if not os.path.exists(games_file):
            raise FileNotFoundError(games_file)

        df = pd.read_csv(games_file, low_memory=False)

        for col in ["title", "description", "tags"]:
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].fillna("").astype(str)

        if "app_id" in df.columns and "game_id" not in df.columns:
            df = df.rename(columns={"app_id": "game_id"})

        self.df = df
        logger.info(f"Loaded {len(df)} games. Columns: {df.columns.tolist()}")
        return df

    # ── Text Feature Extraction ───────────────────────────────────────────────

    def extract_text_features(self, df: Optional[pd.DataFrame] = None) -> List[str]:
        df = df if df is not None else self.df

        texts = []
        for _, row in df.iterrows():
            title = str(row.get("title", "")).strip()
            tags  = str(row.get("tags",  "")).strip()
            desc  = str(row.get("description", "")).strip()[:300]

            parts = [title]
            if tags:
                parts.append(tags)
            if desc:
                parts.append(desc)

            texts.append(". ".join(filter(None, parts)))

        avg_len = sum(len(t) for t in texts) / len(texts) if texts else 0
        logger.info(f"Built {len(texts)} text features. Average length: {avg_len:.0f} chars")
        return texts

    # ── Model ─────────────────────────────────────────────────────────────────

    def initialize_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = device
            logger.info(f"GPU available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                logger.info(f"GPU name: {torch.cuda.get_device_name(0)}")
            self.model = self.model.to(device)
            
            # Explicitly log the exact device being used
            actual_device = self.model.device
            logger.info(f"Model '{self.model_name}' loaded. Target: {device}, Actual: {actual_device}.")
            if actual_device.type == 'cpu':
                logger.warning("WARNING: PyTorch is running on CPU! Embedding 40k items will be slow.")
                
        except ImportError:
            raise ImportError("pip install sentence-transformers torch")

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def save_checkpoint(self, games_processed: int, embs_array: np.ndarray):
        """Saves metadata via pickle and large matrices via numpy to avoid memory bloat."""
        meta = {
            "timestamp": datetime.now().isoformat(),
            "model_name": self.model_name,
            "games_processed": games_processed,
            "game_ids": self.df["game_id"].tolist()[:games_processed] if self.df is not None else [],
        }
        
        # Save metadata
        with open(CHECKPOINT_META, "wb") as f:
            pickle.dump(meta, f)
            
        # Save heavy numpy array separately
        np.save(CHECKPOINT_EMBS, embs_array)
        logger.info(f"Checkpoint saved securely at {games_processed} games.")

    def load_checkpoint(self) -> Tuple[int, Optional[np.ndarray]]:
        if not os.path.exists(CHECKPOINT_META) or not os.path.exists(CHECKPOINT_EMBS):
            return 0, None
            
        try:
            with open(CHECKPOINT_META, "rb") as f:
                ckpt = pickle.load(f)
                
            if ckpt.get("model_name") != self.model_name:
                logger.info(f"Checkpoint model mismatch (Found: {ckpt.get('model_name')}). Ignoring.")
                return 0, None
                
            games_processed = ckpt.get("games_processed", 0)
            partial_embs = np.load(CHECKPOINT_EMBS)

            # The checkpoint is only reusable if it was built from the SAME games in the
            # SAME order — otherwise rows of embeddings.npy would point at the wrong game.
            current_ids = self.df["game_id"].tolist() if self.df is not None else []
            if ckpt.get("game_ids") != current_ids or partial_embs.shape[0] != len(current_ids):
                logger.info("Checkpoint was built from a different game list. Ignoring.")
                return 0, None
            
            logger.info(f"Resuming from checkpoint ({games_processed} games done).")
            return games_processed, partial_embs
        except Exception as e:
            logger.warning(f"Could not load checkpoint cleanly: {e}")
            return 0, None

    # ── Embedding Generation ──────────────────────────────────────────────────

    def generate_embeddings(
    self,
    texts: List[str],
    start_idx: int = 0,
    partial_embs: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Fast batch embedding using SentenceTransformer internal batching.
        Removes inefficient manual loop and leverages GPU properly.
        """

        # Note: partial resume isn't implemented — a checkpoint is only reused when it
        # already covers every game (see load_checkpoint); otherwise we re-encode all.

        logger.info(f"Encoding {len(texts)} texts using batch_size={self.batch_size}...")

        try:
            torch.set_grad_enabled(False)

            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=False,
                convert_to_numpy=True,
                device=self.device,
            )

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.warning("CUDA OOM — retrying with smaller batch_size=32...")
                torch.cuda.empty_cache()

                embeddings = self.model.encode(
                    texts,
                    batch_size=32,
                    show_progress_bar=True,
                    normalize_embeddings=False,
                    convert_to_numpy=True,
                    device=self.device,
                )
            else:
                raise e

        embeddings = np.array(embeddings, dtype=np.float32)

        logger.info(f"Finished encoding: shape={embeddings.shape}")

        return embeddings

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def run(
        self,
        games_file: str = "games_enriched_raw.csv",
        output_file: str = "embeddings.npy",
        resume: bool = True,
    ) -> dict:
        logger.info("=== Stage 3: Embedding Generation ===")
        t0 = time.time()

        self.load_game_data(games_file)
        self.initialize_model()

        start_idx = 0
        partial = None
        if resume:
            start_idx, partial = self.load_checkpoint()

        texts = self.extract_text_features()

        if start_idx >= len(texts):
            logger.info("All games already embedded. Skipping generation.")
            self.embeddings = partial
        else:
            logger.info(f"Generating embeddings for {len(texts) - start_idx} games...")
            self.embeddings = self.generate_embeddings(texts, start_idx=start_idx, partial_embs=partial)
            
            # Save final checkpoint to be safe
            self.save_checkpoint(len(self.df), self.embeddings)

        np.save(output_file, self.embeddings)
        size_mb = self.embeddings.nbytes / (1024 ** 2)
        logger.info(f"Saved raw dot-product embeddings {self.embeddings.shape} ({size_mb:.1f} MB) -> {output_file}")

        elapsed = time.time() - t0
        report = {
            "total_games":       len(self.df),
            "embedding_dim":     self.embeddings.shape[1],
            "model":             self.model_name,
            "processing_time_s": round(elapsed, 1),
            "avg_ms_per_game":   round(elapsed / len(self.df) * 1000, 2),
        }
        logger.info(f"=== Stage 3 Complete: {report} ===")
        return report


if __name__ == "__main__":
    EmbeddingBuilder(
        model_name="sentence-transformers/multi-qa-mpnet-base-dot-v1",
        batch_size=128,
    ).run(
        games_file="games_enriched_raw.csv",
        output_file="embeddings.npy",
        resume=True,
    )