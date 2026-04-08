"""
Embedding models for medical text.

Wraps PubMedBERT and provides single-text and batch-embedding APIs.
All inference runs on the best available device (MPS / CUDA / CPU).
"""

from typing import List

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

from medbot.core.config import settings


class MedicalEmbeddingModel:
    """Medical-specific embedding model wrapper.

    A single model instance on the best available accelerator.
    """

    def __init__(self, model_name: str | None = None):
        """
        Initialize medical embedding model.

        Supported models (set via EMBEDDING_MODEL in .env):
        - dmis-lab/biobert-v1.1
        - emilyalsentzer/Bio_ClinicalBERT
        - microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext
        """
        model_name = model_name or settings.EMBEDDING_MODEL

        # Use MPS (Metal Performance Shaders) if available, otherwise fallback
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Using device: MPS (Metal Performance Shaders)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("Using device: CUDA")
        else:
            self.device = torch.device("cpu")
            print("Using device: CPU")

        # Load tokenizer and model — single copy on the accelerator
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    # ── Core Embedding Methods ───────────────────────────────────

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts on the accelerator device."""
        inputs = self.tokenizer(
            texts, return_tensors="pt", truncation=True, max_length=512, padding=True
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).cpu().numpy()

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        return self._embed_texts([text])[0]

    def embed_batch(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        """Batch embedding with automatic micro-batching."""
        embeddings: List[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_result = self._embed_texts(batch)
            embeddings.extend(batch_result)

        embeddings_array = np.array(embeddings)
        if len(embeddings_array.shape) != 2:
            raise ValueError(
                f"Embeddings must be a 2D array, but got shape {embeddings_array.shape}"
            )
        return embeddings_array
