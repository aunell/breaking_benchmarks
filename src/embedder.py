"""
Text embedding functionality.
"""

import logging
from typing import List
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import hashlib
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)


class TextEmbedder:
    """Embeds text using HuggingFace transformer models."""

    def __init__(self, model_name: str, batch_size: int = 32, max_length: int = 512, cache_dir: str = ".embedding_cache"):
        """
        Initialize the embedder.

        Args:
            model_name: HuggingFace model identifier
            batch_size: Batch size for embedding
            max_length: Maximum sequence length
            cache_dir: Directory to cache embeddings
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

        logger.info(f"Loading embedding model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(self.device)
        self.model.eval()

        logger.info(f"Embedding model loaded on {self.device}")
        logger.info(f"Embedding cache directory: {self.cache_dir}")

    def _get_cache_key(self, texts: List[str]) -> str:
        """Generate cache key from texts and model config."""
        # Create hash from texts, model name, and max_length
        text_hash = hashlib.md5('|'.join(texts).encode()).hexdigest()
        model_slug = self.model_name.replace('/', '_')
        return f"{model_slug}_{self.max_length}_{text_hash}"

    def embed(self, texts: List[str], use_cache: bool = True) -> np.ndarray:
        """
        Embed a list of texts with caching support.

        Args:
            texts: List of strings to embed
            use_cache: Whether to use cached embeddings if available

        Returns:
            numpy array of embeddings (shape: [len(texts), embedding_dim])
        """
        # Check cache
        if use_cache:
            cache_key = self._get_cache_key(texts)
            cache_path = self.cache_dir / f"{cache_key}.pkl"

            if cache_path.exists():
                logger.info(f"Loading embeddings from cache: {cache_path}")
                with open(cache_path, 'rb') as f:
                    result = pickle.load(f)
                logger.info(f"Loaded cached embeddings. Shape: {result.shape}")
                return result

        # Compute embeddings
        embeddings = []

        logger.info(f"Embedding {len(texts)} texts...")
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Embedding"):
            batch = texts[i:i + self.batch_size]

            # Tokenize
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            ).to(self.device)

            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**encoded)

                # Mean pooling
                attention_mask = encoded['attention_mask']
                token_embeddings = outputs.last_hidden_state
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(
                    token_embeddings.size()
                ).float()
                batch_embeddings = torch.sum(
                    token_embeddings * input_mask_expanded, 1
                ) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

            embeddings.append(batch_embeddings.cpu().numpy())

        result = np.vstack(embeddings)
        logger.info(f"Embedding complete. Shape: {result.shape}")

        # Save to cache
        if use_cache:
            logger.info(f"Saving embeddings to cache: {cache_path}")
            with open(cache_path, 'wb') as f:
                pickle.dump(result, f)

        return result

    def __del__(self):
        """Clean up GPU memory."""
        if hasattr(self, 'model'):
            del self.model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
