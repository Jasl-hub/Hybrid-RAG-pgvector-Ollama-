import asyncio
from typing import List
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.backend.core.config import settings


# ─── Local model path ─────────────────────────────────────────────────────────
EMBEDDING_MODEL_PATH = settings.embedding_model_local_path
# ─────────────────────────────────────────────────────────────────────────────


class EmbeddingService:
    """
    Generates Dense Vector embeddings using a local SentenceTransformer model.
    Uses mxbai-embed-large-v1 loaded from local safetensors weights.
    No internet connection or API token required.
    """

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Embedder] Loading embedding model from: {EMBEDDING_MODEL_PATH}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_PATH)
            self.model = AutoModel.from_pretrained(EMBEDDING_MODEL_PATH).to(self.device)
            self.model.eval()
        except Exception as e:
            raise RuntimeError(
                f"Failed to load embedding model from '{EMBEDDING_MODEL_PATH}'. "
                "Verify the local model files are complete and readable."
            ) from e
        print(f"[Embedder] Embedding model loaded successfully.")

    def _encode_texts(self, texts: List[str]) -> List[List[float]]:
        """Encode text list with mean pooling + L2 normalization."""
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        token_embeddings = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * attention_mask, dim=1)
        counts = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        embeddings = summed / counts
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().tolist()

    async def embed_text(self, text: str, is_query: bool = True) -> List[float]:
        """
        Embed a single text string.
        For queries, prepends the required mxbai-embed-large-v1 query prefix.
        """
        if is_query:
            text = f"Represent this sentence for searching relevant passages: {text}"
        loop = asyncio.get_running_loop()
        embeddings = await loop.run_in_executor(self._executor, lambda: self._encode_texts([text]))
        return embeddings[0]

    async def embed_passage(self, text: str) -> List[float]:
        """Embed a document passage (no query prefix)."""
        return await self.embed_text(text, is_query=False)

    async def embed_batch(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """
        Embed multiple texts efficiently in a single batch call.
        Much faster than embedding one-by-one for large document sets.
        """
        if is_query:
            texts = [
                f"Represent this sentence for searching relevant passages: {t}"
                for t in texts
            ]
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: self._encode_texts(texts))


# Instantiate globally
embedder = EmbeddingService()


if __name__ == "__main__":
    async def test():
        result = await embedder.embed_text("What is specific heat capacity?")
        print(f"Embedding dimension: {len(result)}")
        print(f"First 5 values: {result[:5]}")
        print("Local embedding model working correctly!")

    asyncio.run(test())