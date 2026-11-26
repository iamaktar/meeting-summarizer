import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from core.config import get_genai_client, settings
from core.transcriber import chunk_text

logger = logging.getLogger(__name__)


class MeetingRAG:
    """Lightweight persistent local vector store backed by NumPy cosine similarity."""

    def __init__(self, store_path: Optional[Path] = None) -> None:
        self.store_path = store_path or settings.VECTOR_STORE_PATH
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict] = self._load()

    def _load(self) -> List[Dict]:
        if not self.store_path.exists():
            return []
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception as exc:
            logger.warning("Failed to load vector store, starting fresh: %s", exc)
            return []

    def _save(self) -> None:
        self.store_path.write_text(
            json.dumps(self.records, ensure_ascii=False), encoding="utf-8"
        )

    def _local_hash_embedding(self, text: str, dim: int = 256) -> List[float]:
        """Deterministic local fallback vector if the remote embedding API is unavailable."""
        vec = np.zeros(dim, dtype=np.float32)
        tokens = re.findall(r"\w+", text.lower())
        for tok in tokens:
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def _embed_texts(self, texts: List[str], batch_size: int = 20) -> List[List[float]]:
        try:
            client = get_genai_client()
            vectors: List[List[float]] = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                result = client.models.embed_content(
                    model=settings.EMBEDDING_MODEL,
                    contents=batch,
                )
                for emb in result.embeddings:
                    vectors.append(list(emb.values))
            return vectors
        except Exception as exc:
            logger.warning("Remote embedding failed (%s). Using local vector fallback.", exc)
            return [self._local_hash_embedding(t) for t in texts]

    def index_meeting(self, meeting_id: str, title: str, transcript: str) -> int:
        chunks = chunk_text(transcript, chunk_size=300, overlap=50)
        if not chunks:
            return 0

        embeddings = self._embed_texts(chunks)
        self.records = [r for r in self.records if r.get("meeting_id") != meeting_id]

        for idx, (chunk, vec) in enumerate(zip(chunks, embeddings)):
            self.records.append(
                {
                    "id": f"{meeting_id}_chunk_{idx}",
                    "meeting_id": meeting_id,
                    "title": title,
                    "chunk_index": idx,
                    "text": chunk,
                    "embedding": vec,
                }
            )

        self._save()
        logger.info("Indexed %d chunks for meeting_id=%s", len(chunks), meeting_id)
        return len(chunks)

    def list_meetings(self) -> List[dict]:
        seen: Dict[str, str] = {}
        for rec in self.records:
            mid = rec.get("meeting_id")
            if mid and mid not in seen:
                seen[mid] = rec.get("title", "Untitled Meeting")
        return [{"meeting_id": k, "title": v} for k, v in seen.items()]

    def query(
        self, question: str, meeting_id: Optional[str] = None, top_k: int = 5
    ) -> Tuple[str, List[str]]:
        if not self.records:
            return "No meetings have been indexed yet. Upload a meeting first.", []

        candidates = (
            [r for r in self.records if r.get("meeting_id") == meeting_id]
            if meeting_id
            else self.records
        )
        if not candidates:
            return "No relevant context found for the selected meeting.", []

        target_dim = len(candidates[0]["embedding"])
        query_raw = self._embed_texts([question])[0]
        if len(query_raw) != target_dim:
            query_raw = self._local_hash_embedding(question, dim=target_dim)

        query_vec = np.array(query_raw, dtype=np.float32)
        valid_candidates = [c for c in candidates if len(c["embedding"]) == target_dim]
        matrix = np.array([c["embedding"] for c in valid_candidates], dtype=np.float32)

        q_norm = np.linalg.norm(query_vec) + 1e-10
        m_norms = np.linalg.norm(matrix, axis=1) + 1e-10
        scores = (matrix @ query_vec) / (m_norms * q_norm)

        k = min(top_k, len(valid_candidates))
        top_indices = np.argsort(scores)[::-1][:k]

        context_blocks: List[str] = []
        sources: List[str] = []
        for idx in top_indices:
            rec = valid_candidates[int(idx)]
            label = f"{rec.get('title', 'Meeting')} (ID: {rec.get('meeting_id')}, Chunk {rec.get('chunk_index')})"
            sources.append(label)
            context_blocks.append(f"Source: {label}\nContent: {rec['text']}")

        context_str = "\n\n---\n\n".join(context_blocks)
        prompt = (
            "You are an AI assistant answering questions strictly from meeting transcripts.\n"
            "If the answer is not in the context, say you don't have enough information.\n\n"
            f"CONTEXT:\n{context_str}\n\n"
            f"QUESTION: {question}\n\nANSWER:"
        )

        client = get_genai_client()
        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=prompt,
        )
        return response.text or "Unable to generate an answer.", list(dict.fromkeys(sources))
