"""Persistent ChromaDB semantic long-term memory for MultiAgentWorkflow and AIServer."""

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

if __package__:
    from .config.agent_config import EMBEDDING_MODEL, OLLAMA_CPU_URL
else:
    from config.agent_config import EMBEDDING_MODEL, OLLAMA_CPU_URL


class LongTermPersonaMemory:
    """CPU-backed ChromaDB vector store for validated agent lessons and preferences."""

    COLLECTION_NAME = "persona_long_term_memory"

    def __init__(
        self,
        persist_dir: str = "/home/wrichter/Documents/Code/Projects/Python/processors/AI/chromePersonaMemoryDb",
        cpu_ollama_url: str = OLLAMA_CPU_URL,
        embed_model: str = EMBEDDING_MODEL,
        min_rank: int = 1,
    ) -> None:
        """Initialize ChromaDB paths, embedding parameters, and lazy vector store handle."""
        self.persist_dir: str = str(Path(persist_dir))
        self.cpu_ollama_url: str = cpu_ollama_url.rstrip("/")
        self.embed_model: str = embed_model
        self.min_rank: int = int(min_rank)
        self.vector_db: Optional[Chroma] = None

    def _get_vector_db(self) -> Chroma:
        """Lazily initialize ChromaDB backed by CPU Ollama embeddings."""
        if self.vector_db is None:
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            embeddings = OllamaEmbeddings(
                model=self.embed_model,
                base_url=self.cpu_ollama_url,
            )
            self.vector_db = Chroma(
                collection_name=self.COLLECTION_NAME,
                embedding_function=embeddings,
                persist_directory=self.persist_dir,
            )
        return self.vector_db

    @staticmethod
    def build_memory_id(category: str, topic: str, lesson: str) -> str:
        """Compute a deterministic SHA-256 ID for deduplicating memory entries."""
        raw = f"{category.strip().lower()}::{topic.strip().lower()}::{lesson.strip()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def sync_validated_memories(self, memories: List[Dict[str, Any]]) -> int:
        """Upsert validated (rank >= min_rank) memories from SQLite into ChromaDB."""
        eligible = [
            item
            for item in (memories or [])
            if int(item.get("rank", 0)) >= self.min_rank
            and str(item.get("lesson", "")).strip()
        ]
        if not eligible:
            return 0

        db = self._get_vector_db()
        docs: List[Document] = []
        ids: List[str] = []

        for item in eligible:
            category = str(item.get("category", "general")).strip() or "general"
            topic = str(item.get("topic", "general")).strip() or "general"
            lesson = str(item.get("lesson", "")).strip()
            rank = int(item.get("rank", 1))
            memory_type = str(item.get("memory_type") or "validated_lesson")
            updated_at = str(item.get("updated_at") or "")

            doc_id = self.build_memory_id(category, topic, lesson)
            page_text = f"[{category}] {topic}: {lesson}"
            metadata = {
                "category": category,
                "topic": topic,
                "lesson": lesson,
                "rank": rank,
                "memory_type": memory_type,
                "updated_at": updated_at,
            }
            ids.append(doc_id)
            docs.append(Document(page_content=page_text, metadata=metadata))

        try:
            db.delete(ids=ids)
        except Exception:
            pass
        db.add_documents(documents=docs, ids=ids)
        return len(docs)

    def recall(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Semantically retrieve top-k validated lessons matching query, ordered by rank."""
        clean_query = str(query or "").strip()
        if not clean_query:
            return []

        try:
            db = self._get_vector_db()
            results = db.similarity_search_with_score(clean_query, k=max(1, int(top_k)))
        except Exception:
            return []

        recalled: List[Dict[str, Any]] = []
        for doc, distance in results:
            meta = dict(doc.metadata or {})
            lesson = str(meta.get("lesson") or doc.page_content).strip()
            if not lesson:
                continue
            recalled.append(
                {
                    "category": str(meta.get("category", "general")),
                    "topic": str(meta.get("topic", "general")),
                    "lesson": lesson,
                    "rank": int(meta.get("rank", 1)),
                    "memory_type": str(meta.get("memory_type", "semantic_recall")),
                    "distance": round(float(distance), 4),
                }
            )

        recalled.sort(key=lambda entry: entry.get("rank", 0), reverse=True)
        return recalled
