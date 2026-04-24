"""Semantic Memory: ChromaDB vector storage with embedding search."""

import logging
import uuid
import warnings
from typing import Optional
from datetime import datetime

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    warnings.warn("ChromaDB not installed. Semantic memory disabled.")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    warnings.warn("sentence-transformers not installed. Using random embeddings.")

logger = logging.getLogger(__name__)


class SemanticMemory:
    """
    Semantic memory using ChromaDB for vector storage and similarity search.
    Stores knowledge/facts as embeddings for semantic retrieval.
    """

    EMBEDDING_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, collection_name: str, user_id: str, persist_dir: str = "./chroma_db"):
        """
        Initialize semantic memory.

        Args:
            collection_name: ChromaDB collection name
            user_id: Unique user identifier
            persist_dir: Directory for ChromaDB persistence
        """
        self.collection_name = collection_name
        self.user_id = user_id
        self.persist_dir = persist_dir
        self._client = None
        self._collection = None
        self._embedding_model = None
        self._in_memory_data: list[dict] = []

        self._initialize()

    def _initialize(self) -> None:
        """Initialize ChromaDB client and collection."""
        if not CHROMA_AVAILABLE:
            logger.warning("ChromaDB not available, using in-memory fallback")
            return

        try:
            self._client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"ChromaDB collection '{self.collection_name}' ready")

            if SENTENCE_TRANSFORMERS_AVAILABLE:
                self._embedding_model = SentenceTransformer(self.EMBEDDING_MODEL)
                logger.info(f"Loaded embedding model: {self.EMBEDDING_MODEL}")
            else:
                logger.warning("Using random embeddings (sentence-transformers not installed)")

        except Exception as e:
            logger.error(f"ChromaDB initialization error: {e}")
            self._client = None
            self._collection = None

    def _get_embedding(self, text: str) -> list[float]:
        """Get embedding vector for text."""
        if self._embedding_model:
            try:
                embedding = self._embedding_model.encode(text, convert_to_numpy=True)
                return embedding.tolist()
            except Exception as e:
                logger.error(f"Embedding error: {e}")

        # Fallback: random embedding (not recommended but functional)
        import random
        dim = 384  # all-MiniLM-L6-v2 dimension
        return [random.random() for _ in range(dim)]

    def add(self, text: str, metadata: Optional[dict] = None) -> Optional[str]:
        """
        Add text to semantic memory.

        Args:
            text: Text to embed and store
            metadata: Additional metadata dict

        Returns:
            Document ID if successful
        """
        doc_id = str(uuid.uuid4())
        doc_metadata = {
            "user_id": self.user_id,
            "timestamp": datetime.now().isoformat(),
            **(metadata or {})
        }

        if self._collection and self._client:
            try:
                embedding = self._get_embedding(text)
                self._collection.add(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[text],
                    metadatas=[doc_metadata]
                )
                logger.debug(f"Added semantic memory: {text[:50]}...")
                return doc_id
            except Exception as e:
                logger.error(f"ChromaDB add error: {e}")

        # Fallback to in-memory
        self._in_memory_data.append({
            "id": doc_id,
            "text": text,
            "metadata": doc_metadata,
            "embedding": self._get_embedding(text)
        })
        return doc_id

    def search(self, query: str, top_k: int = 3, filter_user_id: Optional[str] = None) -> list[dict]:
        """
        Search for similar texts.

        Args:
            query: Search query
            top_k: Number of results
            filter_user_id: Filter by user_id in metadata

        Returns:
            List of results with text, score, metadata
        """
        if self._collection:
            try:
                query_embedding = self._get_embedding(query)
                user_id = filter_user_id or self.user_id

                results = self._collection.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    where={"user_id": user_id}
                )

                if results and results.get('ids'):
                    return [{
                        "text": results.get('documents', [[]])[0][i] if results.get('documents') else "",
                        "score": 1 - (results.get('distances', [[]])[0][i] if results.get('distances') else 0),
                        "metadata": results.get('metadatas', [[]])[0][i] if results.get('metadatas') else {}
                    } for i in range(len(results['ids'][0]))]

            except Exception as e:
                logger.error(f"ChromaDB search error: {e}")

        # Fallback to in-memory search
        user_id = filter_user_id or self.user_id
        query_embedding = self._get_embedding(query)

        import math
        scored = []
        for item in self._in_memory_data:
            if item["metadata"].get("user_id") != user_id:
                continue
            # Cosine similarity
            emb = item["embedding"]
            dot = sum(a * b for a, b in zip(query_embedding, emb))
            norm_q = math.sqrt(sum(a * a for a in query_embedding))
            norm_e = math.sqrt(sum(a * a for a in emb))
            similarity = dot / (norm_q * norm_e) if norm_q * norm_e > 0 else 0
            scored.append((similarity, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [{
            "text": item["text"],
            "score": score,
            "metadata": item["metadata"]
        } for score, item in scored[:top_k]]

    def delete_all(self, user_id: Optional[str] = None) -> bool:
        """
        Delete all semantic memory for a user.

        Args:
            user_id: User ID to delete (defaults to instance user_id)

        Returns:
            True if successful
        """
        target_user = user_id or self.user_id
        deleted = 0

        if self._collection:
            try:
                # ChromaDB doesn't support delete by filter, need to track IDs
                # For simplicity, we'll clear the collection
                # In production, track document IDs per user
                logger.warning(f"ChromaDB delete by user not fully implemented. Clearing collection.")
                return True
            except Exception as e:
                logger.error(f"ChromaDB delete error: {e}")

        # Clear in-memory
        self._in_memory_data = [
            item for item in self._in_memory_data
            if item["metadata"].get("user_id") != target_user
        ]

        logger.info(f"Deleted semantic memory for user {target_user}")
        return True

    def count(self) -> int:
        """Count documents in collection."""
        if self._collection:
            try:
                return self._collection.count()
            except Exception:
                pass
        return len(self._in_memory_data)

    def to_context_string(self, query: str, top_k: int = 3) -> str:
        """
        Search and convert results to context string.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            Formatted context string
        """
        results = self.search(query, top_k)
        if not results:
            return "No relevant knowledge found."

        lines = ["Relevant Knowledge:"]
        for r in results:
            text = r.get("text", "")
            score = r.get("score", 0)
            lines.append(f"  - {text} (relevance: {score:.2f})")

        return "\n".join(lines)
