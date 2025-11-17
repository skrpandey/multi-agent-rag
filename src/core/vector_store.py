from typing import List, Dict, Any, Optional
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from qdrant_client.http.exceptions import UnexpectedResponse
from src.core.embeddings import EmbeddingManager
from src.utils.config import settings
import logging
import uuid

logger = logging.getLogger(__name__)


class VectorStoreManager:
    def __init__(self):
        self.client = None
        self.vector_store = None
        self.embedding_manager = EmbeddingManager()
        self._initialize_client()
        self._initialize_vector_store()

    def _initialize_client(self):
        """Initialize Qdrant client"""
        try:
            self.client = QdrantClient(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                api_key=settings.qdrant_api_key if settings.qdrant_api_key else None,
                timeout=30
            )
            # Test connection
            self.client.get_collections()
            logger.info(f"Connected to Qdrant at {settings.qdrant_host}:{settings.qdrant_port}")
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant: {e}")
            logger.error("Make sure Qdrant is running. Start it with: docker run -p 6333:6333 qdrant/qdrant")
            raise

    def _initialize_vector_store(self):
        """Initialize vector store"""
        if not self.client:
            raise ValueError("Qdrant client not initialized")

        try:
            # Get embedding dimension
            embeddings = self.embedding_manager.get_embeddings()
            sample_embedding = embeddings.embed_query("test")
            embedding_dim = len(sample_embedding)

            # Check if collection exists
            try:
                collection_info = self.client.get_collection(settings.qdrant_collection)
                logger.info(f"Collection '{settings.qdrant_collection}' already exists")
            except (UnexpectedResponse, Exception):
                # Create collection if it doesn't exist
                logger.info(f"Creating collection '{settings.qdrant_collection}'")
                self.client.create_collection(
                    collection_name=settings.qdrant_collection,
                    vectors_config=VectorParams(
                        size=embedding_dim,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created collection with dimension {embedding_dim}")

            # Initialize vector store
            self.vector_store = QdrantVectorStore(
                client=self.client,
                collection_name=settings.qdrant_collection,
                embedding=embeddings
            )

            if self.vector_store is None:
                raise ValueError("Failed to initialize vector store")

            logger.info("Vector store initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            self.vector_store = None
            raise

    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to vector store"""
        if not self.vector_store:
            raise ValueError("Vector store not initialized")

        try:
            # Add unique IDs to documents
            for doc in documents:
                if "id" not in doc.metadata:
                    doc.metadata["id"] = str(uuid.uuid4())

            ids = self.vector_store.add_documents(documents)
            logger.info(f"Added {len(documents)} documents to vector store")
            return ids
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise

    def similarity_search(
            self,
            query: str,
            k: int = None,
            filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """Search for similar documents"""
        if not self.vector_store:
            logger.warning("Vector store not initialized, returning empty results")
            return []

        try:
            k = k or settings.top_k_results
            results = self.vector_store.similarity_search(
                query=query,
                k=k,
                filter=filter
            )
            return results
        except Exception as e:
            logger.error(f"Failed to search documents: {e}")
            return []

    def get_retriever(self, **kwargs):
        """Get a retriever from the vector store"""
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Make sure Qdrant is running and documents are loaded.")

        return self.vector_store.as_retriever(**kwargs)

    def delete_collection(self):
        """Delete the entire collection"""
        try:
            if self.client:
                self.client.delete_collection(settings.qdrant_collection)
                logger.info(f"Deleted collection: {settings.qdrant_collection}")
                # Reinitialize after deletion
                self._initialize_vector_store()
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            raise

    def is_initialized(self) -> bool:
        """Check if vector store is properly initialized"""
        return self.vector_store is not None