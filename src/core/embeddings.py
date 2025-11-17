from langchain_huggingface import  HuggingFaceEmbeddings
from src.utils.config import settings
import logging
logger = logging.getLogger(__name__)



class EmbeddingManager:
    def __init__(self):
        self.embeddings = None
        self._initialize_embeddings()

    def _initialize_embeddings(self):
        # initialize the embedding model
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=settings.embedding_model,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info(f"Initialized embeddings with model: {settings.embedding_model}")
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {e}")
            raise

    def get_embeddings(self):
        """Get the model embeddings instance"""
        return self.embeddings
