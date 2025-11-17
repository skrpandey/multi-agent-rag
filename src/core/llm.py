from langchain_ollama import OllamaLLM
from langchain_core.callbacks import CallbackManagerForLLMRun
from src.utils.config import settings
import logging

logger = logging.getLogger(__name__)

class LLMManager:
    def __init__(self):
        self.llm = None
        self._initialize_llm()

    def _initialize_llm(self):
        """Initialize the LLM instance"""
        try:
            self.llm = OllamaLLM(
                base_url=settings.ollama_base_url,
                model=settings.ollama_model,
                temperature=settings.temperature,
                num_predict=2048,
                top_k=10,
                top_p=0.95,
            )
            logger.info(f"Initialized LLM instance for {settings.ollama_model}")
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            raise

    def get_llm(self):
        """Get the LLM instance"""
        return self.llm