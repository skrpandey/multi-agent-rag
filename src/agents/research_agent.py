from typing import List
from langchain_core.tools import Tool
from src.agents.base_agent import BaseAgent
from src.core.vector_store import VectorStoreManager
from src.utils.config import settings
import logging

logger = logging.getLogger(__name__)


class ResearchAgent(BaseAgent):
    def __init__(self):
        self.vector_store_manager = VectorStoreManager()
        super().__init__(
            name="Research Agent",
            description="Specializes in finding and retrieving relevant information from documents"
        )

    def _get_system_prompt(self) -> str:
        return """You are a research assistant specializing in finding relevant information from documents.
        Your job is to:
        1. Search through the document database to find relevant information
        2. Provide accurate references and citations
        3. Highlight the most relevant passages
        4. Suggest related documents if available

        Always cite your sources and be precise in your responses."""

    def _setup_tools(self) -> List[Tool]:
        return [
            Tool(
                name="search_documents",
                description="Search for relevant documents based on a query",
                func=self._search_documents
            ),
            Tool(
                name="get_document_context",
                description="Get extended context around a specific passage",
                func=self._get_document_context
            )
        ]

    def _search_documents(self, query: str) -> str:
        """Search for relevant documents"""
        try:
            results = self.vector_store_manager.similarity_search(
                query=query,
                top_k_results=settings.top_k_results
            )

            if not results:
                return "No relevant documents found for the query."

            response = "Found the following relevant information:\n\n"
            for i, doc in enumerate(results, 1):
                response += f"{i}. From '{doc.metadata.get('filename', 'Unknown')}' (Page {doc.metadata.get('page', 'N/A')}):\n"
                response += f"   {doc.page_content[:300]}...\n\n"

            return response

        except Exception as e:
            logger.error(f"Document search failed: {e}")
            return f"Error searching documents: {str(e)}"

    def _get_document_context(self, document_id: str) -> str:
        """Get extended context from a document"""
        # Implementation for getting more context around a specific passage
        return "Extended context retrieval not yet implemented"