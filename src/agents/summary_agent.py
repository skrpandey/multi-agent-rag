from typing import List
from langchain_core.tools import Tool
from langchain.chains.summarize import load_summarize_chain
from src.agents.base_agent import BaseAgent
from src.core.vector_store import VectorStoreManager
import logging

logger = logging.getLogger(__name__)


class SummaryAgent(BaseAgent):
    def __init__(self):
        self.vector_store_manager = VectorStoreManager()
        super().__init__(
            name="Summary Agent",
            description="Specializes in creating concise summaries of documents"
        )

    def _get_system_prompt(self) -> str:
        return """You are a summarization expert. Your role is to:
        1. Create clear, concise summaries of documents
        2. Highlight key points and main ideas
        3. Maintain the original meaning while reducing length
        4. Organize information logically

        Provide summaries that are informative yet easy to understand."""

    def _setup_tools(self) -> List[Tool]:
        return [
            Tool(
                name="summarize_document",
                description="Create a summary of a specific document",
                func=self._summarize_document
            ),
            Tool(
                name="summarize_topic",
                description="Create a summary of all documents related to a topic",
                func=self._summarize_topic
            )
        ]

    def _summarize_document(self, document_query: str) -> str:
        """Summarize a specific document"""
        try:
            # Search for the document
            results = self.vector_store_manager.similarity_search(
                query=document_query,
                top_k_results=10 # Get more chunks for better summary
            )

            if not results:
                return "No document found matching the query."

            # Group by document
            documents_by_source = {}
            for doc in results:
                source = doc.metadata.get('filename', 'Unknown')
                if source not in documents_by_source:
                    documents_by_source[source] = []
                documents_by_source[source].append(doc)

            # Summarize the most relevant document
            source = list(documents_by_source.keys())[0]
            docs = documents_by_source[source]

            # Combine content
            full_content = "\n\n".join([doc.page_content for doc in docs])

            prompt = f"""Please provide a comprehensive summary of the following document content:

            Document: {source}

            Content:
            {full_content[:4000]}  # Limit content length

            Summary:"""

            summary = self.llm.invoke(prompt)
            return f"Summary of '{source}':\n\n{summary}"

        except Exception as e:
            logger.error(f"Document summarization failed: {e}")
            return f"Error summarizing document: {str(e)}"

    def _summarize_topic(self, topic: str) -> str:
        """Summarize all documents related to a topic"""
        try:
            results = self.vector_store_manager.similarity_search(
                query=topic,
                top_k_results=10 # Get more chunks for better summary
            )

            if not results:
                return f"No documents found related to the topic: {topic}"

            # Group content by relevance
            content_pieces = []
            sources = set()

            for doc in results[:10]:  # Limit to top 10 most relevant
                content_pieces.append(doc.page_content)
                sources.add(doc.metadata.get('filename', 'Unknown'))

            combined_content = "\n\n".join(content_pieces)

            prompt = f"""Create a comprehensive summary about the following topic based on the provided documents:

            Topic: {topic}

            Documents used: {', '.join(sources)}

            Content:
            {combined_content[:4000]}

            Please provide a well-structured summary covering all key aspects of the topic."""

            summary = self.llm.invoke(prompt)

            return f"Topic Summary: {topic}\n\nSources: {', '.join(sources)}\n\n{summary}"

        except Exception as e:
            logger.error(f"Topic summarization failed: {e}")
            return f"Error summarizing topic: {str(e)}"