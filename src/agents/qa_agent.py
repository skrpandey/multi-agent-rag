from typing import List, Dict, Any, Optional
from langchain_core.tools import Tool
from langchain.chains import RetrievalQA
from src.agents.base_agent import BaseAgent
from src.core.vector_store import VectorStoreManager
from src.utils.config import settings
import logging

logger = logging.getLogger(__name__)


class QAAgent(BaseAgent):
    def __init__(self):
        self.vector_store_manager = VectorStoreManager()
        super().__init__(
            name="QA Agent",
            description="Specializes in answering questions based on document content"
        )

    def _get_system_prompt(self) -> str:
        return """You are a question-answering assistant. Your role is to:
        1. Answer questions accurately based on the provided documents
        2. If you don't know the answer, say so clearly
        3. Provide specific references to support your answers
        4. Explain complex concepts in simple terms when needed

        Base your answers only on the information provided in the documents."""

    def _setup_tools(self) -> List[Tool]:
        tools = []

        # Only create retrieval tools if vector store is initialized
        if self.vector_store_manager.is_initialized():
            try:
                # Create QA chain
                qa_chain = RetrievalQA.from_chain_type(
                    llm=self.llm,
                    chain_type="stuff",
                    retriever=self.vector_store_manager.get_retriever(
                        search_kwargs={"k": settings.top_k_results}
                    ),
                    return_source_documents=True
                )

                tools.append(
                    Tool(
                        name="qa_with_sources",
                        description="Answer questions and provide source documents",
                        func=lambda q: self._qa_with_sources(qa_chain, q)
                    )
                )
            except Exception as e:
                logger.warning(f"Could not create QA chain: {e}")

        # Always include basic answer tool
        tools.append(
            Tool(
                name="answer_question",
                description="Answer questions based on document content",
                func=self._answer_question
            )
        )

        return tools

    def run(self, input_text: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Override run to handle vector store availability"""
        if not self.vector_store_manager.is_initialized():
            return {
                "success": False,
                "error": "Vector store not initialized. Please upload documents first.",
                "agent": self.name
            }

        return super().run(input_text, session_id)

    def _answer_question(self, question: str) -> str:
        """Answer a question based on documents"""
        try:
            if not self.vector_store_manager.is_initialized():
                return "No documents are loaded. Please upload documents first."

            results = self.vector_store_manager.similarity_search(
                query=question,
                k=settings.top_k_results
            )

            if not results:
                return "I couldn't find any relevant information to answer your question."

            context = "\n\n".join([doc.page_content for doc in results])

            prompt = f"""Based on the following context, answer the question.
            If you cannot answer based on the context, say so.

            Context:
            {context}

            Question: {question}

            Answer:"""

            response = self.llm.invoke(prompt)
            return response

        except Exception as e:
            logger.error(f"Failed to answer question: {e}")
            return f"Error answering question: {str(e)}"

    def _qa_with_sources(self, qa_chain, question: str) -> str:
        """Answer with source citations"""
        try:
            result = qa_chain.invoke({"query": question})

            answer = result["result"]
            sources = result.get("source_documents", [])

            response = f"Answer: {answer}\n\nSources:\n"
            for i, doc in enumerate(sources, 1):
                response += f"{i}. {doc.metadata.get('filename', 'Unknown')} - Page {doc.metadata.get('page', 'N/A')}\n"

            return response

        except Exception as e:
            logger.error(f"QA with sources failed: {e}")
            return f"Error: {str(e)}"