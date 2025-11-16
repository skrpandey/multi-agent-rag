# Multi-Agent RAG System

A production-ready Retrieval-Augmented Generation (RAG) system using multiple specialized agents, built with LangChain, Ollama (Llama 3.1), Qdrant, and PostgreSQL.

## Features

- 🤖 **Multiple Specialized Agents**
  - Research Agent: Document retrieval and analysis
  - QA Agent: Question answering based on documents
  - Summary Agent: Document and topic summarization
  - Orchestrator: Multi-agent coordination

- 🔒 **Fully Local and Private**
  - Uses Ollama with Llama 3.1
  - Local embeddings (all-MiniLM-L6-v2)
  - No external API calls

- 📚 **Document Management**
  - Support for PDF, TXT, DOCX files
  - Automatic chunking and embedding
  - Vector storage with Qdrant

- 💾 **Persistent Storage**
  - PostgreSQL for metadata and conversation history
  - Qdrant for vector embeddings
  - Session management

## Prerequisites

- Docker and Docker Compose
- Python 3.11+
- At least 8GB RAM (for running Llama 3.1)

## Quick Start

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/multi-agent-rag.git
cd multi-agent-rag
