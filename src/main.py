from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from pydantic import BaseModel
from typing import List, Optional
import uuid
from pathlib import Path
import shutil

from src.agents.orchestrator import Orchestrator
from src.core.document_loader import DocumentLoader
from src.core.vector_store import VectorStoreManager
from src.core.database import init_db, get_db
from src.utils.config import settings

# Initialize FastAPI app
app = FastAPI(title="Multi-Agent RAG System", version="1.0.0")

# Initialize components
orchestrator = Orchestrator()
document_loader = DocumentLoader()
vector_store_manager = VectorStoreManager()

# Initialize database
init_db()


# Request/Response models
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    use_multi_agent: bool = False


class DocumentUploadResponse(BaseModel):
    success: bool
    message: str
    document_count: int


class QueryResponse(BaseModel):
    success: bool
    result: dict
    session_id: str


@app.on_event("startup")
async def startup_event():
    """Initialize system on startup"""
    # Ensure directories exist
    settings.documents_path.mkdir(parents=True, exist_ok=True)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Multi-Agent RAG System",
        "endpoints": {
            "/docs": "API documentation",
            "/upload": "Upload documents",
            "/query": "Query the system",
            "/agents": "List available agents"
        }
    }


@app.post("/upload", response_model=DocumentUploadResponse)
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload documents to the system"""
    try:
        uploaded_count = 0

        for file in files:
            # Save file
            file_path = settings.documents_path / file.filename
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            # Load and process document
            documents = document_loader.load_document(file_path)
            chunks = document_loader.split_documents(documents)

            # Add to vector store
            vector_store_manager.add_documents(chunks)
            uploaded_count += 1

        return DocumentUploadResponse(
            success=True,
            message=f"Successfully uploaded {uploaded_count} documents",
            document_count=uploaded_count
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_system(request: QueryRequest):
    """Query the multi-agent system"""
    try:
        # Generate session ID if not provided
        session_id = request.session_id or str(uuid.uuid4())

        if request.use_multi_agent:
            result = orchestrator.multi_agent_task(request.query, session_id)
        else:
            result = orchestrator.route_request(request.query, session_id)

        return QueryResponse(
            success=result["success"],
            result=result,
            session_id=session_id
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/agents")
async def list_agents():
    """List available agents"""
    return {
        "agents": [
            {
                "name": "Research Agent",
                "type": "research",
                "description": "Finds and retrieves relevant information from documents"
            },
            {
                "name": "QA Agent",
                "type": "qa",
                "description": "Answers questions based on document content"
            },
            {
                "name": "Summary Agent",
                "type": "summary",
                "description": "Creates summaries of documents or topics"
            }
        ]
    }


@app.delete("/documents")
async def clear_documents():
    """Clear all documents from the system"""
    try:
        vector_store_manager.delete_collection()
        vector_store_manager._initialize_vector_store()

        # Clear document files
        for file in settings.documents_path.iterdir():
            if file.is_file():
                file.unlink()

        return {"success": True, "message": "All documents cleared"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Check system health"""
    try:
        # Check Qdrant
        qdrant_status = "unhealthy"
        try:
            vector_store_manager.client.get_collections()
            qdrant_status = "healthy"
        except:
            pass

        # Check PostgreSQL
        postgres_status = "unhealthy"
        try:
            with get_db() as db:
                db.execute("SELECT 1")
                postgres_status = "healthy"
        except:
            pass

        # Check Ollama
        ollama_status = "unhealthy"
        try:
            import requests
            response = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                ollama_status = "healthy"
        except:
            pass

        # Check vector store
        vector_store_status = "initialized" if vector_store_manager.is_initialized() else "not initialized"

        return {
            "status": "healthy" if all([
                qdrant_status == "healthy",
                postgres_status == "healthy",
                ollama_status == "healthy"
            ]) else "unhealthy",
            "services": {
                "qdrant": qdrant_status,
                "postgres": postgres_status,
                "ollama": ollama_status,
                "vector_store": vector_store_status
            }
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }

# Example endpoint using database
@app.get("/sessions/{session_id}/history")
async def get_session_history(session_id: str, db: Session = Depends(get_db)):
    """Get conversation history for a session"""
    try:
        from src.core.database import DatabaseManager
        history = DatabaseManager.get_conversation_history(session_id)
        return {
            "session_id": session_id,
            "history": [
                {
                    "user_input": h.user_input,
                    "agent_response": h.agent_response,
                    "agent_type": h.agent_type,
                    "created_at": h.created_at.isoformat()
                }
                for h in history
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)