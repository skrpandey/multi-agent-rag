from sqlalchemy import create_engine, Column, String, DateTime, Text, JSON, Integer
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from datetime import datetime
from src.utils.config import settings
import logging
from contextlib import contextmanager
from typing import Generator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

Base = declarative_base()


class ConversationHistory(Base):
    __tablename__ = "conversation_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, index=True)
    user_input = Column(Text)
    agent_response = Column(Text)
    agent_type = Column(String)
    extra_data = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


class DocumentMetadata(Base):
    __tablename__ = "document_metadata"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String, unique=True, index=True)
    filename = Column(String)
    file_type = Column(String)
    upload_date = Column(DateTime, default=datetime.utcnow)
    extra_data = Column(JSON)


# Database connection
engine = create_engine(
    settings.postgres_url,
    pool_size=5,
    max_overflow=10,
    pool_pre_ping=True,
    echo=False
)
sessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Initialize database tables"""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
    except Exception as e:
        logger.error(f"Failed to create database tables: {e}")
        raise


def get_db() -> Generator[Session, None, None]:
    """Get database session - for use with FastAPI Depends"""
    db = sessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_context():
    """Get database session as context manager"""
    db = sessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


class DatabaseManager:
    """Manager class for database operations"""

    @staticmethod
    def store_conversation(session_id: str, user_input: str, agent_response: str, agent_type: str,
                           extra_data: dict = None):
        """Store a conversation in the database"""
        with get_db_context() as db:
            conversation = ConversationHistory(
                session_id=session_id,
                user_input=user_input,
                agent_response=agent_response,
                agent_type=agent_type,
                extra_data=extra_data or {}
            )
            db.add(conversation)
            db.commit()
            logger.info(f"Stored conversation for session {session_id}")

    @staticmethod
    def get_conversation_history(session_id: str, limit: int = 10):
        """Get conversation history for a session"""
        with get_db_context() as db:
            conversations = db.query(ConversationHistory).filter_by(
                session_id=session_id
            ).order_by(ConversationHistory.created_at.desc()).limit(limit).all()

            # Reverse to get chronological order
            return list(reversed(conversations))

    @staticmethod
    def store_document_metadata(document_id: str, filename: str, file_type: str, extra_data: dict = None):
        """Store document metadata"""
        with get_db_context() as db:
            existing = db.query(DocumentMetadata).filter_by(document_id=document_id).first()
            if not existing:
                doc_metadata = DocumentMetadata(
                    document_id=document_id,
                    filename=filename,
                    file_type=file_type,
                    extra_data=extra_data or {}
                )
                db.add(doc_metadata)
                db.commit()
                logger.info(f"Stored metadata for document {document_id}")

    @staticmethod
    def get_all_documents():
        """Get all document metadata"""
        with get_db_context() as db:
            return db.query(DocumentMetadata).all()

    @staticmethod
    def delete_conversation_history(session_id: str = None):
        """Delete conversation history"""
        with get_db_context() as db:
            query = db.query(ConversationHistory)
            if session_id:
                query = query.filter_by(session_id=session_id)
            count = query.count()
            query.delete()
            db.commit()
            logger.info(f"Deleted {count} conversation records")
            return count

    @staticmethod
    def delete_document_metadata(document_id: str = None):
        """Delete document metadata"""
        with get_db_context() as db:
            query = db.query(DocumentMetadata)
            if document_id:
                query = query.filter_by(document_id=document_id)
            count = query.count()
            query.delete()
            db.commit()
            logger.info(f"Deleted {count} document records")
            return count