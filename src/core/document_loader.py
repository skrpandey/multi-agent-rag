from typing import List, Dict, Any
from pathlib import Path

from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    DirectoryLoader, PyPDFLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.utils.config import settings
from src.core.database import sessionLocal, DocumentMetadata
import logging
import hashlib
from datetime import datetime

logger = logging.getLogger(__name__)

class DocumentLoader:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def load_document(self, document_path: Path) -> List[Document]:
        """Load a document from a given path"""
        try:
            file_extension = document_path.suffix.lower()
            if file_extension == ".pdf":
                loader = PyPDFLoader(str(document_path))
            elif file_extension == ".txt":
                loader = TextLoader(str(document_path))
            elif file_extension in [".docx", ".doc"]:
                loader = UnstructuredWordDocumentLoader(str(document_path))
            else:
                raise Exception(f"Unsupported file extension: {file_extension}")

            documents = loader.load()
            # add metadata
            for doc in documents:
                doc.metadata.update({
                    'source': str(document_path),
                    'filename': document_path.name,
                    'file_type': file_extension,
                    'document_id': self._generate_document_id(document_path)
                })

            # store metadata in postgresSQL
            self._store_document_metadata(document_path, documents[0].metadata['document_id'])

            return documents
        except Exception as e:
            logger.error(f"Failed to load document: {e}")
            raise


    def load_directory(self, directory_path: Path) -> List[Document]:
        """Load all documents from a directory"""
        all_documents = []

        for file_path in directory_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in ['.pdf', '.txt', '.docx', '.doc']:
                try:
                    documents = self.load_document(file_path)
                    all_documents.extend(documents)
                except Exception as e:
                    logger.error(f"Skipping file {file_path}: {e}")
                    continue

        return all_documents


    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        return self.text_splitter.split_documents(documents)

    def _generate_document_id(self, file_path: Path) -> str:
        """Generate unique document ID"""
        content = f"{file_path.name}_{file_path.stat().st_mtime}"
        return hashlib.md5(content.encode()).hexdigest()

    def _store_document_metadata(self, file_path: Path, document_id:str):
        """store document metadata in postgres"""
        db = sessionLocal()

        try:
            # check document already exists
            existing = db.query(DocumentMetadata).filter_by(document_id=document_id).first()
            if not existing:
                metadata = DocumentMetadata(
                    document_id=document_id,
                    filename=file_path.name,
                    file_type=file_path.suffix.lower(),
                    extra_data={
                        'size': file_path.stat().st_size,
                        'modified': file_path.stat().st_mtime
                    }
                )
                db.add(metadata)
                db.commit()
        finally:
            db.close()