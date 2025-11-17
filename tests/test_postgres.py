#!/usr/bin/env python3
"""Test PostgreSQL connection and setup"""

import sys
import psycopg2
from psycopg2 import sql
from sqlalchemy import create_engine, text
from src.utils.config import settings
from src.core.database import init_db, get_db, Base, engine
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_raw_connection():
    """Test raw psycopg2 connection"""
    print("\n1. Testing raw PostgreSQL connection...")
    try:
        conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            database=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password
        )
        cursor = conn.cursor()
        cursor.execute("SELECT version();")
        version = cursor.fetchone()
        print(f"✓ Connected to PostgreSQL: {version[0]}")
        cursor.close()
        conn.close()
        return True
    except Exception as e:
        print(f"✗ Failed to connect: {e}")
        return False


def test_sqlalchemy_connection():
    """Test SQLAlchemy connection"""
    print("\n2. Testing SQLAlchemy connection...")
    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            print(f"✓ SQLAlchemy connection successful")
            return True
    except Exception as e:
        print(f"✗ SQLAlchemy connection failed: {e}")
        return False


def test_create_tables():
    """Test creating tables"""
    print("\n3. Testing table creation...")
    try:
        init_db()
        print("✓ Tables created successfully")

        # List all tables
        with engine.connect() as conn:
            result = conn.execute(text("""
                                       SELECT tablename
                                       FROM pg_tables
                                       WHERE schemaname = 'public'
                                       """))
            tables = [row[0] for row in result]
            print(f"  Tables in database: {', '.join(tables)}")
        return True
    except Exception as e:
        print(f"✗ Failed to create tables: {e}")
        return False


def test_database_operations():
    """Test basic database operations"""
    print("\n4. Testing database operations...")
    try:
        from src.core.database import DatabaseManager

        # Test storing conversation
        DatabaseManager.store_conversation(
            session_id="test-session",
            user_input="Test question",
            agent_response="Test response",
            agent_type="Test Agent",
            extra_data={"test": True}
        )
        print("✓ Stored test conversation")

        # Test retrieving conversation
        history = DatabaseManager.get_conversation_history("test-session")
        print(f"✓ Retrieved {len(history)} conversations")

        # Test storing document metadata
        DatabaseManager.store_document_metadata(
            document_id="test-doc-123",
            filename="test.pdf",
            file_type=".pdf",
            extra_data={"pages": 10}
        )
        print("✓ Stored document metadata")

        # Test retrieving documents
        docs = DatabaseManager.get_all_documents()
        print(f"✓ Retrieved {len(docs)} documents")

        return True
    except Exception as e:
        print(f"✗ Database operations failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("PostgreSQL Connection Test")
    print("=" * 50)
    print(f"Configuration:")
    print(f"  Host: {settings.postgres_host}")
    print(f"  Port: {settings.postgres_port}")
    print(f"  Database: {settings.postgres_db}")
    print(f"  User: {settings.postgres_user}")
    print(f"  URL: {settings.postgres_url}")

    tests = [
        test_raw_connection,
        test_sqlalchemy_connection,
        test_create_tables,
        test_database_operations
    ]

    results = []
    for test in tests:
        results.append(test())

    print("\n" + "=" * 50)
    print(f"Summary: {sum(results)}/{len(results)} tests passed")

    if not all(results):
        print("\nTroubleshooting:")
        print("1. Check if PostgreSQL is running:")
        print("   docker ps | grep postgres")
        print("2. Check PostgreSQL logs:")
        print("   docker logs postgres")
        print("3. Try connecting manually:")
        print(
            f"   psql -h {settings.postgres_host} -p {settings.postgres_port} -U {settings.postgres_user} -d {settings.postgres_db}")
        sys.exit(1)
    else:
        print("\n✅ All tests passed! PostgreSQL is properly configured.")


if __name__ == "__main__":
    main()