from sqlalchemy import Column, Integer, String, Text, DateTime, MetaData, func, JSON, Float, Index
from sqlalchemy.orm import declarative_base, Mapped, mapped_column
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from pgvector.sqlalchemy import Vector
from src.backend.core.config import settings
import datetime

# Create a naming convention to avoid constraint naming issues during migrations
metadata = MetaData(naming_convention={
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s"
})

Base = declarative_base(metadata=metadata)

class DocumentChunk(Base):
    """
    SQLAlchemy model representing a chunked document extracted via Docling.
    Stores Dense vectors (via pgvector) and Sparse vectors (via tsvector) for Hybrid Search.
    """
    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(String, index=True, nullable=False)
    
    # Store plain text content
    content: Mapped[str] = mapped_column(Text, nullable=False)

    # Store any metadata (e.g. page number, headings extracted from docling)
    metadata_: Mapped[dict] = mapped_column(JSONB, default={}, nullable=False)

    # Dense Vector: N-dimensions based on the model (e.g., 768 for nomic-embed)
    embedding: Mapped[list[float]] = mapped_column(
        Vector(settings.vector_dimensions), 
        nullable=False
    )

    # Sparse Vector: Used for keyword search / BM25 fallback in Postgres
    # Updated automatically by a PostgreSQL trigger in production, but here we can populate it manual or via text search.
    # Note: tsvector requires native postgres functions to generate proper keywords
    #text_search_vector: Mapped[str] = mapped_column(TSVECTOR)
    text_search_vector: Mapped[str | None] = mapped_column(TSVECTOR, nullable=True)

    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), 
        server_default=func.now()
    )

# Adding an HNSW Index for fast approximate nearest neighbor search on the embedding
Index(
    "ix_document_chunks_embedding",
    DocumentChunk.embedding,
    postgresql_using="hnsw",
    postgresql_with={"m": 16, "ef_construction": 64},
    postgresql_ops={"embedding": "vector_cosine_ops"},
)

# Standard GIN index for text search
Index(
    "ix_document_chunks_text_search_vector",
    DocumentChunk.text_search_vector,
    postgresql_using="gin",
)
