"""SQLAlchemy 2.0 declarative models for the TruthGuard Truth Ledger."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Authority tier mapping (1=highest statute/law -> 5=lowest email)
DOC_TYPE_AUTHORITY_TIER: dict[str, int] = {
    "statute": 1,
    "act": 1,
    "law": 1,
    "policy": 2,
    "circular": 2,
    "amendment": 2,
    "manual": 3,
    "notice": 3,
    "other": 3,
    "faq": 4,
    "email": 5,
}


def authority_tier_for_doc_type(doc_type: Optional[str]) -> int:
    """Return the integer authority tier (1..5) for a document type."""
    if not doc_type:
        return 3
    return DOC_TYPE_AUTHORITY_TIER.get(doc_type.strip().lower(), 3)


class Base(DeclarativeBase):
    """Base class for all TruthGuard ORM models."""


class Document(Base):
    """Source document stored with its normalized full text and content hash."""

    __tablename__ = "documents"

    doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    issuer: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    doc_type: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    issue_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    effective_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    content_hash: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    full_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    chunks: Mapped[list[DocumentChunk]] = relationship(
        "DocumentChunk", back_populates="document", cascade="all, delete-orphan"
    )
    claims: Mapped[list[Claim]] = relationship(
        "Claim", back_populates="document", cascade="all, delete-orphan"
    )
    rejected_claims: Mapped[list[RejectedClaim]] = relationship(
        "RejectedClaim", back_populates="document", cascade="all, delete-orphan"
    )


class DocumentChunk(Base):
    """Stored structural chunk with full-text search vector and dense embedding."""

    __tablename__ = "chunks"

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        nullable=False,
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    page: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    section_title: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(384), nullable=True)
    tsv: Mapped[Optional[str]] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', coalesce(text, '') || ' ' || coalesce(section_title, ''))",
            persisted=True,
        ),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped[Document] = relationship("Document", back_populates="chunks")
    claims: Mapped[list[Claim]] = relationship("Claim", back_populates="chunk")

    __table_args__ = (
        Index("ix_chunks_tsv_gin", "tsv", postgresql_using="gin"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_chunks_doc_id", "doc_id"),
    )


class Claim(Base):
    """Verified atomic claim tied to an exact character span in a Document."""

    __tablename__ = "claims"

    claim_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chunks.chunk_id", ondelete="SET NULL"),
        nullable=True,
    )
    claim_text: Mapped[str] = mapped_column(Text, nullable=False)
    subject: Mapped[str] = mapped_column(String(512), nullable=False)
    predicate: Mapped[str] = mapped_column(String(256), nullable=False)
    raw_attribute: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    unit: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    scope: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    effective_from: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    effective_to: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    authority_tier: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="approved", server_default="approved"
    )
    review_state: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="auto_accepted",
        server_default="auto_accepted",
    )
    qualifiers: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict
    )
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    page: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    section_title: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    needs_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(384), nullable=True)
    tsv: Mapped[Optional[str]] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', coalesce(claim_text, '') || ' ' || coalesce(subject, ''))",
            persisted=True,
        ),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped[Document] = relationship("Document", back_populates="claims")
    chunk: Mapped[Optional[DocumentChunk]] = relationship(
        "DocumentChunk", back_populates="claims"
    )

    @property
    def attribute(self) -> str:
        """Ledger attribute alias for `predicate`."""
        return self.predicate

    __table_args__ = (
        Index("ix_claims_tsv_gin", "tsv", postgresql_using="gin"),
        Index(
            "ix_claims_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_claims_subject_predicate", "subject", "predicate"),
        Index("ix_claims_doc_id", "doc_id"),
        Index("ix_claims_chunk_id", "chunk_id"),
        Index("ix_claims_status", "status"),
    )


class SupersessionLink(Base):
    """Directed link or conflict edge between two claims."""

    __tablename__ = "supersession_links"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    new_claim_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("claims.claim_id", ondelete="CASCADE"),
        nullable=False,
    )
    old_claim_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("claims.claim_id", ondelete="CASCADE"),
        nullable=False,
    )
    link_type: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    method: Mapped[str] = mapped_column(String(64), nullable=False)

    new_claim: Mapped[Claim] = relationship("Claim", foreign_keys=[new_claim_id])
    old_claim: Mapped[Claim] = relationship("Claim", foreign_keys=[old_claim_id])


class RejectedClaim(Base):
    """Audit log of LLM-proposed claims rejected during code verification."""

    __tablename__ = "rejected_claims"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    doc_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        nullable=True,
    )
    raw_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    reason: Mapped[str] = mapped_column(String(256), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped[Optional[Document]] = relationship(
        "Document", back_populates="rejected_claims"
    )


class CriticRun(Base):
    """Audit log of /ask Critic verification runs (never mutates ledger tables)."""

    __tablename__ = "critic_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    as_of: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    asker_scope: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    rounds: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    llm_calls: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    report: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    final_draft: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (Index("ix_critic_runs_created_at", "created_at"),)


class ResolverRun(Base):
    """Audit log of Step 5 Resolver Authority Calculus runs (never mutates ledger tables)."""

    __tablename__ = "resolver_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    as_of: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    asker_scope: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    overall_status: Mapped[str] = mapped_column(String(32), nullable=False)
    report: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (Index("ix_resolver_runs_created_at", "created_at"),)
