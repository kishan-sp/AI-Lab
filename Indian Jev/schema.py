"""Input/output contracts and 1K-2K token state formatter for Indian Jev RAG gating."""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class QueryType(str, Enum):
    GREETING_CHITCHAT = "greeting_chitchat"
    GENERAL_KNOWLEDGE = "general_knowledge"
    PRIVATE_DOCS_RAG = "private_docs_rag"
    CLARIFICATION_NEEDED = "clarification_needed"


class Message(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str


class KBMetadata(BaseModel):
    kb_name: str = Field(..., description="Name of the knowledge base, e.g. 'Company HR & Policy'")
    description: str = Field(..., description="Short summary of what documents exist in the KB")
    domains: List[str] = Field(default_factory=list, description="e.g. ['finance', 'hr', 'product']")
    has_docs: bool = Field(default=True, description="Whether the KB currently has indexed documents")


class RAGGateInput(BaseModel):
    kb_metadata: KBMetadata
    history_summary: Optional[str] = Field(
        default=None,
        description="Rolling summary of older conversation turns beyond the recent window",
    )
    recent_messages: List[Message] = Field(
        default_factory=list,
        description="Last 6-10 turns of the conversation",
    )
    current_query: str = Field(..., min_length=1)


class NoulOutput(BaseModel):
    """Binary decision primitive with calibrated probability."""
    value: bool
    prob: float = Field(..., ge=0.0, le=1.0)


class ChoiceOutput(BaseModel):
    """Categorical decision primitive with calibrated probability distribution."""
    value: QueryType
    probs: Dict[QueryType, float]


class RAGGateDecision(BaseModel):
    """Strict typed output returned by Indian Jev in a single forward pass."""
    needs_rag: NoulOutput
    query_type: ChoiceOutput
    confidence_score: float = Field(..., ge=0.0, le=1.0)


def format_state_prompt(
    gate_input: RAGGateInput,
    max_chars: int = 6000,
) -> str:
    """Format KB metadata, rolling summary, recent turns, and current query within ~1K-2K tokens.

    Uses a character budget (~6000 chars ≈ 1500 tokens for English/Hinglish) and
    truncates oldest recent_messages first if needed, preserving KB metadata and current_query.
    """
    kb = gate_input.kb_metadata
    domains_str = ", ".join(kb.domains) if kb.domains else "general"
    header = (
        f"[KB_META]\n"
        f"name: {kb.kb_name}\n"
        f"has_docs: {kb.has_docs}\n"
        f"domains: {domains_str}\n"
        f"description: {kb.description}\n"
    )
    if gate_input.history_summary:
        header += f"\n[HISTORY_SUMMARY]\n{gate_input.history_summary.strip()}\n"

    footer = f"\n[CURRENT_QUERY]\nuser: {gate_input.current_query.strip()}\n[DECIDE]"

    budget = max_chars - len(header) - len(footer) - len("\n[RECENT_TURNS]\n")
    selected_turns: List[str] = []

    # Pack most recent turns first so newest context is never dropped
    for msg in reversed(gate_input.recent_messages):
        line = f"{msg.role}: {msg.content.strip()}"
        if budget - len(line) - 1 < 0:
            break
        selected_turns.append(line)
        budget -= len(line) + 1

    selected_turns.reverse()
    turns_block = "\n[RECENT_TURNS]\n" + ("\n".join(selected_turns) if selected_turns else "(none)")
    return f"{header}{turns_block}{footer}"

