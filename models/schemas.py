"""Pydantic schemas for HR chatbot."""

from pydantic import BaseModel, Field
from typing import Literal, List, Optional


class SourceCitation(BaseModel):
    """Source citation for explainability."""
    policy_name: str = Field(
        description="Name of the policy document"
    )
    page: Optional[int] = Field(
        default=None,
        description="Page number in the document (if available)"
    )
    chunk_text: str = Field(
        description="The relevant text chunk from the document"
    )
    confidence_score: float = Field(
        description="Relevance/confidence score (0.0 to 1.0)"
    )


class HRResponse(BaseModel):
    """Structured response from HR chatbot"""
    answer_type: Literal["company_policy", "general_knowledge"] = Field(
        description="Type of answer: company_policy if from HR documents, general_knowledge if from general HR knowledge"
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence level: high if clear answer, medium if partial info, low if uncertain"
    )
    answer: str = Field(
        description="The actual answer to the employee's question"
    )
    tool_used: str = Field(
        description="Name of the tool used to answer the question"
    )
    sources: List[SourceCitation] = Field(
        default_factory=list,
        description="List of source citations for company policy answers"
    )
