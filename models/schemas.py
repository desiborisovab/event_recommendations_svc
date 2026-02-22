from typing import List, Optional
from pydantic import BaseModel, Field


# ── Individual recommendation

class RecommendedEvent(BaseModel):
    """A single recommended event with its score and feature breakdown."""

    # Identity
    event_id:int
    score: float = Field(..., description="Model's predicted engagement probability (0–1)")

    # Event metadata
    category: Optional[str] = None
    subcategory: Optional[str] = None
    description: Optional[str] = None
    city: Optional[str] = None
    country: Optional[str] = None
    price: Optional[float] = None
    start_time: Optional[str] = None

    # Feature breakdown for debugging and explainability
    content_sim:  Optional[float] = Field(None, description="Content similarity between user profile and event (0–1)")
    same_city: Optional[float] = Field(None, description="1 if user and event share the same city")
    same_country: Optional[float] = Field(None, description="1 if user and event share the same country")
    imminence: Optional[float] = Field(None, description="How soon the event starts — closer to 1 means imminent")
    interest_overlap: Optional[float] = Field(None, description="Jaccard similarity between user interests and event tags (0–1)")
    popularity: Optional[float] = Field(None, description="Recency-weighted engagement score across all users")
    user_cat_aff: Optional[float] = Field(None, description="User's historical affinity for this event's category (0–1)")


# ── Top-level response

class RecommendationResponse(BaseModel):
    """Response envelope returned by GET /recommendations/{user_id}."""
    user_id: int
    k: int = Field(..., description="Number of results requested")
    results: List[RecommendedEvent]


# ── Error

class ErrorResponse(BaseModel):
    detail: str