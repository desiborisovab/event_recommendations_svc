import logging

from fastapi import APIRouter, Query

from core.config import settings
from models.schemas import RecommendationResponse, ErrorResponse
from services.recommender_service import get_recommendations

log = logging.getLogger(__name__)

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


@router.get("/health", tags=["ops"])
def health():
    """Liveness probe — returns 200 when the model is loaded and ready."""
    return {"status": "ok"}


@router.get(
    "/{user_id}",
    response_model=RecommendationResponse,
    responses={
        404: {"model": ErrorResponse, "description": "User not found"},
        500: {"model": ErrorResponse, "description": "Model error"},
    },
    summary="Get top-K event recommendations for a user",
)
def recommendations(
    user_id: int,
    k: int = Query(
        default=settings.default_k,
        ge=1,
        le=100,
        description="Number of recommendations to return",
    ),
    horizon_days: int = Query(
        default=settings.default_horizon_days,
        ge=1,
        le=365,
        description="Only include events starting within this many days from now",
    ),
):
    """
    Returns the top-K upcoming events most likely to engage **user_id**,
    ranked by the model's predicted engagement probability.

    Each result includes the event metadata plus a full feature breakdown
    so you can understand *why* each event was recommended.
    """
    return get_recommendations(
        user_id=user_id,
        k=k,
        horizon_days=horizon_days,
    )
