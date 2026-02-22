import logging

import pandas as pd
from fastapi import HTTPException

from core.startup import state
from ml.recommender import recommend_for_user
from models.schemas import RecommendedEvent, RecommendationResponse

log = logging.getLogger(__name__)


def get_recommendations(
    user_id:      int,
    k:            int,
    horizon_days: int,
) -> RecommendationResponse:
    """
    Fetch top-K event recommendations for a user.

    Raises
    ------
    HTTPException 404  — user not found in the loaded dataset
    HTTPException 500  — unexpected ML / data error
    """

    # ── 1. Validate user exists
    if user_id not in state.users["user_id"].values:
        raise HTTPException(
            status_code=404,
            detail=f"User {user_id} not found. "
                   f"Check the user_id or refresh the dataset.",
        )

    # ── 2. Run the model
    try:
        recs: pd.DataFrame = recommend_for_user(
            model = state.model,
            feats = state.feats,
            fb = state.fb,
            users = state.users,
            events = state.events,
            interactions = state.interactions,
            user_id = user_id,
            k = k,
            horizon_days = horizon_days,
        )
    except Exception as exc:
        log.exception("Model error for user_id=%d", user_id)
        raise HTTPException(
            status_code=500,
            detail=f"Recommendation model failed: {exc}",
        )

    # ── 3. Handle empty results
    if recs.empty:
        log.info("No candidates found for user_id=%d (horizon_days=%d)", user_id, horizon_days)
        return RecommendationResponse(user_id=user_id, k=k, results=[])

    # ── 4. Serialise — replace NaN with None so JSON stays valid
    recs = recs.where(pd.notnull(recs), other=None)
    results = [RecommendedEvent(**row) for row in recs.to_dict(orient="records")]

    log.info("Returning %d recommendations for user_id=%d", len(results), user_id)
    return RecommendationResponse(user_id=user_id, k=k, results=results)
