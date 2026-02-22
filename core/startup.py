import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI

from core.config import settings
from ml.artifacts import load_artifacts
from ml.recommender import (
    transform_users,
    transform_events,
    transform_interactions,
)

log = logging.getLogger(__name__)


class AppState:
    """Holds all in-memory objects shared across requests."""
    fb           = None
    model        = None
    feats        = None
    users:        pd.DataFrame = None
    events:       pd.DataFrame = None
    interactions: pd.DataFrame = None


# Module-level singleton — imported by services
state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan handler: startup logic runs before yield, shutdown after."""

    # ── Startup
    log.info("Loading model artifacts from '%s'", settings.artifacts_dir)
    state.fb, state.model, state.feats = load_artifacts(settings.artifacts_dir)

    log.info("Loading data: users=%s  events=%s  interactions=%s",
             settings.users_csv, settings.events_csv, settings.interactions_csv)

    state.users = transform_users(pd.read_csv(settings.users_csv))
    state.events = transform_events(pd.read_csv(settings.events_csv))
    state.interactions = transform_interactions(pd.read_csv(settings.interactions_csv))

    log.info(
        "Startup complete — %d users · %d events · %d interactions",
        len(state.users), len(state.events), len(state.interactions),
    )

    yield  # ── Application runs

    # ── Shutdown
    log.info("Shutting down — releasing resources")
    state.fb = state.model = state.feats = None
    state.users = state.events = state.interactions = None
