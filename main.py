import uvicorn
from fastapi import FastAPI

from core.startup import lifespan
from api.routes import recommendations

app = FastAPI(
    title="Event Recommendation API",
    description="Personalised event recommendations ranked by predicted engagement.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(recommendations.router)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)