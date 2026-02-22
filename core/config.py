from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Paths
    artifacts_dir:    str = "artifacts"
    users_csv:        str = "data/users.csv"
    events_csv:       str = "data/events.csv"
    interactions_csv: str = "data/interactions.csv"

    # Recommendation defaults
    default_k:            int = 10
    default_horizon_days: int = 365

    class Config:
        env_file = ".env"          # optional — load a .env file in dev
        env_file_encoding = "utf-8"


# Single import-friendly instance
settings = Settings()