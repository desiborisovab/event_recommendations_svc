import pandas as pd

from ml.recommender import (
    transform_users,
    transform_events,
    transform_interactions,
    build_datasets,
    train_pointwise,
    evaluate_pointwise,
)
from ml.artifacts import save_artifacts


def main():
    print("Loading data...")
    users        = transform_users(pd.read_csv("data/users.csv"))
    events       = transform_events(pd.read_csv("data/events.csv"))
    interactions = transform_interactions(pd.read_csv("data/interactions.csv"))

    print("Building datasets and training...")
    fb, train_df, test_df = build_datasets(users, events, interactions)
    model, feats          = train_pointwise(train_df)

    metrics = evaluate_pointwise(model, feats, test_df)
    print("Offline metrics:", metrics)

    print("Saving artifacts...")
    save_artifacts(fb, model, feats, out_dir="artifacts")
    print("Done — artifacts saved to artifacts/")


if __name__ == "__main__":
    main()
