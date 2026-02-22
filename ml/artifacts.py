import joblib, json, os

def save_artifacts(fb, model, feats, out_dir="artifacts"):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(fb,    f"{out_dir}/feature_builder.joblib", compress=3)
    joblib.dump(model, f"{out_dir}/model.joblib", compress=3)
    with open(f"{out_dir}/feats.json","w") as f:
        json.dump(feats, f)

def load_artifacts(in_dir="artifacts"):
    fb    = joblib.load(f"{in_dir}/feature_builder.joblib")
    model = joblib.load(f"{in_dir}/model.joblib")
    with open(f"{in_dir}/feats.json") as f:
        feats = json.load(f)
    return fb, model, feats
