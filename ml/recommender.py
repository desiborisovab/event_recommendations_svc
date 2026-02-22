import math
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, Tuple, List
import argparse

from dateutil import parser as dt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack, csr_matrix
# from lightgbm import LGBMClassifier

# Utility Functions

def to_iso(ts: str) -> str:
    try:
        return dt.parse(str(ts)).strftime('%Y-%m-%dT%H:%M:%S')
    except Exception:
        return ""


def  parse_time(ts: str) -> datetime:
    try:
        return datetime.fromisoformat(ts.replace('Z', "")).replace(tzinfo=timezone.utc)
    except Exception:
        try:
            return datetime.strptime(ts, '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc)
        except Exception:
            return dt.parse(str(ts)).replace(tzinfo=timezone.utc)


def age_from_dob(dob) -> float:
    try:
        d = dt.parse(str(dob)).date()
        today = pd.Timestamp.utcnow().date()
        return float(today.year - d.year - ((today.month, today.day) < (d.month, d.day)))
    except Exception:
        return np.nan


def ndcg_at_k(y_true_sorted_by_pred: List[int], k: int = 10) -> float:
    gains = [(2**rel - 1) / math.log2(i+2) for i, rel in enumerate(y_true_sorted_by_pred[:k])]
    dcg = sum(gains)
    ideal = sorted(y_true_sorted_by_pred, reverse=True)
    ideal_gains = [(2**rel - 1) / math.log2(i+2) for i, rel in enumerate(ideal[:k])]
    idcg = sum(ideal_gains)
    return dcg / idcg if idcg > 0 else 0.0

def recall_at_k(y_true_sorted_by_pred: List[int], k: int = 10) -> float:
    hits = sum(y_true_sorted_by_pred[:k])
    total_pos = sum(y_true_sorted_by_pred)
    return hits / total_pos if total_pos > 0 else 0.0

def jaccard_overlap(a: str, b: str) -> float:
    A = {t.strip().lower() for t in str(a).replace(";",",").split(",") if t.strip()}
    B = {t.strip().lower() for t in str(b).replace(";",",").split(",") if t.strip()}
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


# Transform Data
def transform_users(users_raw: pd.DataFrame) -> pd.DataFrame:
    need = {"ID","Name","DOB","Gender","City","Country","Interest"}
    miss = need - set(users_raw.columns)
    if miss:
        raise ValueError(f"users_raw missing: {miss}")
    out = pd.DataFrame()
    out["user_id"] = users_raw["ID"]
    out["name"] = users_raw["Name"]
    out["age"] = users_raw["DOB"].apply(age_from_dob)
    out["gender"] = users_raw["Gender"].astype(str).str.strip().str.lower().map({
        "m":"male","male":"male","f":"female","female":"female"
    }).fillna("unknown")
    out["city"] = users_raw["City"].fillna("")
    out["country"] = users_raw["Country"].fillna("")
    out["interests"] = users_raw["Interest"].fillna("")
    return out

def split_cat_sub(s: str) -> Tuple[str,str]:
    s = str(s) if pd.notnull(s) else ""
    parts = [p.strip() for p in s.replace("|","/").split("/") if p.strip()]
    if not parts: return "",""
    if len(parts) == 1: return parts[0], ""
    return parts[0], "/".join(parts[1:])

def split_location(loc: str) -> Tuple[str,str]:
    txt = str(loc) if pd.notnull(loc) else ""
    if not txt: return "",""
    parts = [p.strip() for p in txt.split(",") if p.strip()]
    if len(parts) == 1: return parts[0], ""
    city = parts[0]; country = parts[-1]
    return city, country

def tags_from_fields(cat: str, sub: str, desc: str) -> str:
    toks = set()
    for chunk in [cat, sub]:
        for t in str(chunk).replace("/", " ").replace("|"," ").split():
            if t:
                toks.add(t.strip().lower())
    for t in str(desc).split():
        t = t.strip().lower()
        if len(t) >= 4 and t.isalpha():
            toks.add(t)
            if len(toks) >= 25:
                break
    return ",".join(sorted(toks))

def transform_events(events_raw: pd.DataFrame) -> pd.DataFrame:
    need = {"ID","Host User ID","Category/Subcategory","Description","Price","Location","Date/Time"}
    miss = need - set(events_raw.columns)
    if miss:
        raise ValueError(f"events_raw missing: {miss}")
    out = pd.DataFrame()
    out["event_id"] = events_raw["ID"]
    out["host_user_id"] = events_raw["Host User ID"]
    cats = events_raw["Category/Subcategory"].fillna("")
    cs = cats.apply(split_cat_sub)
    out["category"] = [a for a,b in cs]
    out["subcategory"] = [b for a,b in cs]
    out["description"] = events_raw["Description"].fillna("")
    out["price"] = pd.to_numeric(events_raw["Price"], errors="coerce")
    loc = events_raw["Location"].fillna("")
    loc_split = loc.apply(split_location)
    out["city"] = [a for a,b in loc_split]
    out["country"] = [b for a,b in loc_split]
    out["lat"] = np.nan
    out["lon"] = np.nan
    out["start_time"] = events_raw["Date/Time"].apply(to_iso)
    out["tags"] = [tags_from_fields(c,s,d) for c,s,d in zip(out["category"], out["subcategory"], out["description"])]
    return out

def transform_interactions(inter_raw: pd.DataFrame) -> pd.DataFrame:
    need = {"UserID","Event ID","Interaction Type","Location","Timestamp"}
    miss = need - set(inter_raw.columns)
    if miss:
        raise ValueError(f"interactions_raw missing: {miss}")
    out = pd.DataFrame()
    out["user_id"] = inter_raw["UserID"]
    out["event_id"] = inter_raw["Event ID"]
    out["type"] = inter_raw["Interaction Type"].astype(str).str.strip().str.lower()
    out["timestamp"] = inter_raw["Timestamp"].apply(to_iso)
    return out

# Feature builder for pointwise LTR

class FeatureBuilder:
    def __init__(self, tau_event_days: float = 21.0):
        self.tau_event_days = tau_event_days
        self.tfidf = None
        self.ohe = None
        self.event_text_matrix = None
        self.events = None
        self.event_index: Dict[int,int] = {}
        self.alpha = {"view":0.2, "bookmark":0.6, "register":1.0}

    def fit_events(self, events: pd.DataFrame):
        ev = events.copy()
        # Build text using description + category + subcategory + tags
        ev["text"] = (
            ev["description"].fillna("").astype(str) + " " +
            ev["category"].fillna("").astype(str) + " " +
            ev["subcategory"].fillna("").astype(str) + " " +
            ev["tags"].fillna("").astype(str)
        ).str.lower()

        self.tfidf = TfidfVectorizer(min_df=1, stop_words="english", ngram_range=(1,2))
        X_text = self.tfidf.fit_transform(ev["text"])

        # Category one-hot
        self.ohe = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
        X_cat = self.ohe.fit_transform(ev[["category"]].fillna("Unknown"))

        self.event_text_matrix = hstack([X_text, X_cat], format="csr")
        self.events = ev.reset_index(drop=True)
        self.event_index = {eid: i for i, eid in enumerate(self.events["event_id"].tolist())}

    def user_profile(self, interactions: pd.DataFrame, user_id: int) -> csr_matrix:
        rows = interactions[interactions["user_id"] == user_id]
        if rows.empty:
            avg = self.event_text_matrix.mean(axis=0)
            return csr_matrix(avg)

        now = datetime.now(timezone.utc)
        rows = rows.copy()
        rows["w_type"] = rows["type"].map(self.alpha).fillna(0.1)
        rows["timestamp"] = rows["timestamp"].apply(parse_time)
        rows["age_days"] = (now - rows["timestamp"]).dt.total_seconds() / (3600 * 24)
        rows["w"] = rows["w_type"] * np.exp(-rows["age_days"] / 60.0)

        # keep only events we indexed
        rows = rows[rows["event_id"].isin(self.event_index)]
        if rows.empty:
            avg = self.event_text_matrix.mean(axis=0)
            return csr_matrix(avg)

        idx = [self.event_index[eid] for eid in rows["event_id"]]
        M = self.event_text_matrix[idx]  # (n, D) CSR
        W = rows["w"].values.astype(float).reshape(1, -1)  # (1, n)
        vec = csr_matrix(W).dot(M)  # (1, D) CSR
        denom = W.sum() if W.sum() != 0 else 1.0
        return vec / denom


    def popularity_scores(self, interactions: pd.DataFrame) -> Dict[int,float]:
        if interactions.empty:
            return {eid:0.0 for eid in self.events["event_id"]}
        now = datetime.now(timezone.utc)
        df = interactions.copy()
        df["w_type"] = df["type"].map(self.alpha).fillna(0.1)
        df["timestamp"] = df["timestamp"].apply(parse_time)
        df["age_days"] = (now - df["timestamp"]).dt.total_seconds()/(3600*24)
        df["w"] = df["w_type"] * np.exp(-df["age_days"]/30.0)
        pop = df.groupby("event_id")["w"].sum().to_dict()
        for eid in self.events["event_id"]:
            pop.setdefault(eid, 0.0)
        return pop

    def user_category_affinity(self, interactions: pd.DataFrame, m: float = 5.0) -> Dict[Tuple[int,str], float]:
        if interactions.empty:
            return {}
        ev_cat = self.events.set_index("event_id")["category"].to_dict()
        df = interactions.copy()
        df["label"] = 1
        df["category"] = df["event_id"].map(ev_cat).fillna("Unknown")
        pc = df.groupby("category")["label"].mean().to_dict()
        out = {}
        for (u,c), grp in df.groupby(["user_id","category"]):
            clicks_uc = grp["label"].sum()
            total_u = df[df["user_id"]==u]["label"].sum()
            prior = pc.get(c, 0.0)
            out[(u,c)] = float((clicks_uc + m*prior) / (total_u + m))
        return out

    def build_row(self, users_df: pd.DataFrame, interactions: pd.DataFrame, user_id: int, event_id: int, label: int) -> Dict:
        eidx = self.event_index.get(event_id, None)
        if eidx is None:
            return None
        # content similarity
        uvec = self.user_profile(interactions, user_id)
        sim = cosine_similarity(uvec, self.event_text_matrix[eidx]).ravel()[0]

        # geography fallback: same_city/same_country flags
        urow = users_df[users_df["user_id"]==user_id]
        erow = self.events.iloc[eidx]
        if urow.empty:
            same_city = 0.0; same_country = 0.0
        else:
            same_city = 1.0 if str(urow.iloc[0]["city"]).strip().lower() == str(erow["city"]).strip().lower() else 0.0
            same_country = 1.0 if str(urow.iloc[0]["country"]).strip().lower() == str(erow["country"]).strip().lower() else 0.0

        # imminence
        now = datetime.now(timezone.utc)
        start_ts = parse_time(str(erow["start_time"])) if pd.notnull(erow["start_time"]) and str(erow["start_time"]).strip() else now
        days_to_start = max(((start_ts - now).total_seconds()/(3600*24)), 0.0)
        imminence = math.exp(-days_to_start/21.0)

        # interest overlap
        user_interests = "" if urow.empty else str(urow.iloc[0].get("interests",""))
        overlap = jaccard_overlap(user_interests, erow.get("tags",""))

        return {
            "user_id": user_id,
            "event_id": event_id,
            "label": int(label),
            "content_sim": float(sim),
            "same_city": float(same_city),
            "same_country": float(same_country),
            "imminence": float(imminence),
            "interest_overlap": float(overlap),
        }


# Data assembly and model training

def build_datasets(users: pd.DataFrame, events: pd.DataFrame, interactions: pd.DataFrame, cutoff_days_ago: int = 7):
    fb = FeatureBuilder()
    fb.fit_events(events)

    # Precompute auxiliary stats
    pop = fb.popularity_scores(interactions)
    uca = fb.user_category_affinity(interactions)

    interactions = interactions.copy()
    interactions["timestamp"] = interactions["timestamp"].apply(parse_time)
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=cutoff_days_ago)

    train_pos = interactions[interactions["timestamp"] < cutoff]
    test_pos  = interactions[interactions["timestamp"] >= cutoff]

    def build_split(pos_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        all_eids = set(events["event_id"])
        for uid, grp in pos_df.groupby("user_id"):
            pos_eids = set(grp["event_id"])
            # negatives: sample 3x per positive
            negatives = list(all_eids - pos_eids)
            np.random.shuffle(negatives)
            neg_sample = negatives[:3*len(pos_eids)] if len(negatives) >= 3*len(pos_eids) else negatives

            # positives
            for eid in pos_eids:
                r = fb.build_row(users, interactions, uid, eid, 1)
                if r is None: continue
                # attach popularity and user-category affinity
                r["popularity"] = float(pop.get(eid, 0.0))
                cat = events.loc[events["event_id"]==eid, "category"].values[0]
                r["user_cat_aff"] = float(uca.get((uid, cat), 0.0))
                rows.append(r)

            # negatives
            for eid in neg_sample:
                r = fb.build_row(users, interactions, uid, eid, 0)
                if r is None: continue
                r["popularity"] = float(pop.get(eid, 0.0))
                cat = events.loc[events["event_id"]==eid, "category"].values[0]
                r["user_cat_aff"] = float(uca.get((uid, cat), 0.0))
                rows.append(r)
        return pd.DataFrame(rows)

    train_df = build_split(train_pos)
    test_df  = build_split(test_pos)
    return fb, train_df, test_df

def train_pointwise(train_df: pd.DataFrame):
    feats = ["content_sim","same_city","same_country","imminence","interest_overlap","popularity","user_cat_aff"]
    X = train_df[feats].values
    y = train_df["label"].values
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return model, feats

def evaluate_pointwise(model, feats, test_df: pd.DataFrame):
    if test_df.empty:
        return {"auc": None, "mean_recall@10": None, "mean_ndcg@10": None}
    X = test_df[feats].values
    y = test_df["label"].values
    try:
        auc = roc_auc_score(y, model.predict_proba(X)[:,1])
    except Exception:
        auc = None

    per_user = []
    for uid, grp in test_df.groupby("user_id"):
        g = grp.copy()
        g["pred"] = model.predict_proba(g[feats].values)[:,1]
        g = g.sort_values("pred", ascending=False)
        labels_sorted = g["label"].astype(int).tolist()
        per_user.append((recall_at_k(labels_sorted, 10), ndcg_at_k(labels_sorted, 10)))

    if per_user:
        mean_recall = float(np.mean([r for r,_ in per_user]))
        mean_ndcg = float(np.mean([n for _,n in per_user]))
    else:
        mean_recall, mean_ndcg = None, None

    return {"auc": auc, "mean_recall@10": mean_recall, "mean_ndcg@10": mean_ndcg}

def recommend_for_user(model, feats, fb: FeatureBuilder,
                       users: pd.DataFrame, events: pd.DataFrame,
                       interactions: pd.DataFrame, user_id: int,
                       k: int = 10, horizon_days: int = 90):

    now = datetime.now(timezone.utc)

    # --- precompute once ---
    seen = set(interactions.loc[interactions["user_id"] == user_id, "event_id"].tolist())

    # map start_time to real datetimes in a vectorized way
    ev = fb.events.copy()
    ev["_start_dt"] = pd.to_datetime(
        ev["start_time"].astype(str).str.replace("Z", "", regex=False),
        errors="coerce"
    ).dt.tz_localize("UTC")  # ← localize instead of utc=True

    days_until = (ev["_start_dt"] - now).dt.total_seconds() / 86400  # ← total_seconds

    mask_future = (
            ev["_start_dt"].notna() &
            (ev["_start_dt"] >= now) &
            (days_until <= horizon_days)
    )
    # unseen
    mask_unseen = ~ev["event_id"].isin(seen)
    cand = ev.loc[mask_future & mask_unseen].copy()
    if cand.empty:
        return pd.DataFrame(columns=["event_id","score"])

    # index positions for candidate events (to slice event_text_matrix)
    cand["eidx"] = cand["event_id"].map(fb.event_index)
    cand = cand.dropna(subset=["eidx"])
    cand["eidx"] = cand["eidx"].astype(int)
    if cand.empty:
        return pd.DataFrame(columns=["event_id","score"])

    # user context
    urow = users.loc[users["user_id"] == user_id]
    user_city = "" if urow.empty else str(urow.iloc[0]["city"]).strip().lower()
    user_country = "" if urow.empty else str(urow.iloc[0]["country"]).strip().lower()
    user_interests = "" if urow.empty else str(urow.iloc[0].get("interests",""))

    # priors computed once
    pop = fb.popularity_scores(interactions)
    uca = fb.user_category_affinity(interactions)

    # user profile once
    # (1, D) CSR
    uvec = fb.user_profile(interactions, user_id)

    # --- content similarity in batch ---
    # slice event matrix by indices and compute cosine in one shot
    E = fb.event_text_matrix[cand["eidx"].values]     # (C, D)
    cand["content_sim"] = cosine_similarity(uvec, E).ravel()

    # geo flags (vectorized)
    cand["same_city"] = (cand["city"].astype(str).str.strip().str.lower() == user_city).astype(float)
    cand["same_country"] = (cand["country"].astype(str).str.strip().str.lower() == user_country).astype(float)

    # imminence (vectorized)
    days_to_start = (cand["_start_dt"] - now).dt.total_seconds() / (3600*24)
    days_to_start = days_to_start.clip(lower=0.0)
    cand["imminence"] = np.exp(-days_to_start / 21.0)

    # interest overlap
    cand["interest_overlap"] = cand["tags"].apply(lambda t: jaccard_overlap(user_interests, t))

    # priors via map (vectorized where possible)
    cand["popularity"] = cand["event_id"].map(pop).fillna(0.0).astype(float)
    # need (user_id, category) tuple lookup
    cand["user_cat_aff"] = [float(uca.get((user_id, c), 0.0)) for c in cand["category"]]

    # score in one shot
    X = cand[feats].values
    cand["score"] = model.predict_proba(X)[:, 1]

    # select + join readable fields
    cols = ["event_id","score","content_sim","same_city","same_country",
            "imminence","interest_overlap","popularity","user_cat_aff"]
    out = cand.sort_values("score", ascending=False).head(k)
    out = out[cols].merge(
        events[["event_id","category","subcategory","description","city","country","price","start_time"]],
        on="event_id", how="left"
    )
    return out

# main()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users_raw", required=True)
    ap.add_argument("--events_raw", required=True)
    ap.add_argument("--interactions_raw", required=True)
    ap.add_argument("--user_id", type=int, required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--cutoff_days_ago", type=int, default=7)
    args = ap.parse_args()

    # Load raw data
    users_raw = pd.read_csv(args.users_raw)
    events_raw = pd.read_csv(args.events_raw)
    interactions_raw = pd.read_csv(args.interactions_raw)

    # Transform
    users = transform_users(users_raw)
    events = transform_events(events_raw)
    interactions = transform_interactions(interactions_raw)

    # Train
    fb, train_df, test_df = build_datasets(users, events, interactions, cutoff_days_ago=args.cutoff_days_ago)
    model, feats = train_pointwise(train_df)
    metrics = evaluate_pointwise(model, feats, test_df)

    print("Users transformed:", users.shape, "Events transformed:", events.shape, "Interactions transformed:", interactions.shape)
    print("Train rows:", len(train_df), "Test rows:", len(test_df))
    print("Offline metrics:", metrics)

    # Save artifacts for reuse
    from ml.artifacts import save_artifacts
    save_artifacts(fb, model, feats, out_dir="artifacts")

"""
    recs = recommend_for_user(model, feats, fb, users, events, interactions, user_id=args.user_id, k=args.k)
    if recs.empty:
        print("No recommendations (check event times or interactions).")
    else:
        print("\nTop-K recommendations:")
        print(recs.to_string(index=False))

if __name__ == "__main__":
    main()
"""
