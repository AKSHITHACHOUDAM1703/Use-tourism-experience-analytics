"""Attraction recommender: item-based collaborative filtering + content-based + popularity (Bayesian average)."""
import numpy as np, pandas as pd

ATTR_COLS = ["AttractionId", "Attraction", "AttractionType", "AttractionCity", "AttractionCountry"]


def build(df):
    ui = df.pivot_table(index="UserId", columns="AttractionId", values="Rating", aggfunc="mean")
    stats = df.groupby("AttractionId").agg(visits=("Rating", "size"), avg_rating=("Rating", "mean")).reset_index()
    attrs = df[ATTR_COLS].drop_duplicates("AttractionId").merge(stats, on="AttractionId")
    m, C = df["Rating"].mean(), 20
    attrs["score_pop"] = (C * m + attrs["avg_rating"] * attrs["visits"]) / (C + attrs["visits"])  # Bayesian average
    attrs = attrs.set_index("AttractionId").loc[ui.columns]
    R = ui.fillna(0).values
    norm = np.linalg.norm(R, axis=0)
    sim_cf = (R.T @ R) / (np.outer(norm, norm) + 1e-9)
    onehot = pd.get_dummies(attrs[["AttractionType", "AttractionCity"]]).values.astype(float)
    on = np.linalg.norm(onehot, axis=1)
    sim_ct = (onehot @ onehot.T) / (np.outer(on, on) + 1e-9)
    ids = list(ui.columns)
    return dict(ui=ui, attrs=attrs, ids=ids, sim_cf=pd.DataFrame(sim_cf, ids, ids), sim_ct=pd.DataFrame(sim_ct, ids, ids))


def _z(s):
    return (s - s.mean()) / (s.std() + 1e-9)


def score_user(art, rated, method="hybrid"):
    """rated: dict {AttractionId: rating}. Returns a score per attraction (higher = better)."""
    ids, attrs = art["ids"], art["attrs"]
    pop = attrs["score_pop"]
    if not rated:
        return pop
    r = pd.Series(rated).reindex(ids).fillna(0)
    w = (r - 2.5).where(r > 0, 0.0)               # centre rated items; unrated items contribute 0
    cf = art["sim_cf"].values @ w.values
    ct = art["sim_ct"].values @ w.values
    cf, ct = pd.Series(cf, ids), pd.Series(ct, ids)
    if method == "popularity": return pop
    if method == "cf": return cf
    if method == "content": return ct
    return _z(cf) + 0.5 * _z(ct) + 0.5 * _z(pop)


def recommend_for_user(art, user_id, n=5, method="cf"):
    rated = art["ui"].loc[user_id].dropna().to_dict() if user_id in art["ui"].index else {}
    s = score_user(art, rated, method).drop(labels=list(rated), errors="ignore").sort_values(ascending=False)
    out = art["attrs"].loc[s.index[:n], ["Attraction", "AttractionType", "AttractionCity", "AttractionCountry", "avg_rating", "visits"]]
    return out.reset_index(drop=True)


def recommend_by_preference(art, attraction_type=None, country=None, n=5):
    a = art["attrs"]
    if attraction_type: a = a[a["AttractionType"] == attraction_type]
    if country: a = a[a["AttractionCountry"] == country]
    return a.sort_values("score_pop", ascending=False).head(n)[
        ["Attraction", "AttractionType", "AttractionCity", "AttractionCountry", "avg_rating", "visits"]].reset_index(drop=True)


def evaluate(art, df, ks=(3, 5), seed=42):
    """Leave-one-out: hide one liked (>=4) attraction per user with >=2 attractions, rank the unseen ones."""
    rng = np.random.default_rng(seed)
    ui, ids = art["ui"], art["ids"]
    methods = ["popularity", "content", "cf", "hybrid"]
    hits = {m: {k: 0 for k in ks} for m in methods}
    rr = {m: 0.0 for m in methods}
    n_users, se_cf, se_base = 0, [], []
    gm = df["Rating"].mean()
    item_mean = art["attrs"]["avg_rating"]
    for uid, row in ui.iterrows():
        rated = row.dropna()
        if len(rated) < 2: continue
        liked = rated[rated >= 4]
        if liked.empty: continue
        held = rng.choice(liked.index)
        train = rated.drop(held).to_dict()
        n_users += 1
        for m in methods:
            s = score_user(art, train, m).drop(labels=list(train)).sort_values(ascending=False)
            rank = list(s.index).index(held) + 1
            rr[m] += 1 / rank
            for k in ks: hits[m][k] += rank <= k
        # rating prediction: hide a random rated item, predict it from the user's other ratings (similarity-weighted mean)
        h2 = rng.choice(rated.index)
        tr2 = rated.drop(h2)
        sims = art["sim_cf"].loc[h2, tr2.index]
        pred = (sims * tr2).sum() / sims.sum() if sims.sum() > 0 else item_mean[h2]
        se_cf.append((np.clip(pred, 1, 5) - rated[h2]) ** 2)
        se_base.append((item_mean[h2] - rated[h2]) ** 2)
    res = pd.DataFrame({m: {**{f"HitRate@{k}": hits[m][k] / n_users for k in ks}, "MRR": rr[m] / n_users} for m in methods}).T
    return res, dict(users=n_users, rmse_cf=float(np.sqrt(np.mean(se_cf))), rmse_item_mean=float(np.sqrt(np.mean(se_base))))
