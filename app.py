"""Tourism Experience Analytics - Streamlit app.  Run:  streamlit run app.py"""
import warnings; warnings.filterwarnings("ignore")
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from src import recommender as rec
from src.pipeline import load_master

ROOT = Path(__file__).parent
st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🧭", layout="wide")


@st.cache_data
def get_data():
    return load_master()


@st.cache_resource
def get_models():
    return (joblib.load(ROOT / "models/rating_model.joblib"), joblib.load(ROOT / "models/visitmode_model.joblib"),
            joblib.load(ROOT / "models/recommender.joblib"))


df = get_data()
reg, clf, art = get_models()
metrics = json.loads((ROOT / "reports/metrics.json").read_text())
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

st.title("🧭 Tourism Experience Analytics")
st.caption("Predict ratings and visit modes, and get personalised attraction recommendations "
           f"({len(df):,} visits, {df.UserId.nunique():,} users, {df.AttractionId.nunique()} attractions, {df.VisitYear.min()}-{df.VisitYear.max()}).")
tab_pred, tab_rec, tab_charts, tab_perf = st.tabs(["🎯 Predictions", "⭐ Recommendations", "📊 Explore the data", "🧪 Model performance"])

# ---------------------------------------------------------------- predictions
with tab_pred:
    st.subheader("Describe a visit")
    c1, c2, c3 = st.columns(3)
    attr_df = df.drop_duplicates("AttractionId").set_index("Attraction")
    attraction = c1.selectbox("Attraction", sorted(attr_df.index))
    month = c2.selectbox("Visit month", range(1, 13), index=7, format_func=lambda m: MONTHS[m - 1])
    year = c3.slider("Visit year", int(df.VisitYear.min()), int(df.VisitYear.max()) + 3, 2019)
    g1, g2, g3 = st.columns(3)
    continent = g1.selectbox("Visitor continent", sorted(df.UserContinent.dropna().unique()), index=1)
    regs = sorted(df[df.UserContinent == continent].UserRegion.dropna().unique())
    region = g2.selectbox("Visitor region", regs)
    ctrs = sorted(df[(df.UserContinent == continent) & (df.UserRegion == region)].UserCountry.dropna().unique())
    country = g3.selectbox("Visitor country", ctrs)
    geo = df[(df.UserCountry == country)].iloc[0]
    a = attr_df.loc[attraction]
    base = dict(AttractionId=a.AttractionId, AttractionTypeId=a.AttractionTypeId, AttractionCityId=a.AttractionCityId,
                ContinentId=geo.ContinentId, RegionId=geo.RegionId, CountryId=geo.CountryId, VisitYear=year, VisitMonth=month)
    modes = df.drop_duplicates("VisitModeId").set_index("VisitMode").VisitModeId.sort_values()
    left, right = st.columns(2)
    with left:
        st.markdown("#### Predicted rating")
        mode = st.selectbox("Visit mode", list(modes.index), index=1)
        x = pd.DataFrame([{**base, "VisitModeId": modes[mode]}])[reg["features"]]
        pred = float(min(5, max(1, reg["model"].predict(x)[0])))
        st.metric("Expected rating (1-5)", f"{pred:.2f}", help="Average rating of this attraction: "
                  f"{df[df.AttractionId == a.AttractionId].Rating.mean():.2f}")
        st.caption(f"Model: {reg['name']}. Ratings are mostly 4-5, so differences are small; use it to compare attractions.")
    with right:
        st.markdown("#### Predicted visit mode")
        rating = st.slider("Rating given by the visitor", 1, 5, 4)
        x = pd.DataFrame([{**base, "Rating": rating}])[clf["features"]]
        proba = pd.Series(clf["model"].predict_proba(x)[0], index=clf["labels"])
        st.metric("Most likely visit mode", proba.idxmax(), f"{proba.max():.0%} probability", delta_color="off")
        st.bar_chart(proba.rename("probability"))
        st.caption(f"Model: {clf['name']} (class-weighted).")

# ------------------------------------------------------------ recommendations
with tab_rec:
    st.subheader("Attraction recommendations")
    how = st.radio("Recommend for", ["An existing user", "A new visitor (preferences)"], horizontal=True)
    n = st.slider("Number of recommendations", 1, 10, 5)
    if how == "An existing user":
        uid = st.number_input("User ID", min_value=0, value=int(art["ui"].index[art["ui"].notna().sum(axis=1) >= 3][0]), step=1)
        hist = df[df.UserId == uid][["Attraction", "AttractionType", "Rating", "VisitMode", "VisitYear"]]
        if hist.empty:
            st.warning("No history for this user, showing the most popular attractions instead.")
        else:
            st.markdown("**Visit history**"); st.dataframe(hist, hide_index=True)
        method = st.selectbox("Method", ["cf", "hybrid", "content", "popularity"],
                              format_func={"cf": "Collaborative filtering (best in evaluation)", "hybrid": "Hybrid",
                                           "content": "Content-based", "popularity": "Popularity"}.get)
        out = rec.recommend_for_user(art, uid, n, method)
    else:
        types = ["Any"] + sorted(df.AttractionType.dropna().unique())
        cities = ["Any"] + sorted(df.AttractionCity.dropna().unique())
        c1, c2 = st.columns(2)
        t = c1.selectbox("Preferred attraction type", types)
        c = c2.selectbox("Attraction area", cities)
        a_ = art["attrs"]
        if t != "Any": a_ = a_[a_.AttractionType == t]
        if c != "Any": a_ = a_[a_.AttractionCity == c]
        out = a_.sort_values("score_pop", ascending=False).head(n)[
            ["Attraction", "AttractionType", "AttractionCity", "AttractionCountry", "avg_rating", "visits"]].reset_index(drop=True)
        if out.empty: st.info("No attractions match these preferences.")
    if not out.empty:
        out = out.rename(columns={"avg_rating": "Avg rating", "visits": "Visits", "AttractionCity": "Area", "AttractionCountry": "Country", "AttractionType": "Type"})
        out.index = out.index + 1
        st.dataframe(out.style.format({"Avg rating": "{:.2f}", "Visits": "{:,}"}))

# --------------------------------------------------------------------- charts
with tab_charts:
    st.subheader("Explore the data")
    choice = st.selectbox("Chart", ["Most visited attractions", "Average rating by attraction type", "Visits per month",
                                    "Visits per year", "Visit mode by visitor continent", "Rating distribution"])
    if choice == "Most visited attractions":
        st.bar_chart(df.Attraction.value_counts().head(10).rename("visits"), horizontal=True)
    elif choice == "Average rating by attraction type":
        st.bar_chart(df.groupby("AttractionType").Rating.mean().sort_values().rename("avg rating"), horizontal=True)
    elif choice == "Visits per month":
        s = df.groupby("VisitMonth").size(); s.index = [MONTHS[i - 1] for i in s.index]; st.bar_chart(s.rename("visits"))
    elif choice == "Visits per year":
        st.line_chart(df.groupby("VisitYear").size().rename("visits"))
    elif choice == "Visit mode by visitor continent":
        st.bar_chart(pd.crosstab(df.UserContinent, df.VisitMode, normalize="index"))
    else:
        st.bar_chart(df.Rating.value_counts().sort_index().rename("visits"))
    with st.expander("Charts from the analysis notebooks"):
        for f in sorted((ROOT / "reports/figures").glob("0[1-6]_*.png")): st.image(str(f))

# ------------------------------------------------------------------ performance
with tab_perf:
    st.subheader("Model comparison (held-out test data)")
    st.markdown("**Regression - predicting rating**")
    st.dataframe(pd.DataFrame(metrics["regression"]["table"]).set_index("Model").style.format("{:.4f}"))
    st.markdown("**Classification - predicting visit mode**")
    st.dataframe(pd.DataFrame(metrics["classification"]["table"]).set_index("Model").style.format("{:.4f}"))
    st.markdown("**Recommendation - leave-one-out hit rate**")
    st.dataframe(pd.DataFrame(metrics["recommendation"]["table"]).set_index("Method").style.format("{:.4f}"))
