"""Regression (rating) and classification (visit mode) training helpers."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier

CATS = ["AttractionId", "AttractionTypeId", "AttractionCityId", "ContinentId", "RegionId", "CountryId"]
NUMS = ["VisitYear", "VisitMonth"]
REG_FEATURES = ["VisitModeId"] + CATS + NUMS            # predict Rating
CLF_FEATURES = ["Rating"] + CATS + NUMS                 # predict VisitMode
SEED = 42


def split(df, features, target, stratify=False):
    X, y = df[features], df[target]
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y if stratify else None)


# ---------------- regression ----------------
def reg_models(features):
    cats = [c for c in features if c in CATS + ["VisitModeId"]]
    nums = [c for c in features if c in NUMS]
    ridge = Pipeline([("prep", ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), cats),
                                                  ("sc", StandardScaler(), nums)])),
                      ("m", Ridge(alpha=1.0))])
    return {
        "Linear (Ridge)": ridge,
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
                                colsample_bytree=0.8, random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=SEED, verbose=-1, importance_type="gain"),
    }


def eval_regression(df):
    Xtr, Xte, ytr, yte = split(df, REG_FEATURES, "Rating")
    rows, fitted = [], {}
    base = np.full(len(yte), ytr.mean())
    rows.append(dict(Model="Baseline (mean rating)", R2=r2_score(yte, base),
                     RMSE=mean_squared_error(yte, base) ** .5, MSE=mean_squared_error(yte, base),
                     MAE=mean_absolute_error(yte, base)))
    for name, m in reg_models(REG_FEATURES).items():
        m.fit(Xtr, ytr)
        p = np.clip(m.predict(Xte), 1, 5)
        mse = mean_squared_error(yte, p)
        rows.append(dict(Model=name, R2=r2_score(yte, p), RMSE=mse ** .5, MSE=mse, MAE=mean_absolute_error(yte, p)))
        fitted[name] = m
    res = pd.DataFrame(rows).set_index("Model")
    return res, fitted, (Xte, yte)


# ---------------- classification ----------------
def clf_models(n_classes):
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                 objective="multi:softprob", num_class=n_classes, random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight="balanced",
                                   random_state=SEED, verbose=-1, importance_type="gain"),
    }


def eval_classification(df):
    d = df.dropna(subset=["VisitMode"]).copy()
    classes = sorted(d["VisitModeId"].unique())
    d["y"] = d["VisitModeId"].map({c: i for i, c in enumerate(classes)})
    Xtr, Xte, ytr, yte = split(d, CLF_FEATURES, "y", stratify=True)
    rows, fitted = [], {}
    for name, m in clf_models(len(classes)).items():
        if name == "XGBoost":
            m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
        else:
            m.fit(Xtr, ytr)
        p = m.predict(Xte)
        pw = precision_recall_fscore_support(yte, p, average="weighted", zero_division=0)
        mf = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
        rows.append(dict(Model=name, Accuracy=accuracy_score(yte, p), Precision=pw[0], Recall=pw[1], F1=pw[2], Macro_F1=mf[2]))
        fitted[name] = (m, p)
    labels = d.drop_duplicates("VisitModeId").set_index("VisitModeId")["VisitMode"].reindex(classes).tolist()
    return pd.DataFrame(rows).set_index("Model"), fitted, (Xte, yte), classes, labels
