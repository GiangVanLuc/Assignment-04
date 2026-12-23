"""Run conventional baselines on the same fixed Assignment 04 splits.

The validation set is used to select regularization/threshold/tree size. The
test set is used once for final reporting. House target trimming and transforms
are inherited from prep_house(), which fits its trimming limits on training
targets only and retains all validation/test records.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import run_experiments as exp

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA = os.path.join(ROOT, "data")
MET = os.path.join(ROOT, "results", "metrics")
os.makedirs(MET, exist_ok=True)
SEED = exp.SEED


def classification_report(y, p, threshold):
    return exp.bin_metrics(y, p, threshold)


def run_comments():
    df = pd.read_csv(os.path.join(DATA, "comments.csv"))
    df["Title"] = df["Title"].fillna("")
    df["Review Text"] = df["Review Text"].fillna("")
    df["text"] = (df["Title"].str.strip() + " " + df["Review Text"].str.strip()).str.strip()
    df = df[df["text"].str.len() > 0].drop_duplicates("text").copy()
    y = df["Recommended IND"].astype(int).to_numpy()
    texts = df["text"].to_numpy()
    idx, _ = train_test_split(np.arange(len(y)), train_size=16000, stratify=y, random_state=SEED)
    texts, y = texts[idx], y[idx]
    tri, tei = train_test_split(np.arange(len(y)), test_size=2000, stratify=y, random_state=SEED)
    tri, vai = train_test_split(tri, test_size=2000, stratify=y[tri], random_state=SEED)

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    xtr = vectorizer.fit_transform(texts[tri])
    xv = vectorizer.transform(texts[vai])
    xt = vectorizer.transform(texts[tei])
    best = None
    for c in (0.25, 1.0, 4.0):
        model = LogisticRegression(C=c, max_iter=1000, solver="liblinear", random_state=SEED)
        model.fit(xtr, y[tri])
        pv = model.predict_proba(xv)[:, 1]
        threshold = exp.best_f1_threshold(y[vai], pv)
        val = exp.bin_metrics(y[vai], pv, threshold)
        candidate = (val["f1"], c, threshold)
        if best is None or candidate[0] > best[0]:
            best = candidate
    _, c, threshold = best
    model = LogisticRegression(C=c, max_iter=1000, solver="liblinear", random_state=SEED)
    model.fit(xtr, y[tri])
    pt = model.predict_proba(xt)[:, 1]
    return {
        "protocol": {"subset": 16000, "train": len(tri), "validation": len(vai), "test": len(tei),
                     "features_fit_on_train_only": True, "threshold_selected_on_validation": True},
        "model": "TF-IDF word uni/bi-grams + LogisticRegression",
        "selected_C": c,
        "threshold": threshold,
        "test": classification_report(y[tei], pt, threshold),
    }


def run_diabetes():
    xtr, ytr, xv, yv, xt, yt, _, _ = exp.prep_diabetes()
    best = None
    for c in (0.1, 1.0, 10.0):
        model = LogisticRegression(C=c, max_iter=1000, solver="liblinear", random_state=SEED)
        model.fit(xtr, ytr)
        pv = model.predict_proba(xv)[:, 1]
        threshold = exp.best_f1_threshold(yv, pv)
        val = exp.bin_metrics(yv, pv, threshold)
        candidate = (val["f1"], c, threshold)
        if best is None or candidate[0] > best[0]:
            best = candidate
    _, c, threshold = best
    model = LogisticRegression(C=c, max_iter=1000, solver="liblinear", random_state=SEED)
    model.fit(xtr, ytr)
    pt = model.predict_proba(xt)[:, 1]
    return {
        "protocol": {"subset": 50000, "train": len(ytr), "validation": len(yv), "test": len(yt),
                     "scaler_fit_on_train_only": True, "threshold_selected_on_validation": True},
        "model": "LogisticRegression on same encoded/scaled features",
        "selected_C": c,
        "threshold": threshold,
        "test": classification_report(yt, pt, threshold),
    }


def regression_report(y, pred):
    return {"mae_million_vnd": float(mean_absolute_error(y, pred)),
            "rmse_million_vnd": float(mean_squared_error(y, pred) ** 0.5),
            "r2": float(r2_score(y, pred))}


def run_house():
    xtr, ytr, xv, yv, xt, yt, ytest, feat, mu, sd, total, lo, hi, train_before, train_after = exp.prep_house()
    yv_raw = np.expm1(yv * sd + mu)
    best = None
    for leaves in (7, 15, 31):
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08,
                                               max_leaf_nodes=leaves, l2_regularization=1.0,
                                               random_state=SEED)
        model.fit(xtr, ytr)
        pred_val = np.expm1(model.predict(xv) * sd + mu)
        val_mae = mean_absolute_error(yv_raw, pred_val)
        if best is None or val_mae < best[0]:
            best = (val_mae, leaves)
    _, leaves = best
    model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08,
                                           max_leaf_nodes=leaves, l2_regularization=1.0,
                                           random_state=SEED)
    model.fit(xtr, ytr)
    pred_test = np.expm1(model.predict(xt) * sd + mu)
    return {
        "protocol": {"subset": 30000, "train_before_trim": train_before, "train_after_trim": train_after,
                     "validation": len(yv), "test_all_sampled_rows": len(ytest),
                     "target_trim_quantiles_fit_on_train_only": [lo, hi],
                     "feature_scaler_fit_on_train_only": True,
                     "tree_size_selected_on_validation": True},
        "model": "HistGradientBoostingRegressor on same features and target transform",
        "selected_max_leaf_nodes": leaves,
        "validation_mae_million_vnd": float(best[0]),
        "test": regression_report(ytest, pred_test),
        "train_mean_baseline_test": regression_report(ytest, np.full_like(ytest, float(np.mean(np.expm1(ytr * sd + mu))))),
    }


def main():
    result = {"comments_tfidf_logistic": run_comments(),
              "diabetes_logistic": run_diabetes(),
              "house_hist_gradient_boosting": run_house()}
    with open(os.path.join(MET, "baseline_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
