
import sys
import urllib.request
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             classification_report, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://raw.githubusercontent.com/thepycoder/asteroid_example/main/data/nasa.csv"
SEED = 42

FEATURES = [
    # physical
    "Absolute Magnitude", "Est Diameter (km)",
    # close approach
    "Relative Velocity km per sec", "Miss Dist.(Astronomical)",
    # orbit
    "Minimum Orbit Intersection", "Orbit Uncertainity", "Jupiter Tisserand Invariant",
    "Eccentricity", "Semi Major Axis", "Inclination", "Asc Node Longitude",
    "Orbital Period", "Perihelion Distance", "Perihelion Arg", "Aphelion Dist",
    "Mean Anomaly", "Mean Motion",
]


def load(path):
    if not Path(path).exists():
        print("Downloading dataset...")
        urllib.request.urlretrieve(DATA_URL, path)
    df = pd.read_csv(path)
    df["Est Diameter (km)"] = df[["Est Dia in KM(min)", "Est Dia in KM(max)"]].mean(axis=1)
    y = df["Hazardous"].astype(int)
    groups = df["Neo Reference ID"]  # one asteroid can have several rows
    return df, y, groups


def models():
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, class_weight="balanced")),
        "Random forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, class_weight="balanced",
            early_stopping=False, random_state=SEED),
    }


def evaluate(X, y, groups, train, test, title):
    """Pick model and threshold by cross-validation on train; score test once."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"\n=== {title} ({X.shape[1]} features) ===")
    best = None
    for name, model in models().items():
        oof = cross_val_predict(model, X.iloc[train], y.iloc[train], cv=cv,
                                groups=groups.iloc[train], method="predict_proba")[:, 1]
        ap = average_precision_score(y.iloc[train], oof)
        print(f"  CV  {name:22s} PR-AUC={ap:.3f}  ROC-AUC={roc_auc_score(y.iloc[train], oof):.3f}")
        if best is None or ap > best[0]:
            best = (ap, name, model, oof)

    _, name, model, oof = best
    # Threshold that maximises F2 (a missed hazard costs more than a false alarm)
    p, r, t = precision_recall_curve(y.iloc[train], oof)
    f2 = 5 * p[:-1] * r[:-1] / (4 * p[:-1] + r[:-1] + 1e-12)
    threshold = float(t[np.argmax(f2)])

    model.fit(X.iloc[train], y.iloc[train])
    prob = model.predict_proba(X.iloc[test])[:, 1]
    pred = (prob >= threshold).astype(int)
    print(f"\n  Selected: {name}, threshold={threshold:.3f}")
    print(f"  TEST ROC-AUC={roc_auc_score(y.iloc[test], prob):.3f}  "
          f"PR-AUC={average_precision_score(y.iloc[test], prob):.3f}")
    print(classification_report(y.iloc[test], pred, digits=3,
                                target_names=["Non-hazardous", "Hazardous"]))
    print("  Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y.iloc[test], pred))
    return model, threshold, pred


def predict_neo(features: dict, bundle_path="neo_model.joblib"):
    """Classify one object given a dict with every name in FEATURES."""
    b = joblib.load(bundle_path)
    row = pd.DataFrame([features])[b["features"]]
    prob = b["model"].predict_proba(row)[0, 1]
    label = "HAZARDOUS" if prob >= b["threshold"] else "NON-HAZARDOUS"
    return label, float(prob)


def main():
    df, y, groups = load(sys.argv[1] if len(sys.argv) > 1 else "nasa.csv")
    print(f"{len(df)} rows, {groups.nunique()} asteroids, {y.mean():.1%} hazardous")

    # 80/20 split that keeps all rows of one asteroid on the same side
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(splitter.split(df, y, groups))
    assert not set(groups.iloc[train]) & set(groups.iloc[test])

    # Reference: NASA's definition written as a rule, no machine learning
    rule = ((df["Minimum Orbit Intersection"] <= 0.05) & (df["Absolute Magnitude"] <= 22)).astype(int)
    print("\n=== Baseline: rule MOID <= 0.05 au and H <= 22 (test set) ===")
    print(classification_report(y.iloc[test], rule.iloc[test], digits=3,
                                target_names=["Non-hazardous", "Hazardous"]))

    X = df[FEATURES]
    model, threshold, pred = evaluate(X, y, groups, train, test, "Main model")
    joblib.dump({"model": model, "threshold": threshold, "features": FEATURES},
                "neo_model.joblib")

    # Stress test: remove the columns that define the label
    hard = X.drop(columns=["Minimum Orbit Intersection", "Absolute Magnitude", "Est Diameter (km)"])
    evaluate(hard, y, groups, train, test, "Without MOID, magnitude and diameter")

    # Plots for the main model
    imp = permutation_importance(model, X.iloc[test], y.iloc[test], n_repeats=15,
                                 scoring="average_precision", random_state=SEED)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.3]})
    ConfusionMatrixDisplay(confusion_matrix(y.iloc[test], pred),
                           display_labels=["Non-haz.", "Hazardous"]).plot(
        ax=ax[0], cmap="Blues", colorbar=False)
    ax[0].set_title("Test set confusion matrix")
    ax[1].barh([FEATURES[i] for i in order], imp.importances_mean[order])
    ax[1].set_title("Permutation importance (drop in PR-AUC)")
    fig.tight_layout()
    fig.savefig("neo_results.png", dpi=130)

    example = X.iloc[test[0]].to_dict()
    print("\nExample prediction:", predict_neo(example), "| actual:", int(y.iloc[test[0]]))


if __name__ == "__main__":
    main()