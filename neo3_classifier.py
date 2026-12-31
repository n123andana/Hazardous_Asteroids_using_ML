
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             classification_report, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
# orbiting_body and sentry_object are constant; id and name only identify the object
FEATURES = ["absolute_magnitude", "est_diameter", "relative_velocity", "miss_distance"]
NAMES = ["Non-hazardous", "Hazardous"]


def load(path):
    df = pd.read_csv(path)
    df["est_diameter"] = df[["est_diameter_min", "est_diameter_max"]].mean(axis=1)
    return df[FEATURES], df["hazardous"].astype(int), df["id"]


def predict_neo(features, bundle_path="neo3_model.joblib"):
    """features: dict with every name in FEATURES."""
    b = joblib.load(bundle_path)
    prob = b["model"].predict_proba(pd.DataFrame([features])[FEATURES])[0, 1]
    return ("HAZARDOUS" if prob >= b["threshold"] else "NON-HAZARDOUS"), float(prob)


def main():
    X, y, groups = load(sys.argv[1] if len(sys.argv) > 1 else "neo_3.csv")
    print(f"{len(X)} rows, {groups.nunique()} objects, {y.mean():.1%} hazardous")

    # All rows of one object stay on the same side of every split
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(cv.split(X, y, groups))
    Xtr, ytr, gtr, Xte, yte = X.iloc[train], y.iloc[train], groups.iloc[train], X.iloc[test], y.iloc[test]

    print(f"Baseline, always 'non-hazardous': accuracy={1 - yte.mean():.3f}, recall=0")
    rule = (Xte["absolute_magnitude"] <= 22).astype(int)
    print("Baseline, rule H <= 22:")
    print(classification_report(yte, rule, digits=3, target_names=NAMES))

    models = {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, class_weight="balanced",
            early_stopping=False, random_state=SEED),
    }
    best = None
    for name, model in models.items():
        oof = cross_val_predict(model, Xtr, ytr, cv=cv, groups=gtr, method="predict_proba")[:, 1]
        ap = average_precision_score(ytr, oof)
        print(f"CV {name:22s} PR-AUC={ap:.3f} ROC-AUC={roc_auc_score(ytr, oof):.3f}")
        if best is None or ap > best[0]:
            best = (ap, name, model, oof)
    _, name, model, oof = best

    # Threshold maximising F2: a missed hazard costs more than a false alarm
    p, r, t = precision_recall_curve(ytr, oof)
    f2 = 5 * p[:-1] * r[:-1] / (4 * p[:-1] + r[:-1] + 1e-12)
    threshold = float(t[np.argmax(f2)])

    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    pred = (prob >= threshold).astype(int)
    print(f"\nSelected: {name}, threshold={threshold:.3f}")
    print(f"TEST records={len(yte)} accuracy={accuracy_score(yte, pred):.3f} "
          f"ROC-AUC={roc_auc_score(yte, prob):.3f} PR-AUC={average_precision_score(yte, prob):.3f}")
    print(classification_report(yte, pred, digits=3, target_names=NAMES))
    print(confusion_matrix(yte, pred))
    joblib.dump({"model": model, "threshold": threshold}, "neo3_model.joblib")

    imp = permutation_importance(model, Xte, yte, n_repeats=10,
                                 scoring="average_precision", random_state=SEED)
    print(dict(zip(FEATURES, imp.importances_mean.round(3))))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(yte, pred), display_labels=NAMES).plot(
        ax=ax[0], cmap="Blues", colorbar=False, values_format="d")
    ax[0].set_title("Test set confusion matrix")
    ax[1].barh(FEATURES, imp.importances_mean)
    ax[1].set_title("Permutation importance (drop in PR-AUC)")
    fig.tight_layout()
    fig.savefig("neo3_results.png", dpi=130)


if __name__ == "__main__":
    main()