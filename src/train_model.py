import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    mean_absolute_error, r2_score, roc_auc_score
)
import json

FEATURES = [
    "age", "bmi", "systolic_bp", "diastolic_bp", "heart_rate",
    "glucose", "cholesterol", "smoking", "exercise_hours_per_week",
    "sleep_hours", "stress_level", "family_history"
]

def train(data_path="data/health_data.csv"):
    print("🧠 PulseIQ — Training Models\n" + "="*40)

    df = pd.read_csv(data_path)
    print(f"📊 Loaded {len(df)} patients | {len(FEATURES)} features")

    X = df[FEATURES].copy()
    y_class = df["risk_category"].map({"Low": 0, "Medium": 1, "High": 2})
    y_reg   = df["risk_score"]

    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
    )

    
    print("\n🌲 Training Risk Classifier (Random Forest)...")
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_split=5,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_train, yc_train)
    yc_pred = clf.predict(X_test)
    yc_prob = clf.predict_proba(X_test)

    clf_metrics = {
        "accuracy": float((yc_pred == yc_test).mean().round(4)),
        "auc_roc": round(float(roc_auc_score(yc_test, yc_prob, multi_class="ovr", average="macro")), 4),
        "cv_score": float(cross_val_score(clf, X, y_class, cv=5, scoring="accuracy").mean().round(4))
    }
    print(f"   Accuracy : {clf_metrics['accuracy']:.2%}")
    print(f"   AUC-ROC  : {clf_metrics['auc_roc']:.4f}")
    print(f"   CV Score : {clf_metrics['cv_score']:.4f}")
    print("\n" + classification_report(yc_test, yc_pred, target_names=["Low","Medium","High"]))

   
    print("📈 Training Risk Score Regressor (Gradient Boosting)...")
    reg = GradientBoostingRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42
    )
    reg.fit(X_train, yr_train)
    yr_pred = reg.predict(X_test)

    reg_metrics = {
        "mae":  round(float(mean_absolute_error(yr_test, yr_pred)), 4),
        "r2":   round(float(r2_score(yr_test, yr_pred)), 4)
    }
    print(f"   MAE : {reg_metrics['mae']:.2f}")
    print(f"   R²  : {reg_metrics['r2']:.4f}")

    importances = dict(zip(FEATURES, clf.feature_importances_.round(4)))
    importances = dict(sorted(importances.items(), key=lambda x: -x[1]))

    
    Path("models").mkdir(exist_ok=True)
    joblib.dump(clf, "models/risk_classifier.pkl")
    joblib.dump(reg, "models/risk_regressor.pkl")

    metadata = {
        "features": FEATURES,
        "label_map": {0: "Low", 1: "Medium", 2: "High"},
        "classifier_metrics": clf_metrics,
        "regressor_metrics": reg_metrics,
        "feature_importances": importances,
        "train_size": len(X_train),
        "test_size": len(X_test)
    }
    with open("models/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n✅ Models saved to models/")
    return clf, reg, metadata

if __name__ == "__main__":
    train()