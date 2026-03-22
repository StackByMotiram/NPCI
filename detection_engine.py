"""
NPCI PS3 — AI-Powered Insider Threat Detection
Module: detection_engine.py
Ensemble: Isolation Forest + Random Forest + Gradient Boosting
"""

import os, json, pickle, warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, roc_auc_score,
    confusion_matrix, classification_report
)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

RISK_THRESHOLDS = {"low": 0.20, "medium": 0.40, "high": 0.65, "critical": 0.82}

# ─── Dynamic feature list ─────────────────────────────────────────────────────
# We auto-detect numeric columns at runtime, excluding identity/label columns.
EXCLUDE_COLS = {"user_id", "user_id_hash", "is_threat", "department",
                "role", "functional_unit", "team", "supervisor"}

def get_feature_cols(df: pd.DataFrame) -> list:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in num_cols if c not in EXCLUDE_COLS]

# ─── Persistence ──────────────────────────────────────────────────────────────
def save_model(obj, name):
    with open(os.path.join(MODEL_DIR, f"{name}.pkl"), "wb") as f:
        pickle.dump(obj, f)

def load_model(name):
    p = os.path.join(MODEL_DIR, f"{name}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f: return pickle.load(f)
    return None

def save_metrics(m, name="metrics"):
    with open(os.path.join(MODEL_DIR, f"{name}.json"), "w") as f:
        json.dump(m, f, indent=2)

def load_metrics(name="metrics"):
    p = os.path.join(MODEL_DIR, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else {}

# ─── Individual models ────────────────────────────────────────────────────────
class IsoForestModel:
    def __init__(self, contamination=0.05):
        self.scaler = StandardScaler()
        self.model  = IsolationForest(
            n_estimators=200, contamination=contamination,
            random_state=42, n_jobs=-1)
        self.fitted = False

    def fit(self, X):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs)
        self.fitted = True

    def anomaly_scores(self, X) -> np.ndarray:
        Xs = self.scaler.transform(X)
        raw = self.model.score_samples(Xs)       # more negative = more anomalous
        normed = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
        return 1.0 - normed                       # 1 = most anomalous


class RFModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = RandomForestClassifier(
            n_estimators=300, max_depth=15,
            class_weight="balanced", min_samples_split=3,
            random_state=42, n_jobs=-1)
        self.feature_names = []
        self.fitted = False

    def fit(self, X, y):
        self.feature_names = list(X.columns)
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        self.fitted = True

    def predict_proba(self, X) -> np.ndarray:
        Xs = self.scaler.transform(X[self.feature_names])
        return self.model.predict_proba(Xs)[:, 1]

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def importances(self) -> pd.Series:
        return pd.Series(self.model.feature_importances_,
                         index=self.feature_names).sort_values(ascending=False)


class GBModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=5, subsample=0.8, random_state=42)
        self.feature_names = []
        self.fitted = False

    def fit(self, X, y):
        self.feature_names = list(X.columns)
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        self.fitted = True

    def predict_proba(self, X) -> np.ndarray:
        Xs = self.scaler.transform(X[self.feature_names])
        return self.model.predict_proba(Xs)[:, 1]

# ─── Ensemble ─────────────────────────────────────────────────────────────────
class EnsembleDetector:
    W = {"iso": 0.25, "rf": 0.45, "gb": 0.30}

    def __init__(self):
        self.iso = IsoForestModel()
        self.rf  = RFModel()
        self.gb  = GBModel()
        self.feature_names = []
        self.fitted = False

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.feature_names = list(X.columns)
        print("[Engine] Training Isolation Forest...")
        self.iso.fit(X)
        print("[Engine] Training Random Forest (balanced)...")
        self.rf.fit(X, y)
        print("[Engine] Training Gradient Boosting...")
        self.gb.fit(X, y)
        self.fitted = True

    def risk_scores(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.feature_names]
        return np.clip(
            self.W["iso"] * self.iso.anomaly_scores(X) +
            self.W["rf"]  * self.rf.predict_proba(X) +
            self.W["gb"]  * self.gb.predict_proba(X),
            0, 1
        )

    def predict(self, X: pd.DataFrame, thresh=0.45) -> np.ndarray:
        return (self.risk_scores(X) >= thresh).astype(int)

    def risk_level(self, score: float) -> str:
        if score >= RISK_THRESHOLDS["critical"]: return "CRITICAL"
        if score >= RISK_THRESHOLDS["high"]:     return "HIGH"
        if score >= RISK_THRESHOLDS["medium"]:   return "MEDIUM"
        if score >= RISK_THRESHOLDS["low"]:      return "LOW"
        return "NORMAL"

# ─── Training entry point ─────────────────────────────────────────────────────
def train_and_evaluate(features: pd.DataFrame) -> dict:
    feat_cols = get_feature_cols(features)
    X = features[feat_cols].fillna(0)
    y = features["is_threat"].values if "is_threat" in features.columns else None

    if y is None:
        raise ValueError("'is_threat' column missing — run pipeline with answers file.")

    n_threats = int(y.sum())
    contamination = max(0.01, min(0.15, n_threats / max(len(y), 1)))

    print(f"[Engine] {len(X)} users | {n_threats} threats ({y.mean()*100:.1f}%) | "
          f"contamination={contamination:.3f}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y if n_threats >= 4 else None, random_state=42
    )

    detector = EnsembleDetector()
    detector.iso.model.contamination = contamination
    detector.fit(X_tr, y_tr)

    y_pred   = detector.predict(X_te)
    y_scores = detector.risk_scores(X_te)

    prec = precision_score(y_te, y_pred, zero_division=0)
    rec  = recall_score(y_te, y_pred, zero_division=0)
    f1   = f1_score(y_te, y_pred, zero_division=0)
    acc  = accuracy_score(y_te, y_pred)
    auc  = roc_auc_score(y_te, y_scores) if len(np.unique(y_te)) > 1 else 0.0
    cm   = confusion_matrix(y_te, y_pred).tolist()
    cr   = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
    imp  = {k: round(float(v), 4) for k, v in detector.rf.importances().head(12).items()}

    print(f"[Engine] Precision={prec:.4f}  Recall={rec:.4f}  "
          f"F1={f1:.4f}  AUC={auc:.4f}")

    metrics = {
        "trained_at": datetime.now().isoformat(),
        "n_users": int(len(X)),
        "n_threats": n_threats,
        "threat_pct": round(float(y.mean()) * 100, 2),
        "train_size": int(len(X_tr)),
        "test_size": int(len(X_te)),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        "classification_report": cr,
        "top_features": imp,
        "feature_count": len(feat_cols),
    }

    save_model(detector, "ensemble_detector")
    save_metrics(metrics)
    print("[Engine] ✅ Model saved.")
    return metrics

# ─── Inference entry point ────────────────────────────────────────────────────
def run_inference(features: pd.DataFrame) -> pd.DataFrame:
    detector: EnsembleDetector = load_model("ensemble_detector")
    if detector is None:
        raise FileNotFoundError("No trained model found — run train_and_evaluate() first.")

    feat_cols = get_feature_cols(features)
    X = features[feat_cols].fillna(0)

    scores  = detector.risk_scores(X)
    preds   = detector.predict(X)
    levels  = [detector.risk_level(s) for s in scores]

    out = features.copy()
    out["risk_score"]       = np.round(scores, 4)
    out["predicted_threat"] = preds
    out["risk_level"]       = levels
    return out.sort_values("risk_score", ascending=False).reset_index(drop=True)

if __name__ == "__main__":
    from data_pipeline import load_features
    feats = load_features()
    if feats.empty:
        print("No features found. Run data_pipeline.py first.")
    else:
        m = train_and_evaluate(feats)
        r = run_inference(feats)
        print(r[["user_id","risk_score","risk_level","is_threat"]].head(15).to_string(index=False))
