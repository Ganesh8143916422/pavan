"""
ML service: load dataset (CSV), train KNN/SVM/XGBoost, save/load models and predict.
Supports hypertension classes: ht1, ht2, nt, pt.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb

# Paths
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BACKEND_DIR, "data")
MODELS_DIR = os.path.join(BACKEND_DIR, "models")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.joblib")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")

# Expected hypertension labels (match your app)
LABELS = ["ht1", "ht2", "nt", "pt"]

# Target column names to look for (first match wins)
TARGET_NAMES = ["label", "class", "target", "category", "outcome", "hypertension"]


def _ensure_models_dir():
    os.makedirs(MODELS_DIR, exist_ok=True)


# PPG-BP Excel: map Hypertension column to our labels
HYPERTENSION_MAP = {
    "stage 1 hypertension": "ht1",
    "stage 2 hypertension": "ht2",
    "normal": "nt",
    "prehypertension": "pt",
}


def find_dataset_csv():
    """Find first CSV in data folder that is not predictions.csv."""
    if not os.path.isdir(DATA_DIR):
        return None
    for f in sorted(os.listdir(DATA_DIR)):
        if f.lower().endswith(".csv") and "prediction" not in f.lower():
            return os.path.join(DATA_DIR, f)
    return None


def find_dataset_file():
    """Find dataset: prefer extracted PPG-BP Excel, then CSV/Excel in data folder."""
    project_root = os.path.dirname(BACKEND_DIR)
    xlsx_path = os.path.join(project_root, "dataset", "PPG-BP Database", "Data File", "PPG-BP dataset.xlsx")
    if os.path.isfile(xlsx_path):
        return xlsx_path
    found = find_dataset_csv()
    if found:
        return found
    if os.path.isdir(DATA_DIR):
        for f in sorted(os.listdir(DATA_DIR)):
            if f.lower().endswith(".xlsx") and "prediction" not in f.lower():
                return os.path.join(DATA_DIR, f)
    return None


def _load_excel_ppg_bp(path: str):
    """Load PPG-BP dataset.xlsx (header in row 1), map Hypertension to ht1/ht2/nt/pt."""
    df = pd.read_excel(path, sheet_name=0, header=1)
    if "Hypertension" not in df.columns:
        return None
    # Map labels
    y_raw = df["Hypertension"].astype(str).str.strip().str.lower()
    y = y_raw.map(lambda v: HYPERTENSION_MAP.get(v, v))
    df = df.copy()
    df["label"] = y
    # Only keep rows with known labels
    df = df[df["label"].isin(LABELS)]
    # Feature columns: numeric only (exclude label and text columns)
    feature_cols = [c for c in df.columns if c != "label" and c != "Hypertension"]
    X = df[feature_cols].select_dtypes(include=[np.number])
    if X.empty:
        return None
    df = df.loc[X.index].copy()
    df = pd.concat([X, df[["label"]]], axis=1)
    return df


def infer_target_column(df: pd.DataFrame):
    """Infer target column: by name or use last column."""
    for name in TARGET_NAMES:
        if name in df.columns:
            return name
    # Use last column as target
    return df.columns[-1]


def load_and_prepare_data(csv_path=None):
    """
    Load CSV or PPG-BP Excel, infer target, encode labels, scale features.
    Returns dict with X_train, X_test, y_train, y_test, scaler, label_encoder, etc.
    """
    path = csv_path or find_dataset_file()
    if not path or not os.path.isfile(path):
        return None

    if path.lower().endswith(".xlsx"):
        df = _load_excel_ppg_bp(path)
        if df is None:
            return None
        target_col = "label"
        feature_cols = [c for c in df.columns if c != "label"]
        X = df[feature_cols]
        y = df["label"]
    else:
        df = pd.read_csv(path)
        if df.empty or len(df.columns) < 2:
            return None
        target_col = infer_target_column(df)
        feature_cols = [c for c in df.columns if c != target_col]
        X = df[feature_cols].select_dtypes(include=[np.number])
        if X.empty:
            return None
        y_raw = df[target_col].astype(str).str.strip().str.lower()
        label_map = {lb: lb for lb in LABELS}
        for lb in LABELS:
            label_map[lb.upper()] = lb
        y = y_raw.map(lambda v: label_map.get(v, v))
        known = y.isin(LABELS)
        if not known.any():
            return None
        X, y = X.loc[known], y[known]

    # Encode labels to int
    le = LabelEncoder()
    le.fit(LABELS)
    y_enc = le.transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "label_encoder": le,
        "target_name": target_col,
        "feature_names": list(X.columns),
        "n_samples": len(X),
    }


def train_all_models(csv_path=None):
    """
    Train KNN, SVM, XGBoost on dataset; save models, scaler, label encoder and metadata.
    Returns dict with accuracies and status.
    """
    _ensure_models_dir()
    data = load_and_prepare_data(csv_path)
    if data is None:
        return {"ok": False, "error": "No valid dataset CSV found in data folder or path."}

    scaler = data["scaler"]
    le = data["label_encoder"]
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)

    results = {}
    labels_display = LABELS  # order: ht1, ht2, nt, pt

    def _train_one(key, model, X_tr, y_tr, X_te, y_te):
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        acc = float(accuracy_score(y_te, pred))
        cm = confusion_matrix(y_te, pred, labels=list(range(len(LABELS))))
        cm_list = cm.tolist()
        joblib.dump(model, os.path.join(MODELS_DIR, f"{key}.joblib"))
        return {"accuracy": acc, "report": classification_report(y_te, pred, output_dict=True, zero_division=0), "confusion_matrix": cm_list}

    # KNN
    knn = KNeighborsClassifier(n_neighbors=5, weights="distance")
    results["knn"] = _train_one("knn", knn, X_train, y_train, X_test, y_test)

    # SVM
    svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
    results["svm"] = _train_one("svm", svm, X_train, y_train, X_test, y_test)

    # XGBoost
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
    )
    results["xgboost"] = _train_one("xgboost", xgb_model, X_train, y_train, X_test, y_test)

    # Metadata for API (include confusion matrices for visualization)
    meta = {
        "trained": True,
        "n_samples": data["n_samples"],
        "feature_names": data["feature_names"],
        "target_name": data["target_name"],
        "labels": LABELS,
        "accuracies": {k: v["accuracy"] for k, v in results.items()},
        "confusion_matrices": {k: v["confusion_matrix"] for k, v in results.items()},
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    return {"ok": True, "accuracies": meta["accuracies"], "n_samples": data["n_samples"], "results": results}


def load_scaler_and_encoder():
    if not os.path.isfile(SCALER_PATH) or not os.path.isfile(LABEL_ENCODER_PATH):
        return None, None
    return joblib.load(SCALER_PATH), joblib.load(LABEL_ENCODER_PATH)


def predict_with_tabular_model(model_key: str, features_dict: dict):
    """
    Predict using a trained tabular model (knn, svm, xgboost).
    features_dict: map of feature_name -> value (numeric).
    Returns (label_str, confidence) or (None, 0) if model missing.
    """
    scaler, le = load_scaler_and_encoder()
    if scaler is None or le is None:
        return None, 0.0

    path = os.path.join(MODELS_DIR, f"{model_key}.joblib")
    if not os.path.isfile(path):
        return None, 0.0

    with open(METADATA_PATH, "r") as f:
        meta = json.load(f)
    feature_names = meta.get("feature_names", [])

    # Build vector in same order as training
    X = np.array([[float(features_dict.get(n, 0)) for n in feature_names]])
    X = scaler.transform(X)

    model = joblib.load(path)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        idx = int(np.argmax(proba))
        confidence = float(proba[idx])
    else:
        idx = int(model.predict(X)[0])
        confidence = 0.0
    label = le.inverse_transform([idx])[0]
    return label, confidence


def predict_with_tabular_model_vector(model_key: str, feature_vector: list):
    """
    Predict using a trained tabular model with a list of numeric features (same order as feature_names).
    Returns (label_str, confidence) or (None, 0).
    """
    scaler, le = load_scaler_and_encoder()
    if scaler is None or le is None:
        return None, 0.0

    path = os.path.join(MODELS_DIR, f"{model_key}.joblib")
    if not os.path.isfile(path):
        return None, 0.0

    X = np.array([feature_vector], dtype=float)
    X = scaler.transform(X)
    model = joblib.load(path)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        idx = int(np.argmax(proba))
        confidence = float(proba[idx])
    else:
        idx = int(model.predict(X)[0])
        confidence = 0.0
    label = le.inverse_transform([idx])[0]
    return label, confidence


def get_metadata():
    """Return training metadata if available."""
    if not os.path.isfile(METADATA_PATH):
        return None
    with open(METADATA_PATH, "r") as f:
        return json.load(f)


def models_trained():
    """Check if at least one tabular model is trained."""
    for key in ["knn", "svm", "xgboost"]:
        if os.path.isfile(os.path.join(MODELS_DIR, f"{key}.joblib")):
            return True
    return False
