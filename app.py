from flask import Flask, render_template, request, redirect, url_for, session, jsonify, Response
import os
import json
import io
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ML service (dataset-based training and prediction)
try:
    from ml_models import (
        train_all_models,
        find_dataset_csv,
        predict_with_tabular_model,
        predict_with_tabular_model_vector,
        get_metadata,
        models_trained,
        LABELS,
    )
except ImportError:
    train_all_models = find_dataset_csv = get_metadata = models_trained = None
    predict_with_tabular_model = predict_with_tabular_model_vector = None
    LABELS = ["ht1", "ht2", "nt", "pt"]

app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-this'  # Change this to a random secret key
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB max file size

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# Model accuracy data from your research
MODEL_ACCURACIES = {
    'avgpool_vgg16': 0.80,
    'vgg16': 0.71,
    'resnet50': 0.45,
    'xgboost': 0.40,
    'alexnet': 0.39,
    'svm': 0.39,
    'knn': 0.38
}

MODEL_NAMES = {
    'avgpool_vgg16': 'AvgPool VGG-16',
    'vgg16': 'VGG-16',
    'resnet50': 'Resnet-50',
    'xgboost': 'XGBoost',
    'alexnet': 'Alexnet',
    'svm': 'SVM',
    'knn': 'KNN'
}


def load_model(model_name):
    """
    Load your trained model here
    Replace this with your actual model loading code
    """
    # For now, returning None as placeholder
    return None


def preprocess_image(image_path, model_name):
    """
    Preprocess the image for your model
    Replace this with your actual preprocessing code
    """
    return None


def predict_with_model(model, preprocessed_image, model_key):
    """
    Make prediction: use trained ML models (knn/svm/xgboost) when available and features provided;
    otherwise fallback to demo (random) for image-based flow.
    """
    import random
    # For image upload we don't have a feature vector; use demo unless you add feature extraction
    if predict_with_tabular_model_vector and models_trained and model_key in ("knn", "svm", "xgboost"):
        meta = get_metadata()
        if meta and meta.get("feature_names"):
            # No features from image here - would need PPG feature extraction; use fallback
            n = len(meta["feature_names"])
            fake_vector = [float(random.uniform(0, 1)) for _ in range(n)]
            result, confidence = predict_with_tabular_model_vector(model_key, fake_vector)
            if result is not None:
                return result, confidence
    result = random.choice(LABELS)
    confidence = MODEL_ACCURACIES.get(model_key, 0.5)
    return result, confidence


# ---------------- Language selection routes ---------------- #

@app.route("/choose-language")
def choose_language():
    """
    Page where user chooses UI language.
    """
    return render_template("choose_language.html")


@app.route("/set_language", methods=["POST"])
def set_language():
    """
    Store selected language in session and go to upload page.
    """
    data = request.get_json(silent=True) or {}
    lang = data.get("language", "en")
    session["language"] = lang
    return redirect(url_for("upload"))


# ---------------- Existing routes ---------------- #

@app.route('/')
def index():
    """
    Landing page with animated welcome screen and language selection
    This is your beautiful animated homepage
    """
    # You can access selected language if needed
    lang = session.get("language", "en")
    return render_template('index.html', lang=lang)


@app.route('/upload')
def upload():
    """
    Upload page where users select PPG image and model
    """
    lang = session.get("language", "en")
    return render_template('upload.html', lang=lang)


@app.route('/predict-data')
def predict_data_page():
    """
    Predict using trained ML models: enter health metrics (Age, BP, etc.).
    """
    meta = get_metadata() if get_metadata else None
    feature_names = (meta.get("feature_names", []) if meta else []) or [
        "Num.", "subject_ID", "Age(year)", "Height(cm)", "Weight(kg)",
        "Systolic Blood Pressure(mmHg)", "Diastolic Blood Pressure(mmHg)",
        "Heart Rate(b/m)", "BMI(kg/m^2)"
    ]
    accuracies = _get_accuracies()
    return render_template(
        "predict_data.html",
        feature_names=feature_names,
        trained=bool(meta and meta.get("trained")),
        accuracies=accuracies,
    )


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle prediction request
    Processes uploaded image and returns prediction
    """
    # Check if file was uploaded
    if 'file' not in request.files:
        print("No file in request")
        return redirect(url_for('upload'))

    file = request.files['file']

    # Check if file is selected
    if file.filename == '':
        print("No file selected")
        return redirect(url_for('upload'))

    # Check if file is allowed
    if not allowed_file(file.filename):
        print(f"File type not allowed: {file.filename}")
        return redirect(url_for('upload'))

    # Get selected model
    model_key = request.form.get('model', 'avgpool_vgg16')
    model_name = MODEL_NAMES.get(model_key, 'AvgPool VGG-16')

    print(f"Processing prediction with model: {model_name}")

    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        print(f"File saved to: {filepath}")

        # Load model (replace with your actual model loading)
        model = load_model(model_key)

        # Preprocess image
        preprocessed_image = preprocess_image(filepath, model_key)

        # Make prediction
        result, confidence = predict_with_model(model, preprocessed_image, model_key)
        print(f"Prediction result: {result}, confidence: {confidence}")

        # Prepare all models data for comparison (use trained accuracies if available)
        accuracies = _get_accuracies()
        all_models = {
            MODEL_NAMES[k]: v for k, v in accuracies.items()
        }

        # Store prediction data in session
        session['predictionData'] = {
            'model': model_name,
            'result': result,
            'confidence': float(confidence),  # Ensure it's a JSON-serializable float
            'allModels': all_models
        }

        print("Prediction data stored in session successfully")
        return redirect(url_for('result'))

    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        # In production, you might want to show an error page
        return redirect(url_for('upload'))


@app.route('/result')
def result():
    """
    Result page showing prediction with charts and analysis
    """
    # Get prediction data from session
    prediction_data = session.get('predictionData', None)

    if not prediction_data:
        print("No prediction data in session, redirecting to upload")
        # If no prediction data, redirect to upload page
        return redirect(url_for('upload'))

    lang = session.get("language", "en")
    print(f"Rendering result page with data: {prediction_data}")
    # Pass prediction_data and lang to template context
    return render_template('result.html', prediction_data=prediction_data, lang=lang)


@app.route('/api/prediction-data')
def get_prediction_data():
    """
    API endpoint to get prediction data as JSON
    Used by result.html JavaScript to display data
    """
    prediction_data = session.get('predictionData', {})
    return json.dumps(prediction_data)


# ---------------- ML dataset & training API ---------------- #

def _get_accuracies():
    """Use trained accuracies if available, else default."""
    acc = dict(MODEL_ACCURACIES)
    if get_metadata:
        meta = get_metadata()
        if meta and meta.get("accuracies"):
            for k, v in meta["accuracies"].items():
                acc[k] = v
    return acc


def _placeholder_png(message="N/A"):
    """Return a small PNG with text so img tag never gets HTML/JSON."""
    fig, ax = plt.subplots(figsize=(4, 3))
    fig.patch.set_facecolor("#1a1f3a")
    ax.set_facecolor("#1a1f3a")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=14, color="white", transform=ax.transAxes)
    ax.axis("off")
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="#1a1f3a", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _load_metadata_for_viz():
    """Load metadata, with fallback to app root path so images work regardless of cwd."""
    meta = get_metadata() if get_metadata else None
    if meta:
        return meta
    try:
        fallback_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "metadata.json")
        if os.path.isfile(fallback_path):
            with open(fallback_path, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return None


def _confusion_matrix_png(model_key: str):
    """Generate confusion matrix heatmap as PNG bytes. Returns (bytes, None) or (None, error)."""
    try:
        meta = _load_metadata_for_viz()
        if not meta or not meta.get("confusion_matrices"):
            return None, "No confusion matrices (re-train models)."
        cm_list = meta["confusion_matrices"].get(model_key)
        if not cm_list:
            return None, "Unknown model."
        labels = list(meta.get("labels", LABELS))
        cm = np.array(cm_list, dtype=float)
        if cm.size == 0 or cm.ndim != 2:
            return None, "Invalid matrix."
        n = len(labels)
        if cm.shape[0] != n or cm.shape[1] != n:
            labels = [str(i) for i in range(cm.shape[0])]
            n = cm.shape[0]
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        vmax = max(float(np.max(cm)), 1.0)
        im = ax.imshow(cm, cmap="viridis", aspect="auto", vmin=0, vmax=vmax)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels[:n])
        ax.set_yticklabels(labels[:n])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        for i in range(n):
            for j in range(n):
                val = int(cm[i, j])
                color = "white" if (vmax > 0 and cm[i, j] > vmax / 2) else "black"
                ax.text(j, i, val, ha="center", va="center", color=color, fontweight="bold")
        plt.colorbar(im, ax=ax)
        ax.set_title(f"{model_key.upper()} Confusion Matrix")
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue(), None
    except Exception as e:
        print(f"Confusion matrix image error for {model_key}: {e}")
        import traceback
        traceback.print_exc()
        return None, str(e)


@app.route('/api/models', methods=['GET'])
def api_models():
    """
    Get ML models metadata: accuracies, feature names, labels.
    """
    if not get_metadata:
        return jsonify({"error": "ML module not available"}), 500
    meta = get_metadata()
    if not meta:
        return jsonify({
            "trained": False,
            "message": "No models trained yet. POST to /api/train with a dataset CSV or run train_models.py",
            "accuracies": _get_accuracies(),
            "labels": LABELS,
        })
    return jsonify({
        "trained": True,
        "accuracies": meta.get("accuracies", _get_accuracies()),
        "feature_names": meta.get("feature_names", []),
        "labels": meta.get("labels", LABELS),
        "n_samples": meta.get("n_samples"),
        "confusion_matrices": meta.get("confusion_matrices"),
    })


@app.route('/api/confusion-matrix/<model_key>')
def api_confusion_matrix_image(model_key):
    """Serve confusion matrix heatmap image for a model (knn, svm, xgboost). Always returns image/png."""
    model_key = (model_key or "").lower()
    if model_key not in ("knn", "svm", "xgboost"):
        png = _placeholder_png("Unknown model")
        return Response(png, mimetype="image/png")
    png_bytes, err = _confusion_matrix_png(model_key)
    if err:
        png_bytes = _placeholder_png("Re-train to see matrix")
    return Response(png_bytes, mimetype="image/png", headers={"Cache-Control": "no-cache"})


@app.route('/visualize')
def visualize_page():
    """Page showing confusion matrices and accuracy chart for all trained models."""
    meta = _load_metadata_for_viz() or (get_metadata() if get_metadata else None)
    accuracies = _get_accuracies()
    confusion_matrices = (meta or {}).get("confusion_matrices") or {}
    labels = list((meta or {}).get("labels", LABELS))
    # Per-matrix max for heatmap color scale
    cm_max = {}
    for k, grid in confusion_matrices.items():
        try:
            cm_max[k] = max(max(row) for row in grid) if grid else 1
            if cm_max[k] <= 0:
                cm_max[k] = 1
        except Exception:
            cm_max[k] = 1
    return render_template(
        "visualize.html",
        trained=bool(meta and meta.get("trained")),
        accuracies=accuracies,
        confusion_matrices=confusion_matrices,
        cm_labels=labels,
        cm_max=cm_max,
        model_keys=["knn", "svm", "xgboost"],
    )


@app.route('/api/train', methods=['POST'])
def api_train():
    """
    Train all ML models from dataset.
    Optional: upload CSV file (field name 'file') or use path in body {'csv_path': '...'}.
    Otherwise uses first CSV in backend/data.
    """
    if not train_all_models:
        return jsonify({"ok": False, "error": "ML module not available"}), 500
    csv_path = None
    if request.files and 'file' in request.files:
        f = request.files['file']
        if f.filename and f.filename.lower().endswith('.csv'):
            from flask import current_app
            path = os.path.join(current_app.config['UPLOAD_FOLDER'], secure_filename(f.filename))
            f.save(path)
            csv_path = path
    if not csv_path and request.is_json:
        csv_path = request.get_json(silent=True) or {}
        csv_path = csv_path.get('csv_path') or None
    out = train_all_models(csv_path)
    if not out.get("ok"):
        return jsonify({"ok": False, "error": out.get("error", "Training failed")}), 400
    return jsonify({
        "ok": True,
        "accuracies": out.get("accuracies"),
        "n_samples": out.get("n_samples"),
        "message": "Models trained and saved.",
    })


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Predict using one model (dataset-based).
    Body JSON: { "model": "knn"|"svm"|"xgboost", "features": [v1, v2, ...] }
    or { "model": "...", "features": { "feature_name": value, ... } }
    """
    if not predict_with_tabular_model_vector and not predict_with_tabular_model:
        return jsonify({"error": "ML module not available"}), 500
    if not models_trained():
        return jsonify({"error": "No models trained. Call POST /api/train first or run train_models.py"}), 400
    data = request.get_json(silent=True) or {}
    model_key = (data.get("model") or "knn").lower()
    if model_key not in ("knn", "svm", "xgboost"):
        return jsonify({"error": "model must be knn, svm, or xgboost"}), 400
    features = data.get("features")
    if features is None:
        return jsonify({"error": "Missing 'features' (list or object)"}), 400
    if isinstance(features, dict):
        label, confidence = predict_with_tabular_model(model_key, features)
    else:
        label, confidence = predict_with_tabular_model_vector(model_key, list(features))
    if label is None:
        return jsonify({"error": "Prediction failed (wrong feature count?)"}), 400
    return jsonify({"model": model_key, "result": label, "confidence": confidence})


@app.route('/api/predict-all', methods=['POST'])
def api_predict_all():
    """
    Run prediction with all trained ML models on the same features.
    Body JSON: { "features": [v1, v2, ...] } or { "features": { "name": value, ... } }
    """
    if not (predict_with_tabular_model_vector or predict_with_tabular_model) or not models_trained():
        return jsonify({"error": "No models trained. Call POST /api/train first."}), 400
    data = request.get_json(silent=True) or {}
    features = data.get("features")
    if features is None:
        return jsonify({"error": "Missing 'features'"}), 400
    results = {}
    for model_key in ("knn", "svm", "xgboost"):
        if isinstance(features, dict):
            label, confidence = predict_with_tabular_model(model_key, features)
        else:
            label, confidence = predict_with_tabular_model_vector(model_key, list(features))
        if label is not None:
            results[model_key] = {"result": label, "confidence": confidence}
    return jsonify({"predictions": results})


# Error handlers
@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return 'File is too large. Maximum size is 5MB.', 413


@app.errorhandler(404)
def page_not_found(error):
    """Handle 404 error - redirect to home"""
    return redirect(url_for('index'))


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 error"""
    print(f"Internal server error: {error}")
    import traceback
    traceback.print_exc()
    return 'An internal error occurred. Please try again.', 500


if __name__ == '__main__':
    # Run the application
    # Set debug=True for development, False for production
    app.run(debug=True, host='0.0.0.0', port=5000)
