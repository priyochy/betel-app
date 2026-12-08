import os
import sys

# Quiet terminal: these must be set BEFORE tensorflow / transformers are imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import base64
import csv
import json
import logging
import threading
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore")
logging.getLogger("werkzeug").setLevel(logging.ERROR)  # hides request log + dev-server warning
logging.getLogger("tensorflow").setLevel(logging.ERROR)

import cv2
import joblib
import numpy as np
from flask import Flask, abort, render_template, request, send_from_directory
from flask import cli as flask_cli


class Quiet:
    """Mute stderr (Python and C++ messages) while the heavy libraries load. Real errors still show."""
    def __enter__(self):
        sys.stderr.flush()
        self.old_fd, self.null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 2)
        self.old_err, sys.stderr = sys.stderr, open(os.devnull, "w")

    def __exit__(self, *exc):
        sys.stderr.close()
        sys.stderr = self.old_err
        os.dup2(self.old_fd, 2)
        os.close(self.old_fd)
        os.close(self.null)


with Quiet():
    from tensorflow import keras
    import gate
    from explain import heatmap
    from views import affected_area, feature_views
    from features import IMG_SIZE, extract_features, preprocess

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # largest upload: 25 MB
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 7 * 24 * 3600  # browser keeps images/plots, so pages open fast
try:
    from flask_compress import Compress
    Compress(app)  # gzip for HTML / CSS / tables
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# stop with a clear message if a required file is missing
REQUIRED = ["handcrafted_model.pkl", "automated_model.keras", "class_names.json", "comparison.json"]
missing = [n for n in REQUIRED if not os.path.exists(os.path.join(MODEL_DIR, n))]
if missing:
    raise SystemExit("Missing in the models folder: " + ", ".join(missing) + " (see README.txt)")

# load the two models, the class names and the training results
with Quiet():
    hand_model = joblib.load(os.path.join(MODEL_DIR, "handcrafted_model.pkl"))
    cnn_model = keras.models.load_model(os.path.join(MODEL_DIR, "automated_model.keras"))
tf_lock = threading.Lock()  # one TensorFlow call at a time
pool = ThreadPoolExecutor(max_workers=4)

with open(os.path.join(MODEL_DIR, "class_names.json")) as f:
    class_names = json.load(f)
with open(os.path.join(MODEL_DIR, "comparison.json")) as f:
    comparison = json.load(f)

NOTES = {
    "Healthy Leaf": "A healthy leaf is expected to be evenly green, without dead spots or rot.",
    "Dried Leaf": "A dried leaf is expected to lose its green colour and look brown or yellow and dry.",
    "Bacterial Leaf Disease": "Bacterial leaf spot usually starts as small water-soaked specks, often with a yellow halo, "
                              "that can become angular, vein-limited brown spots.",
    "Fungal Brown Spot Disease": "Fungal spots such as anthracnose are usually brown to black, circular or irregular, "
                                 "and may have a diffuse yellow halo.",
}

# plots made in the notebook (shown only if the file is in the models folder)
PLOT_FILES = [
    ("Learning curves: Logistic Regression and Random Forest", "learning_curve_handcrafted.png"),
    ("Learning curves: Standard CNN and pretrained model", "learning_curve_cnn.png"),
    ("Confusion matrices of all four models (test set)", "confusion_matrices.png"),
]
plots = [(title, name) for title, name in PLOT_FILES if os.path.exists(os.path.join(MODEL_DIR, name))]


# the first call of every step is slow, so run one dummy image through all of them at start
noise = np.random.default_rng(0).integers(0, 255, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
with Quiet():
    hand_model.predict_proba(extract_features(noise).reshape(1, -1))
    cnn_model(noise[None].astype("float32"), training=False)
    gate.betel_score(noise)
    for warm in (lambda: heatmap(cnn_model, noise, 0, 1.0), lambda: affected_area(noise), lambda: feature_views(noise)):
        try:
            warm()
        except Exception:
            pass


def read_csv(name):
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def dataset_summary():
    # class table from labels_split.csv (and dataset_audit.csv if it is in the models folder)
    split_rows = read_csv("labels_split.csv")
    if not split_rows:
        return None
    count = Counter((r["label"], r["split"]) for r in split_rows)
    audit = {r["label"]: r for r in read_csv("dataset_audit.csv")}
    rows = []
    for name in class_names:
        info = audit.get(name, {})
        rows.append({
            "label": name,
            "original": info.get("images", "-"),
            "duplicates": info.get("duplicates", "-"),
            "share": info.get("share_%", "-"),
            "width": info.get("avg_width", "-"), "height": info.get("avg_height", "-"),
            "file_mb": info.get("avg_file_mb", "-"),
            "brightness": info.get("avg_brightness", "-"),
            "augmented": info.get("augmented_in_zip_not_used", "-"),
            "train": count[(name, "train")], "val": count[(name, "val")], "test": count[(name, "test")],
        })
    return {"rows": rows, "has_audit": bool(audit),
            **{k: sum(r[k] for r in rows) for k in ("train", "val", "test")}}


dataset = dataset_summary()


def make_preview(rgb, width=400):
    # small copy of the photo for the page (phone photos are many MB)
    width = min(width, rgb.shape[1])
    height = int(rgb.shape[0] * width / rgb.shape[1])
    small = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode()


def read_image(file_bytes):
    data = np.frombuffer(file_bytes, np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    big = max(bgr.shape[:2])
    if big > 1600:  # phone photos are huge; 1600 px is plenty and much faster
        scale = 1600 / big
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def format_result(probs, elapsed_ms):
    order = np.argsort(probs)[::-1]
    return {
        "label": class_names[order[0]],
        "confidence": round(float(probs[order[0]]) * 100, 2),
        "time_ms": round(elapsed_ms, 1),
        "scores": [(class_names[i], round(float(probs[i]) * 100, 2)) for i in order],
    }


def predict_handcrafted(img):
    start = time.perf_counter()
    probs = hand_model.predict_proba(extract_features(img).reshape(1, -1))[0]
    return format_result(probs, (time.perf_counter() - start) * 1000)


def predict_automated(img):
    start = time.perf_counter()
    with tf_lock:
        probs = cnn_model(img[None].astype("float32"), training=False).numpy()[0]
    return format_result(probs, (time.perf_counter() - start) * 1000)


@app.route("/plots/<name>")
def plot_file(name):
    if name not in [file for _, file in PLOT_FILES]:
        abort(404)
    return send_from_directory(MODEL_DIR, name)


SAMPLE_DIR = os.path.join(BASE_DIR, "static", "samples")


def sample_names():
    return sorted(n for n in os.listdir(SAMPLE_DIR) if n.startswith("sample_"))


def page(template="index.html", **extra):
    context = {"class_names": class_names, "comparison": comparison, "plots": plots, "dataset": dataset,
               "samples": [(n, os.path.splitext(n)[0].rsplit("_", 1)[0]) for n in sample_names()],
               "result": None, "error": None, "image": None}
    context.update(extra)
    return render_template(template, **context)


@app.route("/pipeline")
def pipeline():
    return page("pipeline.html")


@app.route("/performance")
def performance():
    used = {m["group"]: m for m in comparison["models"] if m.get("used_in_app")}
    return page("performance.html", used=list(used.values()))


@app.errorhandler(413)
def too_large(error):
    return page(error="The image is too large (maximum 25 MB)."), 413


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return page()

    sample = request.form.get("sample")
    if sample in sample_names():
        with open(os.path.join(SAMPLE_DIR, sample), "rb") as f:
            rgb = read_image(f.read())
    else:
        file = request.files.get("image")
        if file is None or file.filename == "":
            return page(error="Please choose an image first.")
        rgb = read_image(file.read())

    if rgb is None:
        return page(error="This file could not be read as an image.")

    img = preprocess(rgb)  # same preprocessing as training
    if gate.betel_score(rgb) < gate.THRESHOLD:
        return page(error="This does not look like a betel leaf photo. Please upload a clear photo of one betel leaf.",
                    image=make_preview(rgb))
    handcrafted = predict_handcrafted(img)  # fast, run one by one so the shown times are fair
    automated = predict_automated(img)

    def make_heat():
        with tf_lock:
            return heatmap(cnn_model, img, class_names.index(automated["label"]), automated["confidence"] / 100)

    # the slow extras run at the same time
    f_heat, f_area, f_feat = pool.submit(make_heat), pool.submit(affected_area, img), pool.submit(feature_views, img)
    heat, area, feats = f_heat.result(), f_area.result(), f_feat.result()

    result = {"handcrafted": handcrafted, "automated": automated,
              "agree": handcrafted["label"] == automated["label"]}
    result["heat"] = None if heat is None else make_preview(heat)
    result["notes"] = [(n, NOTES[n]) for n in dict.fromkeys([handcrafted["label"], automated["label"]]) if n in NOTES]
    result["unsure"] = not result["agree"] or min(handcrafted["confidence"], automated["confidence"]) < 60
    views = [("Input (224 × 224)", make_preview(img))]
    if result["heat"]:
        views.append(("Decision heatmap", result["heat"]))
    result["area"] = None
    if area:
        views.append(("Non-green region", make_preview(area[0])))
        result["area"] = area[1]
    views += [(title, make_preview(v)) for title, v in feats]
    result["views"] = views
    return page(result=result, image=make_preview(rgb))


if __name__ == "__main__":
    flask_cli.show_server_banner = lambda *args, **kwargs: None
    print("Ready. Open http://127.0.0.1:5000 in the browser (Ctrl + C to stop).")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
