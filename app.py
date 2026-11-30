from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, Response
from PIL import Image, ImageOps

try:  # light runtime (recommended)
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # fallback if full TensorFlow is installed
    from tensorflow.lite.python.interpreter import Interpreter

HERE = Path(__file__).parent
MODEL_PATH = HERE / "skin_cancer_model_quant.tflite"
CLASS_NAMES = [
    "Acne and Rosacea Photos",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
    "Light Diseases and Disorders of Pigmentation",
    "Tinea Ringworm Candidiasis and other Fungal Infections",
    "Warts Molluscum and other Viral Infections",
]

# Vercel looks for a top-level variable called `app`
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # Vercel body limit is ~4.5 MB

_interpreter = None


def get_interpreter():
    """Load the model once per warm serverless instance."""
    global _interpreter
    if _interpreter is None:
        it = Interpreter(model_path=str(MODEL_PATH))
        it.allocate_tensors()
        _interpreter = it
    return _interpreter


def predict(img: Image.Image) -> np.ndarray:
    it = get_interpreter()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    h, w = int(inp["shape"][1]), int(inp["shape"][2])
    img = ImageOps.exif_transpose(img).convert("RGB").resize((w, h))
    x = np.expand_dims(np.asarray(img, dtype=np.float32), 0)  # raw 0-255, model normalises itself
    if inp["dtype"] != np.float32:  # quantised-input safety
        scale, zero = inp["quantization"]
        x = (x / scale + zero).astype(inp["dtype"])
    it.set_tensor(inp["index"], x)
    it.invoke()
    p = it.get_tensor(out["index"])[0].astype(np.float32)
    if out["dtype"] != np.float32:
        scale, zero = out["quantization"]
        p = (p - zero) * scale
    return p / p.sum()


@app.get("/")
def index():
    html = (HERE / "index.html").read_text(encoding="utf-8")
    return Response(html, mimetype="text/html")


@app.get("/api/info")
def info():
    it = get_interpreter()
    shape = it.get_input_details()[0]["shape"]
    return jsonify(classes=CLASS_NAMES, input_size=[int(shape[1]), int(shape[2])])


@app.post("/api/predict")
def api_predict():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image uploaded"), 400
    try:
        probs = predict(Image.open(f.stream))
    except Exception as e:
        return jsonify(error=f"Could not process image: {e}"), 400
    order = np.argsort(probs)[::-1]
    return jsonify(
        best=CLASS_NAMES[int(order[0])],
        best_index=int(order[0]),
        confidence=round(float(probs[order[0]]) * 100, 2),
        probs=[round(float(p) * 100, 2) for p in probs],  # in CLASS_NAMES order
        probabilities=[
            {"label": CLASS_NAMES[int(i)], "percent": round(float(probs[i]) * 100, 2)}
            for i in order
        ],
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image too large (max ~4 MB)"), 413


if __name__ == "__main__":
    app.run(debug=True, port=5000)
