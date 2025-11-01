from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIG = {
    "EDSR": {
        2: "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x2.pb",
        3: "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x3.pb",
        4: "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x4.pb",
    },
    "ESPCN": {
        2: "https://github.com/Saafke/ESPCN_Tensorflow/raw/master/models/ESPCN_x2.pb",
        3: "https://github.com/Saafke/ESPCN_Tensorflow/raw/master/models/ESPCN_x3.pb",
        4: "https://github.com/Saafke/ESPCN_Tensorflow/raw/master/models/ESPCN_x4.pb",
    },
    "LapSRN": {
        8: "https://github.com/fannymonori/TF-LapSRN/raw/master/export/LapSRN_x8.pb",
    },
}

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff", "tif"}


app = Flask(__name__)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


def ensure_model(model_name: str, scale: int) -> Path:
    model_urls = MODEL_CONFIG.get(model_name)
    if not model_urls:
        raise ValueError(f"Modelo no soportado: {model_name}")

    valid_scales = sorted(model_urls.keys())
    if scale not in model_urls:
        scale = min(valid_scales, key=lambda s: abs(s - scale))

    model_path = MODELS_DIR / f"{model_name}_x{scale}.pb"
    if model_path.exists():
        return model_path

    url = model_urls[scale]
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"No se pudo descargar el modelo: {exc}") from exc

    with open(model_path, "wb") as f:
        f.write(response.content)

    return model_path


def load_image(file_storage) -> np.ndarray:
    file_bytes = np.frombuffer(file_storage.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("No se pudo leer la imagen enviada")
    return image


def apply_unsharp_mask(image: np.ndarray, amount: float) -> np.ndarray:
    amount = clamp(amount, 0.0, 3.0)
    if amount <= 0.0:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return sharpened


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upscale", methods=["POST"])
def upscale_image():
    if "image" not in request.files:
        return jsonify({"ok": False, "error": "Falta imagen"}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"ok": False, "error": "Formato no soportado"}), 400

    model_name = request.form.get("model", "EDSR")
    try:
        requested_scale = int(request.form.get("scale", 2))
    except (TypeError, ValueError):
        requested_scale = 2

    try:
        sharpen = float(request.form.get("sharpen", 0.0))
    except (TypeError, ValueError):
        sharpen = 0.0

    try:
        quality = int(request.form.get("quality", 95))
    except (TypeError, ValueError):
        quality = 95

    try:
        model_path = ensure_model(model_name, requested_scale)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(exc)}), 500

    actual_scale = int(model_path.stem.split("_x")[-1])

    try:
        image = load_image(file)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(exc)}), 400

    try:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(model_path))
        sr.setModel(model_name.lower(), actual_scale)
        upscaled = sr.upsample(image)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"Error al escalar: {exc}"}), 500

    if sharpen > 0:
        upscaled = apply_unsharp_mask(upscaled, sharpen)

    quality = clamp(quality, 60, 100)
    save_quality = clamp(quality, 95, 98)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outfile_name = f"panda_upscaled_{timestamp}.jpg"
    outfile_path = OUTPUTS_DIR / outfile_name

    success = cv2.imwrite(
        str(outfile_path),
        upscaled,
        [cv2.IMWRITE_JPEG_QUALITY, int(save_quality)],
    )
    if not success:
        return jsonify({"ok": False, "error": "No se pudo guardar la imagen"}), 500

    height, width = upscaled.shape[:2]
    return jsonify(
        {
            "ok": True,
            "outfile": f"outputs/{outfile_name}",
            "width": int(width),
            "height": int(height),
            "scale_used": actual_scale,
            "quality": int(save_quality),
        }
    )


@app.route("/api/list_outputs", methods=["GET"])
def list_outputs():
    files = []
    for path in OUTPUTS_DIR.glob("*.jpg"):
        stat = path.stat()
        files.append(
            {
                "name": path.name,
                "url": url_for("serve_output", filename=path.name),
                "mtime": stat.st_mtime,
            }
        )

    files.sort(key=lambda item: item["mtime"], reverse=True)
    for item in files:
        item.pop("mtime", None)
    return jsonify({"ok": True, "files": files})


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    safe_name = secure_filename(filename)
    return send_from_directory(OUTPUTS_DIR, safe_name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=True)
