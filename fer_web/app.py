"""
Web App Pengenalan Emosi Wajah + Explainable AI (Grad-CAM)
Model: ResNet50V2 hasil training di Colab (fer2013_emotion.keras)
Jalankan: python app.py  ->  buka http://127.0.0.1:5000
"""
import os, base64
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.applications.resnet_v2 import preprocess_input
from flask import Flask, request, jsonify, render_template

# ---------- Konfigurasi (harus sama dengan notebook) ----------
MODEL_PATH = os.environ.get("MODEL_PATH", "fer2013_emotion.keras")
IMG_SIZE = 128
LAST_CONV = "post_relu"          # ResNet50V2. Jika pakai MobileNetV2 ganti ke "out_relu"
CLASS_NAMES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]
MAX_FACES = 5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # maks 10 MB

# ---------- Load model sekali saat server start ----------
model = tf.keras.models.load_model(MODEL_PATH)
grad_model = Model(model.inputs, [model.get_layer(LAST_CONV).output, model.output])
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
print("Model dimuat:", MODEL_PATH)


def gradcam(img_rgb):
    """Sama seperti fungsi gradcam() di notebook."""
    arr = preprocess_input(np.expand_dims(img_rgb.astype("float32"), 0))
    arr = tf.convert_to_tensor(arr)
    with tf.GradientTape() as tape:
        conv, preds = grad_model(arr)
        class_idx = int(tf.argmax(preds[0]))
        loss = preds[:, class_idx]
    grads = tape.gradient(loss, conv)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.squeeze(conv[0] @ pooled[..., tf.newaxis])
    heat = tf.maximum(heat, 0) / (tf.reduce_max(heat) + 1e-8)
    return heat.numpy(), preds.numpy()[0], class_idx


def to_b64(img_bgr, quality=90):
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify(error="Tidak ada gambar yang dikirim."), 400

    data = np.frombuffer(request.files["image"].read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="File bukan gambar yang valid."), 400

    # perkecil jika terlalu besar
    h0, w0 = bgr.shape[:2]
    if max(h0, w0) > 1280:
        s = 1280 / max(h0, w0)
        bgr = cv2.resize(bgr, (int(w0 * s), int(h0 * s)))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    face_found = len(faces) > 0
    if not face_found:   # fallback seperti di notebook: pakai seluruh gambar
        faces = [(0, 0, bgr.shape[1], bgr.shape[0])]
    # ambil wajah terbesar dulu
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:MAX_FACES]

    annotated = bgr.copy()
    results = []
    for (x, y, w, h) in faces:
        # Samakan dengan data training: FER2013 = grayscale 48x48, lalu di-resize ke 128
        # dan diduplikasi jadi 3 channel. Foto berwarna langsung ke model bikin prediksi meleset.
        face_gray = gray[y:y + h, x:x + w]
        face_gray = cv2.resize(face_gray, (48, 48), interpolation=cv2.INTER_AREA)
        face_gray = cv2.resize(face_gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        face_rgb = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2RGB)
        heat, probs, idx = gradcam(face_rgb)

        heat = cv2.resize(heat, (IMG_SIZE, IMG_SIZE))
        heat_color = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
        heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(face_rgb, 0.6, heat_color, 0.4, 0)

        label = f"{CLASS_NAMES[idx]} {probs[idx] * 100:.0f}%"
        cv2.rectangle(annotated, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
        cv2.putText(annotated, label, (int(x), max(int(y) - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        results.append({
            "emotion": CLASS_NAMES[idx],
            "confidence": float(probs[idx]),
            "probabilities": {c: float(p) for c, p in zip(CLASS_NAMES, probs)},
            "face": to_b64(cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)),
            "heatmap": to_b64(cv2.cvtColor(heat_color, cv2.COLOR_RGB2BGR)),
            "gradcam": to_b64(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)),
        })

    return jsonify(face_detected=face_found, annotated=to_b64(annotated), results=results)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
