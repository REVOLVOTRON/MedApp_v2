import os
import tempfile
import base64

import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
import requests

from config import DEVICE
from model import load_model
from utils import load_image_array, prepare_tensor, extract_keypoints, allowed_file
from diagnostics import HipDiagnostics
from visualization import draw_overlay
from releasemk3.api import api_key

# =========================
# FLASK
# =========================
app = Flask(__name__)
CORS(app)
model = load_model()
OPENROUTER_API_KEY = api_key

@app.route("/predict", methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({"error":"No file"}),400
    file = request.files['file']
    if file.filename=='':
        return jsonify({"error":"Empty file"}),400
    if not allowed_file(file.filename):
        return jsonify({"error":"Unsupported file type"}),400

    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp_file:
        file.save(tmp_file.name)
        tmp_path = tmp_file.name

    try:
        img = load_image_array(tmp_path)
        tensor = prepare_tensor(img)
        with torch.no_grad():
            heatmaps = model(tensor)[0].cpu().numpy()
        kps = extract_keypoints(heatmaps, img.shape)
        diagnostics = HipDiagnostics().analyze(kps)
        vis_base64 = draw_overlay(img, kps, diagnostics)

        return jsonify({
            "keypoints": kps.tolist(),
            "diagnostics": diagnostics,
            "visualization": f"data:image/png;base64,{vis_base64}",
            "status":"success"
        })
    finally:
        os.remove(tmp_path)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_text = data.get("text")
    image_b64 = data.get("image")

    if not user_text:
        return jsonify({"error": "Нет текста"}), 400

    content = [{"type": "text", "text": user_text}]
    if image_b64:
        content.append({"type": "image_url", "image_url":{"url": f"data:image/png;base64,{image_b64}"}})

    payload = {
        "model": "openrouter/healer-alpha",
        "messages": [{"role": "user", "content": content}]
    }

    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"}

    try:
        resp = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        text_reply = data["choices"][0]["message"]["content"][0]["text"]
        return jsonify({"reply": text_reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health")
def health():
    return jsonify({"status":"ok","device":str(DEVICE)})

if __name__=="__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)