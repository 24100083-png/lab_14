"""
Lab 14 - Phân loại hình ảnh với MLP (Multi-Layer Perceptron)
=============================================================
Chạy:  python main.py
Mở:    http://localhost:5000

Yêu cầu: pip install flask numpy Pillow scikit-learn
"""

import os
import io
import json
import base64
import time

import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify

# ── Khởi tạo Flask ──────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB


# ════════════════════════════════════════════════════════════════════════════
#  MLP THUẦN NUMPY
# ════════════════════════════════════════════════════════════════════════════

class MLP:
    """
    Multi-Layer Perceptron từ đầu bằng NumPy.

    Kiến trúc: Input(3072) → Dense(512, ReLU) → Dropout(0.3)
                           → Dense(256, ReLU) → Dropout(0.3)
                           → Dense(128, ReLU)
                           → Dense(10, Softmax)

    Lưu ý: Mô hình này dùng trọng số ngẫu nhiên (chưa train).
    Để có kết quả thực tế, hãy tích hợp trọng số đã train
    (CIFAR-10 / ImageNet) hoặc dùng keras/pytorch.
    """

    CLASSES = [
        "máy bay", "ô tô", "chim", "mèo", "hươu nai",
        "chó",    "ếch", "ngựa", "tàu thuyền", "xe tải"
    ]

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        input_dim = 32 * 32 * 3     # 3 072

        # Khởi tạo trọng số He (phù hợp với ReLU)
        self.layers = [
            {
                "W": rng.standard_normal((input_dim, 512)) * np.sqrt(2 / input_dim),
                "b": np.zeros(512),
                "name": "hidden_1",
                "units": 512,
                "activation": "relu",
            },
            {
                "W": rng.standard_normal((512, 256)) * np.sqrt(2 / 512),
                "b": np.zeros(256),
                "name": "hidden_2",
                "units": 256,
                "activation": "relu",
            },
            {
                "W": rng.standard_normal((256, 128)) * np.sqrt(2 / 256),
                "b": np.zeros(128),
                "name": "hidden_3",
                "units": 128,
                "activation": "relu",
            },
            {
                "W": rng.standard_normal((128, 10)) * np.sqrt(2 / 128),
                "b": np.zeros(10),
                "name": "output",
                "units": 10,
                "activation": "softmax",
            },
        ]

    # ── Hàm kích hoạt ──────────────────────────────────────────────────────
    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    @staticmethod
    def softmax(z: np.ndarray) -> np.ndarray:
        shifted = z - np.max(z)          # tránh tràn số
        exp_z   = np.exp(shifted)
        return exp_z / np.sum(exp_z)

    # ── Forward pass ───────────────────────────────────────────────────────
    def forward(self, x: np.ndarray) -> dict:
        """
        Truyền vector x qua toàn bộ mạng.
        Trả về dict gồm xác suất, activation của từng lớp, và meta.
        """
        activations = {}
        a = x.copy()

        for layer in self.layers:
            z = a @ layer["W"] + layer["b"]   # z = W·x + b

            if layer["activation"] == "relu":
                a = self.relu(z)
            else:
                a = self.softmax(z)

            activations[layer["name"]] = {
                "pre_activation":  z,
                "post_activation": a,
                "units": layer["units"],
                "sparsity": float(np.mean(a == 0)) if layer["activation"] == "relu" else 0.0,
                "mean_act": float(np.mean(a)),
                "max_act":  float(np.max(a)),
            }

        probs    = activations["output"]["post_activation"]
        top5_idx = np.argsort(probs)[::-1][:5]

        return {
            "probabilities": probs,
            "top5": [
                {"label": self.CLASSES[i], "confidence": float(probs[i])}
                for i in top5_idx
            ],
            "top_label":      self.CLASSES[top5_idx[0]],
            "top_confidence": float(probs[top5_idx[0]]),
            "activations":    activations,
        }


# ── Tạo model toàn cục ──────────────────────────────────────────────────────
mlp = MLP(seed=42)


# ════════════════════════════════════════════════════════════════════════════
#  TIỀN XỬ LÝ ẢNH
# ════════════════════════════════════════════════════════════════════════════

def preprocess_image(img_bytes: bytes) -> tuple[np.ndarray, dict]:
    """
    Đọc ảnh → resize 32×32 → chuẩn hóa → flatten → vector 3072 chiều.
    Trả về (vector, metadata).
    """
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    original_size = img.size

    img_resized = img.resize((32, 32), Image.LANCZOS)
    arr = np.array(img_resized, dtype=np.float32) / 255.0   # [0, 1]

    # Thống kê màu sắc (dùng để hiển thị đặc trưng)
    r_mean, g_mean, b_mean = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
    brightness = arr.mean()
    contrast   = arr.std()

    # Phát hiện cạnh đơn giản (Sobel-like bằng numpy)
    gray   = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx     = np.abs(np.diff(gray, axis=1)).mean()
    gy     = np.abs(np.diff(gray, axis=0)).mean()
    edge   = float((gx + gy) / 2)

    vector = arr.flatten()    # (3072,)

    meta = {
        "original_size":    f"{original_size[0]}×{original_size[1]}",
        "resized":          "32×32",
        "vector_dim":       int(vector.shape[0]),
        "brightness":       round(float(brightness), 3),
        "contrast":         round(float(contrast), 3),
        "edge_intensity":   round(edge, 4),
        "dominant_channel": ["Đỏ (R)", "Lục (G)", "Lam (B)"][
                                np.argmax([r_mean, g_mean, b_mean])],
        "rgb_mean":         [round(r_mean, 3), round(g_mean, 3), round(b_mean, 3)],
    }

    return vector, meta


def extract_visual_features(meta: dict) -> list[str]:
    """Tạo danh sách đặc trưng dễ đọc từ metadata."""
    feats = []

    b = meta["brightness"]
    if b > 0.6:
        feats.append("Ảnh sáng")
    elif b < 0.35:
        feats.append("Ảnh tối")
    else:
        feats.append("Độ sáng trung bình")

    e = meta["edge_intensity"]
    if e > 0.08:
        feats.append("Nhiều cạnh / chi tiết")
    elif e > 0.04:
        feats.append("Cạnh vừa phải")
    else:
        feats.append("Ít cạnh, mềm mịn")

    feats.append(f"Kênh màu chủ: {meta['dominant_channel']}")

    c = meta["contrast"]
    if c > 0.2:
        feats.append("Tương phản cao")
    else:
        feats.append("Tương phản thấp")

    return feats


def describe_layer(name: str, act_info: dict) -> str:
    """Tạo mô tả ngắn gọn về trạng thái kích hoạt của một lớp."""
    sparsity = act_info["sparsity"]
    mean_act = act_info["mean_act"]

    if name == "hidden_1":
        desc = (
            f"{act_info['units']} nơ-ron phát hiện đặc trưng pixel thô. "
            f"Độ thưa (sparsity): {sparsity:.1%} — {sparsity:.1%} nơ-ron bị triệt tiêu bởi ReLU."
        )
    elif name == "hidden_2":
        desc = (
            f"{act_info['units']} nơ-ron học biểu diễn trừu tượng hơn. "
            f"Kích hoạt trung bình: {mean_act:.4f}."
        )
    elif name == "hidden_3":
        desc = (
            f"{act_info['units']} nơ-ron tinh chỉnh đặc trưng cấp cao. "
            f"Kích hoạt mạnh nhất: {act_info['max_act']:.4f}."
        )
    else:
        desc = f"Softmax tạo phân phối xác suất trên {act_info['units']} lớp."
    return desc


# ════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/classify", methods=["POST"])
def classify():
    """
    POST /api/classify
    Body: multipart/form-data với trường 'image' (file ảnh).
    Trả về JSON chứa kết quả phân loại đầy đủ.
    """
    if "image" not in request.files:
        return jsonify({"error": "Không có file ảnh trong request."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Tên file trống."}), 400

    # Đọc bytes
    img_bytes = file.read()

    try:
        t_start = time.perf_counter()

        # Tiền xử lý
        vector, meta = preprocess_image(img_bytes)

        # Forward pass qua MLP
        result = mlp.forward(vector)

        t_elapsed = time.perf_counter() - t_start

        # Tạo đặc trưng & mô tả lớp
        features      = extract_visual_features(meta)
        layer_descriptions = {
            name: describe_layer(name, info)
            for name, info in result["activations"].items()
            if name != "output"
        }

        # Tạo thumbnail base64 để preview
        img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_pil.thumbnail((200, 200))
        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=85)
        thumb_b64 = base64.b64encode(buf.getvalue()).decode()

        response = {
            "success":          True,
            "top_label":        result["top_label"],
            "top_confidence":   round(result["top_confidence"] * 100, 1),
            "predictions":      [
                {"label": p["label"], "confidence": round(p["confidence"] * 100, 1)}
                for p in result["top5"]
            ],
            "features":         features,
            "layer_descriptions": layer_descriptions,
            "preprocessing":    meta,
            "inference_ms":     round(t_elapsed * 1000, 2),
            "thumbnail":        f"data:image/jpeg;base64,{thumb_b64}",
            "model_info": {
                "architecture":  "MLP (NumPy thuần)",
                "layers":        "3072 → 512 → 256 → 128 → 10",
                "activation":    "ReLU + Softmax",
                "total_params":  3_072 * 512 + 512 + 512 * 256 + 256 + 256 * 128 + 128 + 128 * 10 + 10,
            },
        }
        return jsonify(response)

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/model-info")
def model_info():
    """Trả về thông tin kiến trúc mô hình."""
    info = []
    for layer in mlp.layers:
        info.append({
            "name":       layer["name"],
            "units":      layer["units"],
            "activation": layer["activation"],
            "params":     int(layer["W"].size + layer["b"].size),
        })
    total = sum(l["params"] for l in info)
    return jsonify({"layers": info, "total_params": total, "classes": mlp.CLASSES})


# ════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Lab 14 — Phân loại hình ảnh với MLP")
    print("  Mở trình duyệt: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)
