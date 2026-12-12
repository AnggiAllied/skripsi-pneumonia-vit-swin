from flask import Flask, render_template, request
from PIL import Image
import torch
import os
import numpy as np
from werkzeug.utils import secure_filename

# ======================
# LOCAL IMPORT
# ======================
from utils.pre_processing import preprocess_image
from model.swin_model import load_swin_model
from utils.gradcam_swin import generate_gradcam_swin, overlay_gradcam

app = Flask(__name__)

# ======================
# CONFIG
# ======================
UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

MODEL_PATH = "model/swin_finetune.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🔥 12 LABEL SESUAI MODEL
LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax"
]

THRESHOLD = 0.30  # 30%

# ======================
# LOAD MODEL (ONCE)
# ======================
model = load_swin_model(MODEL_PATH, DEVICE)
model.eval()

# ======================
# HELPER
# ======================
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ======================
# ROUTES
# ======================
@app.route("/", methods=["GET", "POST"])
def index():
    predictions = None
    image_url = None
    gradcam_url = None
    top_label_name = None
    top_label_score = None
    top5_labels = None
    top5_scores = None

    if request.method == "POST":
        file = request.files.get("image")

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)

            # Save image
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(image_path)

            # Preprocess
            image = Image.open(image_path).convert("RGB")
            input_tensor = preprocess_image(image).to(DEVICE)

            # ======================
            # INFERENCE
            # ======================
            with torch.no_grad():
                outputs = model(input_tensor)
                logits = outputs.logits
                probs = torch.sigmoid(logits).cpu().numpy()[0]

            # ======================
            # FORMAT FULL PREDICTION
            # ======================
            predictions = {
                LABELS[i]: round(float(probs[i]) * 100, 2)
                for i in range(len(LABELS))
            }

            # ======================
            # TOP-5 PREDICTION
            # ======================
            top5_indices = np.argsort(probs)[-5:][::-1]
            top5_labels = [LABELS[i] for i in top5_indices]
            top5_scores = [round(float(probs[i]) * 100, 2) for i in top5_indices]

            image_url = image_path

            # ======================
            # GRADCAM (ONLY IF DETECTED)
            # ======================
            detected_indices = np.where(probs >= THRESHOLD)[0]

            if len(detected_indices) > 0:
                # Ambil label dengan skor tertinggi dari yang terdeteksi
                top_class = detected_indices[np.argmax(probs[detected_indices])]

                top_label_name = LABELS[top_class]
                top_label_score = round(float(probs[top_class]) * 100, 2)

                cam = generate_gradcam_swin(
                    model,
                    input_tensor,
                    top_class,
                    DEVICE
                )

                gradcam_filename = "gradcam_" + filename
                gradcam_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    gradcam_filename
                )

                overlay_gradcam(image_path, cam, gradcam_path)

                gradcam_url = gradcam_path
            else:
                gradcam_url = None
                top_label_name = None
                top_label_score = None

    return render_template(
        "index.html",
        predictions=predictions,
        image_url=image_url,
        gradcam_url=gradcam_url,
        top_label_name=top_label_name,
        top_label_score=top_label_score,
        top5_labels=top5_labels,
        top5_scores=top5_scores
    )

# ======================
# RUN
# ======================
if __name__ == "__main__":
    app.run(debug=False)