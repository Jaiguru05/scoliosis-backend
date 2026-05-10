from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import torch
import cv2
import numpy as np
import os
import uuid
import sys

from PIL import Image

# ============================================================
# ADD YOLOv5 PATH
# ============================================================

sys.path.insert(0, './yolov5')

# ============================================================
# YOLOv5 IMPORTS
# ============================================================

from models.experimental import attempt_load
from utils.general import non_max_suppression

# ============================================================
# IMPORT ANGLENET
# ============================================================

from anglenet_models.anglenet import AngleNet, CBAM

# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI()

# ============================================================
# OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    "outputs",
    exist_ok=True
)

app.mount(
    "/outputs",
    StaticFiles(directory="outputs"),
    name="outputs"
)

# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"DEVICE: {device}")

# ============================================================
# LOAD ANGLENET
# ============================================================

print("Loading AngleNet...")

anglenet = AngleNet()

anglenet.load_state_dict(

    torch.load(
        "anglenet_weights.pth",
        map_location=device
    )
)

anglenet.to(device)

anglenet.eval()

print("✅ AngleNet Loaded")

# ============================================================
# LOAD YOLOv5
# ============================================================

print("Loading YOLOv5...")

yolo_model = attempt_load(
    "best.pt",
    device=device
)

yolo_model.eval()

print("✅ YOLOv5 Loaded")

# ============================================================
# CLASS LABELS
# ============================================================

classes = [

    "Healthy",

    "Mild",

    "Moderate",

    "Severe"
]

# ============================================================
# HOME ROUTE
# ============================================================

@app.get("/")
def home():

    return {

        "message": "Scoliosis AI Backend Running"
    }

# ============================================================
# PREDICT ROUTE
# ============================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:

        # ====================================================
        # READ IMAGE
        # ====================================================

        contents = await file.read()

        npimg = np.frombuffer(
            contents,
            np.uint8
        )

        image_bgr = cv2.imdecode(
            npimg,
            cv2.IMREAD_COLOR
        )

        if image_bgr is None:

            return JSONResponse({

                "success": False,

                "message": "Invalid image"
            })

        image_rgb = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2RGB
        )

        # ====================================================
        # YOLO PREPROCESS
        # ====================================================

        img = cv2.resize(
            image_rgb,
            (640, 640)
        )

        img = img.transpose((2, 0, 1))

        img = np.expand_dims(
            img,
            axis=0
        )

        img = torch.from_numpy(
            img
        ).float()

        img = img / 255.0

        img = img.to(device)

        # ====================================================
        # YOLO INFERENCE
        # ====================================================

        with torch.no_grad():

            pred = yolo_model(img)[0]

        pred = non_max_suppression(
            pred,
            0.25,
            0.45
        )

        detections = pred[0]

        # ====================================================
        # NO DETECTION
        # ====================================================

        if detections is None or len(detections) == 0:

            return JSONResponse({

                "success": False,

                "message": "No spine detected"
            })

        # ====================================================
        # FIRST DETECTION
        # ====================================================

        x1, y1, x2, y2, conf, cls = detections[0]

        x1 = int(x1.item())
        y1 = int(y1.item())
        x2 = int(x2.item())
        y2 = int(y2.item())

        confidence_yolo = float(conf.item())

        # ====================================================
        # ROI EXTRACTION
        # ====================================================

        roi = image_rgb[
            y1:y2,
            x1:x2
        ]

        if roi.size == 0:

            return JSONResponse({

                "success": False,

                "message": "Invalid ROI detected"
            })

        # ====================================================
        # PIL CONVERSION
        # ====================================================

        roi_pil = Image.fromarray(roi)

        # ====================================================
        # RGB -> RGBA
        # ====================================================

        roi_pil = roi_pil.convert("RGBA")

        # ====================================================
        # RESIZE
        # ====================================================

        roi_pil = roi_pil.resize(
            (320, 320)
        )

        # ====================================================
        # IMAGE -> NUMPY
        # ====================================================

        roi_np = np.array(
            roi_pil
        ).astype(np.float32) / 255.0

        # ====================================================
        # NUMPY -> TENSOR
        # ====================================================

        roi_tensor = torch.tensor(
            roi_np
        ).permute(2, 0, 1).unsqueeze(0)

        roi_tensor = roi_tensor.to(device)

        # ====================================================
        # ANGLENET PREDICTION
        # ====================================================

        with torch.no_grad():

            angle_out, severity_out = anglenet(
                roi_tensor
            )

        cobb_angle = angle_out.item()

        probabilities = torch.softmax(
            severity_out,
            dim=1
        )

        confidence = torch.max(
            probabilities
        ).item()

        severity_idx = torch.argmax(
            probabilities,
            dim=1
        ).item()

        severity = classes[severity_idx]

        # ====================================================
        # DRAW BOX
        # ====================================================

        cv2.rectangle(

            image_rgb,

            (x1, y1),

            (x2, y2),

            (0,255,0),

            4
        )

        # ====================================================
        # TEXT SETTINGS
        # ====================================================

        font = cv2.FONT_HERSHEY_SIMPLEX

        font_scale = 1

        thickness = 3

        severity_x = x1

        severity_y = max(
            50,
            y1 - 20
        )

        angle_x = x1

        angle_y = min(
            image_rgb.shape[0] - 30,
            y2 + 40
        )

        severity_text = f"Severity: {severity}"

        angle_text = f"Cobb Angle: {cobb_angle:.1f} deg"

        # ====================================================
        # BACKGROUND BOXES
        # ====================================================

        cv2.rectangle(

            image_rgb,

            (severity_x - 10, severity_y - 40),

            (severity_x + 420, severity_y + 10),

            (0,0,0),

            -1
        )

        cv2.rectangle(

            image_rgb,

            (angle_x - 10, angle_y - 40),

            (angle_x + 420, angle_y + 10),

            (0,0,0),

            -1
        )

        # ====================================================
        # DRAW TEXT
        # ====================================================

        cv2.putText(

            image_rgb,

            severity_text,

            (severity_x, severity_y),

            font,

            font_scale,

            (0,255,255),

            thickness
        )

        cv2.putText(

            image_rgb,

            angle_text,

            (angle_x, angle_y),

            font,

            font_scale,

            (255,255,0),

            thickness
        )

        # ====================================================
        # SAVE OUTPUT IMAGE
        # ====================================================

        output_filename = f"{uuid.uuid4()}.jpg"

        output_path = os.path.join(
            "outputs",
            output_filename
        )

        cv2.imwrite(

            output_path,

            cv2.cvtColor(
                image_rgb,
                cv2.COLOR_RGB2BGR
            )
        )

        # ====================================================
        # RETURN RESPONSE
        # ====================================================

        return {

            "success": True,

            "severity": severity,

            "cobb_angle": round(
                cobb_angle,
                2
            ),

            "confidence": round(
                confidence,
                4
            ),

            "yolo_confidence": round(
                confidence_yolo,
                4
            ),

            "output_image":
                f"/outputs/{output_filename}"
        }

    except Exception as e:

        return JSONResponse({

            "success": False,

            "error": str(e)
        })

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    import uvicorn

    port = int(
        os.environ.get("PORT", 8000)
    )

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port
    )