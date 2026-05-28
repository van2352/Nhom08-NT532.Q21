# ======================================================
# yolo_service.py
# ======================================================

from ultralytics import YOLO
import os

# ======================================================
# GLOBAL MODEL — lazy load lần đầu
# ======================================================

_model = None

MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "best.pt"
)


def _get_model() -> YOLO:
    global _model
    if _model is None:
        print("[YOLO] Loading model...")
        _model = YOLO(MODEL_PATH)
        print(f"[YOLO] Classes: {_model.names}")
        print("[YOLO] Ready")
    return _model

# ======================================================
# DETECT AMBULANCE
# Trả về (detected: bool, max_confidence: float)
# ======================================================

def detect_ambulance(image_path: str) -> tuple[bool, float]:
    """
    Chạy YOLO trên một ảnh JPEG.
    Trả về (True, confidence) nếu thấy 'ambulance',
    (False, 0.0) nếu không.
    """
    model = _get_model()

    try:
        results = model(image_path, verbose=False)
    except Exception as e:
        print(f"[YOLO] Inference error: {e}")
        return False, 0.0

    detected      = False
    max_confidence = 0.0

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            confidence = float(box.conf[0])
            class_id   = int(box.cls[0])
            class_name = model.names[class_id]

            print(f"[YOLO] Detected: {class_name} ({confidence:.3f})")

            if class_name.lower() == "ambulance":
                detected = True
                if confidence > max_confidence:
                    max_confidence = confidence

    return detected, max_confidence
