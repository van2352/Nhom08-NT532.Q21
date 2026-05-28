# ======================================================
# NT532 — app.py
# FastAPI server chạy trên EC2
#
# ENDPOINTS:
#   POST /upload        ← ESP32 gửi ảnh thường (1s/lần)
#   POST /audio         ← ESP32 gửi file WAV ngay khi YOLO thấy candidate
#   GET  /status        ← Dashboard đọc trạng thái
#   GET  /events        ← Dashboard đọc lịch sử
#   POST /override      ← Admin force green thủ công
#
# LUỒNG:
#   /upload → YOLO → candidate?
#       YES → trả "audio_capture" → ESP32 ghi âm ngay → /audio
#             /audio → YAMNet → final_detect?
#                 YES → MQTT force_green → ESP8266 đổi đèn
#                 NO  → về IDLE
#       NO  → trả "normal_cycle"
# ======================================================

import os
import uuid
import shutil
import tempfile
import logging
from datetime import datetime
from typing import List, Optional
from contextlib import asynccontextmanager

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import yolo_service
import audio_service
import mqtt_service
import state_manager

# ======================================================
# LOGGING
# ======================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ======================================================
# CONFIG
# ======================================================

API_KEY = os.getenv("API_KEY", "nhom08")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET = os.getenv("S3_BUCKET", "nt532-nhom08-captures")
PRESIGNED_EXPIRES = int(os.getenv("PRESIGNED_EXPIRES", str(7 * 24 * 3600)))

# ======================================================
# S3 CLIENT
# ======================================================

s3 = boto3.client("s3", region_name=AWS_REGION)

def make_presigned_url(object_key: Optional[str]) -> Optional[str]:
    if not object_key:
        return None
    try:
        return s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": S3_BUCKET, "Key": object_key},
            ExpiresIn=PRESIGNED_EXPIRES,
        )
    except Exception as e:
        log.error(f"[S3] generate_presigned_url error: {e}")
        return None

def upload_to_s3(local_path: str, object_key: str, content_type: str) -> Optional[str]:
    try:
        s3.upload_file(
            local_path,
            S3_BUCKET,
            object_key,
            ExtraArgs={"ContentType": content_type},
        )
        return make_presigned_url(object_key)
    except (BotoCoreError, ClientError) as e:
        log.error(f"[S3] upload error: {e}")
        return None
    except Exception as e:
        log.error(f"[S3] upload unexpected error: {e}")
        return None

# ======================================================
# IN-MEMORY STORAGE
# ======================================================

event_log: List[dict] = []
MAX_EVENTS = 50

last_candidate_image_key: Optional[str] = None
last_candidate_confidence: float = 0.0
audio_processing: bool = False

# ======================================================
# FASTAPI APP
# ======================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        audio_service._load_model()
        log.info("[Startup] YAMNet preloaded")
    except Exception as e:
        log.error(f"[Startup] Failed to preload YAMNet: {e}")
    yield
    log.info("[Shutdown] App stopped")

app = FastAPI(title="NT532 Traffic AI", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================================
# HELPERS
# ======================================================

def check_api_key(x_api_key: str = Header(default=None)):
    if x_api_key and x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")

def save_temp(upload: UploadFile, suffix: str) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    shutil.copyfileobj(upload.file, tmp)
    tmp.close()
    return tmp.name

def safe_remove(path: Optional[str]):
    if not path:
        return
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception as e:
        log.warning(f"[CLEANUP] remove failed: {e}")

def build_object_key(prefix: str, suffix: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}/{ts}_{uuid.uuid4().hex}{suffix}"

def add_event(data: dict):
    data["time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    event_log.insert(0, data)
    if len(event_log) > MAX_EVENTS:
        event_log.pop()

def event_public_view(event: dict) -> dict:
    e = dict(event)

    image_key = e.get("image_key")
    audio_key = e.get("audio_key")

    if image_key and not e.get("image_url"):
        e["image_url"] = make_presigned_url(image_key)

    if audio_key and not e.get("audio_url"):
        e["audio_url"] = make_presigned_url(audio_key)

    return e

# ======================================================
# HOME
# ======================================================

@app.get("/")
def home():
    return {
        "server": "online",
        "service": "NT532 Traffic AI",
        "status": "/status",
        "events": "/events"
    }

# ======================================================
# POST /upload
# ESP32 gửi ảnh thường mỗi 1 giây
# ======================================================

@app.post("/upload")
async def upload_frame(
    image: UploadFile = File(...),
    x_api_key: str = Header(default=None)
):
    global last_candidate_image_key, last_candidate_confidence

    check_api_key(x_api_key)

    state_manager.update_state()
    current = state_manager.get_state()
    log.info(f"[/upload] state={current}")

    if current in (
        state_manager.VERIFYING,
        state_manager.CONFIRMED,
        state_manager.COOLDOWN,
    ):
        return JSONResponse({
            "action": "wait",
            "ambulance_detected": False,
            "state": current,
        })

    img_path = save_temp(image, ".jpg")
    image_key = build_object_key("frames", ".jpg")
    image_url = upload_to_s3(img_path, image_key, "image/jpeg")

    try:
        detected, confidence = yolo_service.detect_ambulance(img_path)
    except Exception as e:
        log.error(f"[/upload] YOLO error: {e}")
        safe_remove(img_path)
        return JSONResponse({
            "action": "normal_cycle",
            "error": str(e),
            "image_url": image_url,
        })

    safe_remove(img_path)

    log.info(f"[/upload] detected={detected} conf={confidence:.3f}")

    if not detected:
        add_event({
            "ambulance_detected": False,
            "detected_classes": "",
            "confidence": 0.0,
            "action": "normal_cycle",
            "mqtt_sent": False,
            "camera_command_sent": False,
            "traffic_command_sent": False,
            "final_detect": False,
            "siren_detected": False,
            "siren_score": 0.0,
            "image_key": image_key,
            "audio_key": None,
        })
        return JSONResponse({
            "action": "normal_cycle",
            "ambulance_detected": False,
            "image_url": image_url,
        })

    if not state_manager.can_start_verify():
        return JSONResponse({
            "action": "wait",
            "ambulance_detected": True,
            "state": state_manager.get_state(),
            "image_url": image_url,
        })

    state_manager.start_verify()
    last_candidate_image_key = image_key
    last_candidate_confidence = float(confidence)

    log.info("[/upload] CANDIDATE → gửi lệnh audio_capture")

    return JSONResponse({
        "action": "audio_capture",
        "ambulance_detected": True,
        "confidence": round(confidence, 3),
        "image_url": image_url,
    })

# ======================================================
# POST /audio
# ESP32 ghi âm ngay khi YOLO thấy candidate
# ======================================================

@app.post("/audio")
async def receive_audio(
    audio: UploadFile = File(...),
    x_api_key: str = Header(default=None)
):
    global last_candidate_image_key, last_candidate_confidence, audio_processing

    check_api_key(x_api_key)

    current = state_manager.get_state()
    if current != state_manager.VERIFYING:
        log.warning(f"[/audio] state={current} — bỏ qua")
        return JSONResponse({
            "final_detect": False,
            "action": "ignored",
            "reason": f"state={current}",
        })

    audio_processing = True
    wav_path = save_temp(audio, ".wav")
    audio_key = build_object_key("audio", ".wav")
    audio_url = upload_to_s3(wav_path, audio_key, "audio/wav")

    log.info(f"[/audio] Nhận file: {wav_path}")

    siren_detected = False
    siren_score = 0.0
    audio_error = None

    try:
        siren_result = audio_service.detect_siren(wav_path)
        siren_detected = siren_result.get("siren_detected", False)
        siren_score = siren_result.get("siren_score", 0.0)

        log.info(
            f"[/audio] siren_detected={siren_detected} "
            f"score={siren_score:.4f}"
        )
        log.info(f"[/audio] top_preds={siren_result.get('top_predictions', [])}")
        audio_error = siren_result.get("error")

    except Exception as e:
        log.error(f"[/audio] YAMNet error: {e}")
        audio_error = str(e)

    finally:
        safe_remove(wav_path)
        audio_processing = False

    final_detect = bool(siren_detected)

    log.info(f"[/audio] final_detect={final_detect}")

    representative_image_key = last_candidate_image_key
    representative_image_url = make_presigned_url(representative_image_key)

    if final_detect:
        state_manager.confirm_emergency()
        mqtt_ok = mqtt_service.publish_force_green()

        log.info(f"[/audio] >>> EMERGENCY CONFIRMED — MQTT force_green sent={mqtt_ok}")

        add_event({
            "ambulance_detected": True,
            "detected_classes": "ambulance + siren",
            "confidence": last_candidate_confidence,
            "action": "force_green",
            "mqtt_sent": mqtt_ok,
            "camera_command_sent": False,
            "traffic_command_sent": True,
            "final_detect": True,
            "siren_detected": True,
            "siren_score": round(siren_score, 4),
            "image_key": representative_image_key,
            "audio_key": audio_key,
            "audio_error": audio_error,
        })

        last_candidate_image_key = None
        last_candidate_confidence = 0.0

        return JSONResponse({
            "final_detect": True,
            "action": "force_green",
            "mqtt_sent": mqtt_ok,
            "siren_score": round(siren_score, 4),
            "image_url": representative_image_url,
            "audio_url": audio_url,
        })

    state_manager.reject_emergency()

    log.info("[/audio] >>> REJECTED — không đủ điều kiện")

    add_event({
        "ambulance_detected": False,
        "detected_classes": "ambulance (no siren)",
        "confidence": last_candidate_confidence,
        "action": "rejected",
        "mqtt_sent": False,
        "camera_command_sent": False,
        "traffic_command_sent": False,
        "final_detect": False,
        "siren_detected": False,
        "siren_score": round(siren_score, 4),
        "image_key": representative_image_key,
        "audio_key": audio_key,
        "audio_error": audio_error,
    })

    last_candidate_image_key = None
    last_candidate_confidence = 0.0

    return JSONResponse({
        "final_detect": False,
        "action": "normal_cycle",
        "siren_score": round(siren_score, 4),
        "image_url": representative_image_url,
        "audio_url": audio_url,
    })

# ======================================================
# GET /status
# Dashboard đọc trạng thái hiện tại
# ======================================================

@app.get("/status")
async def get_status(x_api_key: str = Header(default=None)):
    check_api_key(x_api_key)

    current = state_manager.get_state()
    state_manager.update_state()

    return JSONResponse({
        "server": "online",
        "state": current,
        "traffic_light_action": (
            "force_green"
            if current == state_manager.CONFIRMED
            else "normal_cycle"
        ),
        "lane": "A",
        "last_ambulance_detected": current in (
            state_manager.CONFIRMED,
            state_manager.VERIFYING,
        ),
        "audio_processing": audio_processing,
    })

# ======================================================
# GET /events
# Dashboard đọc lịch sử detection
# ======================================================

@app.get("/events")
async def get_events(x_api_key: str = Header(default=None)):
    check_api_key(x_api_key)

    return JSONResponse({
        "events": [event_public_view(e) for e in event_log]
    })

# ======================================================
# POST /override
# Admin force green thủ công từ dashboard
# ======================================================

@app.post("/override")
async def manual_override(x_api_key: str = Header(default=None)):
    check_api_key(x_api_key)

    mqtt_ok = mqtt_service.publish_force_green()
    state_manager.confirm_emergency()

    log.info(f"[/override] Manual force_green sent={mqtt_ok}")

    add_event({
        "ambulance_detected": True,
        "detected_classes": "MANUAL OVERRIDE",
        "confidence": 1.0,
        "action": "force_green (manual)",
        "mqtt_sent": mqtt_ok,
        "camera_command_sent": False,
        "traffic_command_sent": True,
        "final_detect": False,
        "siren_detected": False,
        "siren_score": 0.0,
        "image_key": None,
        "audio_key": None,
    })

    return JSONResponse({
        "message": "Manual override sent",
        "mqtt_sent": mqtt_ok,
    })

# ======================================================
# MAIN
# ======================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)







