# ======================================================
# audio_service.py
# ======================================================

import os
import csv
import tempfile
import subprocess

import numpy as np
import librosa
import tensorflow_hub as hub

# ======================================================
# GLOBAL MODEL
# ======================================================

_model = None
_class_names = None

# ======================================================
# CONFIG
# ======================================================

SAMPLE_RATE = 16000
MIN_AUDIO_LENGTH = 16000  # tối thiểu 1 giây

# Hạ threshold xuống — điều chỉnh sau khi xem log
SIREN_THRESHOLD = 0.15

# Kết hợp mean + max với trọng số
MEAN_WEIGHT = 0.4
MAX_WEIGHT  = 0.6

SIREN_KEYWORDS = [
    "siren",
    "ambulance",
    "fire engine",
    "police car",
    "emergency vehicle",
    "alarm",
    "emergency",
]

# ======================================================
# LOAD MODEL
# ======================================================

def _load_model():
    global _model, _class_names

    if _model is not None and _class_names is not None:
        return

    print("[YAMNet] Loading model...")
    _model = hub.load("https://tfhub.dev/google/yamnet/1")

    class_map_path = _model.class_map_path().numpy().decode("utf-8")

    _class_names = []
    with open(class_map_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 3:
                _class_names.append(row[2])
            else:
                _class_names.append("Unknown")

    print(f"[YAMNet] Ready — {len(_class_names)} classes")

# ======================================================
# PREPROCESS AUDIO
# ======================================================

def _preprocess_audio(input_file: str) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    output_file = tmp.name
    tmp.close()

    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", input_file,
                "-ar", str(SAMPLE_RATE),
                "-ac", "1",
                # Dải còi xe cứu thương: 600–3000 Hz
                # KHÔNG volume ở đây vì sẽ normalize sau
                "-af", "highpass=f=600,lowpass=f=3000",
                output_file,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        if result.returncode != 0:
            print("[ffmpeg] Lỗi preprocess, dùng file gốc")
            try:
                os.remove(output_file)
            except Exception:
                pass
            return input_file

        return output_file

    except Exception as e:
        print(f"[ffmpeg] Exception: {e}")
        try:
            os.remove(output_file)
        except Exception:
            pass
        return input_file

# ======================================================
# DETECT SIREN
# ======================================================

def detect_siren(file_path: str) -> dict:
    _load_model()

    result = {
        "siren_detected": False,
        "siren_score": 0.0,
        "top_predictions": [],
        "siren_labels": [],
        "rms": 0.0,
        "duration_sec": 0.0,
        "error": None,
    }

    processed_file = None

    try:
        processed_file = _preprocess_audio(file_path)

        waveform, sr = librosa.load(
            processed_file,
            sr=SAMPLE_RATE,
            mono=True,
        )

        if waveform is None or len(waveform) == 0:
            result["error"] = "Empty audio"
            return result

        result["duration_sec"] = round(len(waveform) / SAMPLE_RATE, 3)

        if len(waveform) < MIN_AUDIO_LENGTH:
            result["error"] = (
                f"Audio quá ngắn: {len(waveform)} samples "
                f"(cần ≥ {MIN_AUDIO_LENGTH})"
            )
            return result

        # Normalize waveform
        max_val = float(np.max(np.abs(waveform)))
        if max_val > 1e-6:
            waveform = waveform / max_val
        else:
            result["error"] = "Audio gần như im lặng hoàn toàn"
            return result

        rms = float(np.sqrt(np.mean(np.square(waveform))))
        result["rms"] = round(rms, 6)

        print(
            f"[YAMNet] Audio: {result['duration_sec']:.1f}s | "
            f"RMS={rms:.6f}"
        )

        if rms < 0.01:
            print("[YAMNet] WARNING: RMS quá thấp — mic yếu hoặc không có tiếng")

        # YAMNet inference
        scores, embeddings, spectrogram = _model(waveform)
        scores_np = scores.numpy()  # shape: (N_frames, 521)

        if scores_np.ndim != 2 or scores_np.shape[0] == 0:
            result["error"] = "Invalid YAMNet output"
            return result

        mean_scores = np.mean(scores_np, axis=0)
        max_scores  = np.max(scores_np, axis=0)

        # Kết hợp mean + max
        combined = MEAN_WEIGHT * mean_scores + MAX_WEIGHT * max_scores

        # Top 10 predictions (để debug dễ hơn)
        top_indices = np.argsort(combined)[::-1][:10]
        top_preds = []
        for idx in top_indices:
            if idx < len(_class_names):
                top_preds.append({
                    "label": _class_names[idx],
                    "score": round(float(combined[idx]), 4),
                    "mean":  round(float(mean_scores[idx]), 4),
                    "max":   round(float(max_scores[idx]), 4),
                })

        result["top_predictions"] = top_preds

        print(f"[YAMNet] Top-5:")
        for p in top_preds[:5]:
            print(f"         {p['label']:40s} combined={p['score']:.4f}  mean={p['mean']:.4f}  max={p['max']:.4f}")

        # Siren score từ combined
        siren_score = 0.0
        siren_labels = []

        for i, label in enumerate(_class_names):
            if any(kw in label.lower() for kw in SIREN_KEYWORDS):
                score = float(combined[i])
                siren_labels.append({
                    "label": label,
                    "score": round(score, 4),
                })
                siren_score = max(siren_score, score)

        result["siren_score"]  = round(siren_score, 4)
        result["siren_labels"] = sorted(siren_labels, key=lambda x: -x["score"])

        print(f"[YAMNet] siren_score={siren_score:.4f} (threshold={SIREN_THRESHOLD})")
        print(f"[YAMNet] siren_labels={result['siren_labels']}")

        if siren_score >= SIREN_THRESHOLD:
            result["siren_detected"] = True
            print("[YAMNet] ✓ SIREN DETECTED")
        else:
            print("[YAMNet] ✗ No siren")

        return result

    except Exception as e:
        print(f"[YAMNet] Error: {e}")
        result["error"] = str(e)
        return result

    finally:
        if (
            processed_file is not None
            and processed_file != file_path
            and os.path.exists(processed_file)
        ):
            try:
                os.remove(processed_file)
            except Exception:
                pass