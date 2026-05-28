# ======================================================
# fusion_service.py
# Kết hợp kết quả YOLO (burst) + YAMNet (audio)
# để đưa ra quyết định cuối cùng
# ======================================================

# ======================================================
# CONFIG
# ======================================================

MIN_AMBULANCE_FRAMES   = 6     # tối thiểu 6/10 ảnh burst phải thấy xe
MIN_AVERAGE_CONFIDENCE = 0.50  # confidence trung bình ≥ 50%
MIN_SIREN_SCORE        = 0.35  # YAMNet siren score ≥ 35%

# ======================================================
# VERIFY EMERGENCY
# Trả về True chỉ khi đủ CẢ HAI điều kiện:
#   1. Nhiều frame burst phát hiện ambulance với confidence cao
#   2. YAMNet nghe thấy tiếng còi
# ======================================================

def verify_emergency(
    burst_results: list,
    siren_detected: bool
) -> bool:

    if len(burst_results) == 0:
        print("[FUSION] Không có burst frame")
        return False

    # ── Đếm frame phát hiện ambulance ────────────────
    ambulance_count    = 0
    total_confidence   = 0.0
    confidence_samples = 0

    for result in burst_results:
        detected   = result.get("ambulance_detected", False)
        confidence = result.get("confidence",         0.0)

        if detected:
            ambulance_count    += 1
            total_confidence   += confidence
            confidence_samples += 1

    if confidence_samples == 0:
        print("[FUSION] Không có frame nào phát hiện ambulance")
        return False

    average_confidence = total_confidence / confidence_samples

    # ── Log ──────────────────────────────────────────
    print(
        f"[FUSION] ambulance_frames={ambulance_count}/10  "
        f"avg_conf={average_confidence:.3f}  "
        f"siren={siren_detected}"
    )

    # ── Quyết định ───────────────────────────────────
    # Phải đủ CẢ BA điều kiện
    if (
        ambulance_count      >= MIN_AMBULANCE_FRAMES
        and average_confidence >= MIN_AVERAGE_CONFIDENCE
        and siren_detected
    ):
        print("[FUSION] ✓ VERIFIED — đủ điều kiện khẩn cấp")
        return True

    # Debug lý do từ chối
    reasons = []
    if ambulance_count < MIN_AMBULANCE_FRAMES:
        reasons.append(
            f"frame thấp ({ambulance_count}<{MIN_AMBULANCE_FRAMES})"
        )
    if average_confidence < MIN_AVERAGE_CONFIDENCE:
        reasons.append(
            f"confidence thấp ({average_confidence:.2f}<{MIN_AVERAGE_CONFIDENCE})"
        )
    if not siren_detected:
        reasons.append("không có còi siren")

    print(f"[FUSION] ✗ REJECTED — {', '.join(reasons)}")
    return False


# ======================================================
# BUILD FUSION SUMMARY — cho dashboard / log
# ======================================================

def build_fusion_summary(
    burst_results: list,
    siren_detected: bool
) -> dict:

    ambulance_count   = 0
    confidence_list   = []

    for result in burst_results:
        if result.get("ambulance_detected", False):
            ambulance_count += 1
            confidence_list.append(
                result.get("confidence", 0.0)
            )

    average_confidence = (
        sum(confidence_list) / len(confidence_list)
        if confidence_list else 0.0
    )

    return {
        "burst_total":          len(burst_results),
        "ambulance_frame_count": ambulance_count,
        "average_confidence":   round(average_confidence, 4),
        "siren_detected":       siren_detected,
        "min_frames_required":  MIN_AMBULANCE_FRAMES,
        "min_confidence_required": MIN_AVERAGE_CONFIDENCE,
    }
