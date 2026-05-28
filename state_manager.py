# ======================================================
# state_manager.py
# Quản lý trạng thái hệ thống giao thông AI
# ======================================================

import time

# ======================================================
# STATES
# ======================================================

IDLE       = "IDLE"
VERIFYING  = "VERIFYING"
CONFIRMED  = "CONFIRMED"
COOLDOWN   = "COOLDOWN"

# ======================================================
# GLOBAL STATE
# ======================================================

current_state     = IDLE
last_state_change = time.time()

# ======================================================
# CONFIG (seconds)
# ======================================================

# Chờ audio tối đa
VERIFY_TIMEOUT = 30

# Giữ đèn xanh sau khi xác nhận emergency
CONFIRMED_DURATION = 7

# Thời gian nghỉ trước khi detect tiếp
COOLDOWN_DURATION = 3

# ======================================================
# GET CURRENT STATE
# ======================================================

def get_state() -> str:
    return current_state

# ======================================================
# SET STATE
# ======================================================

def set_state(new_state: str):

    global current_state
    global last_state_change

    current_state = new_state
    last_state_change = time.time()

    print(f"[STATE] → {new_state}")

# ======================================================
# UPDATE STATE
# Hàm này được gọi mỗi request
# ======================================================

def update_state():

    global current_state

    now = time.time()
    elapsed = now - last_state_change

    # ==================================================
    # VERIFY TIMEOUT
    # ==================================================

    if current_state == VERIFYING:

        if elapsed >= VERIFY_TIMEOUT:

            print("[STATE] VERIFY TIMEOUT → IDLE")

            set_state(IDLE)

    # ==================================================
    # CONFIRMED
    # Giữ đèn xanh 7 giây
    # ==================================================

    elif current_state == CONFIRMED:

        if elapsed >= CONFIRMED_DURATION:

            print("[STATE] CONFIRMED DONE → COOLDOWN")

            set_state(COOLDOWN)

    # ==================================================
    # COOLDOWN
    # Không detect lại ngay
    # ==================================================

    elif current_state == COOLDOWN:

        if elapsed >= COOLDOWN_DURATION:

            print("[STATE] COOLDOWN DONE → IDLE")

            set_state(IDLE)

# ======================================================
# TRANSITIONS
# ======================================================

def can_start_verify() -> bool:
    """
    Chỉ cho detect mới khi đang IDLE
    """

    return current_state == IDLE

# ======================================================

def start_verify():

    set_state(VERIFYING)

# ======================================================

def confirm_emergency():

    print("[STATE] EMERGENCY CONFIRMED")

    set_state(CONFIRMED)

# ======================================================

def reject_emergency():

    print("[STATE] REJECTED")

    set_state(IDLE)

# ======================================================
# DEBUG
# ======================================================

def get_debug_info():

    return {
        "state": current_state,
        "last_change": last_state_change,
        "verify_timeout": VERIFY_TIMEOUT,
        "confirmed_duration": CONFIRMED_DURATION,
        "cooldown_duration": COOLDOWN_DURATION
    }