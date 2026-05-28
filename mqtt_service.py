# ======================================================
# mqtt_service.py
# ======================================================

import json
import paho.mqtt.client as mqtt

MQTT_BROKER = "broker.hivemq.com"
MQTT_PORT   = 1883
MQTT_TOPIC  = "NT532/traffic/light"

def _publish(payload: dict) -> bool:
    try:
        client = mqtt.Client()
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)

        msg_info = client.publish(
            MQTT_TOPIC,
            json.dumps(payload),
            qos=1,          # ← QoS 1: đảm bảo broker nhận được
        )

        # Chờ tối đa 5 giây để message được gửi thật sự
        msg_info.wait_for_publish(timeout=5.0)

        client.disconnect()

        if msg_info.is_published():
            print(f"[MQTT] Published OK: {payload}")
            return True
        else:
            print(f"[MQTT] Publish FAILED (not confirmed)")
            return False

    except Exception as e:
        print(f"[MQTT ERROR] {e}")
        return False


def publish_force_green() -> bool:
    return _publish({"action": "force_green"})


def publish_prepare_verify() -> bool:
    return _publish({"action": "prepare_verify"})