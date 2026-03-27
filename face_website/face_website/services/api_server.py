import os
import sys
import time
import threading
import cv2
import requests
from flask import Flask, jsonify
marked_students = set()
subject = "Информационная безопасность"

# ✅ PATH FIX
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.dnn_detector import DNNFaceRecognizer

app = Flask(__name__)

recognizer = None
camera = None
recognition_active = False
current_results = []

ATTENDANCE_API = "http://127.0.0.1:8000/attendance/from-camera"


def init_recognizer():
    global recognizer
    recognizer = DNNFaceRecognizer()
    print("✅ Recognizer ready. Students count:", len(getattr(recognizer, "students", {})))
    return recognizer


def send_to_backend(email: str, subject: str, timestamp: str):
    payload = {"email": email, "subject": subject, "enter_time": timestamp}
    try:
        r = requests.post(ATTENDANCE_API, json=payload, timeout=5)
        print("➡️ POST attendance:", payload)
        print("⬅️ FastAPI:", r.status_code, r.text)
        return r.status_code, r.text
    except Exception as e:
        print("❌ Ошибка отправки в FastAPI:", repr(e))
        return None, str(e)


def recognition_loop():
    global camera, recognition_active, current_results

    init_recognizer()

    camera = cv2.VideoCapture(0)
    print("📷 camera opened:", camera.isOpened())
    if not camera.isOpened():
        print("❌ Камера не открылась")
        return

    recognition_active = True
    print("🔥 recognition_loop STARTED")

    while recognition_active:
        ret, frame = camera.read()
        if not ret:
            print("❌ Не удалось прочитать кадр")
            break

        results = recognizer.process_frame(frame) or []
        # print("RAW RESULTS:", results)

        ts = time.strftime("%Y-%m-%d %H:%M:%S")

        for r in results:
            sid = str(r.get("id", ""))
            name = r.get("name", "Unknown")
            email = r.get("email")
            confidence = r.get("confidence", 0)

            current_results.append({
                "id": sid,
                "name": name,
                "confidence": confidence,
                "timestamp": ts
            })

            key = f"{sid}_{subject}"

            if email and key not in marked_students:
                send_to_backend(
                    email=email,
                    subject="Информационная безопасность",
                    timestamp=ts
                )
                marked_students.add(key)
                print("✅ Посещение зафиксировано ОДИН РАЗ")
            else:
                print("⏭️ Уже отмечен, пропускаем")

        time.sleep(0.35)

    try:
        camera.release()
    except:
        pass

    camera = None
    recognition_active = False
    print("⏹️ recognition_loop STOPPED")


@app.post("/api/start_continuous")
def start():
    global recognition_active
    if recognition_active:
        return jsonify({"success": False, "message": "already running"})

    t = threading.Thread(target=recognition_loop, daemon=True)
    t.start()
    return jsonify({"success": True})


@app.post("/api/stop_continuous")
def stop():
    global recognition_active
    recognition_active = False
    return jsonify({"success": True})


@app.get("/api/get_results")
def get_results():
    return jsonify({"success": True, "results": current_results[-200:]})


if __name__ == "__main__":
    print("🚀 Flask camera server: http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)