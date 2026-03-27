import cv2
import numpy as np
import json
import os


class DNNFaceRecognizer:
    def __init__(self):
        print("🔄 Загрузка DNNFaceRecognizer...")

        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        data_dir = os.path.join(base_dir, "data")
        models_dir = os.path.join(data_dir, "models")

        prototxt_path = os.path.join(models_dir, "deploy.prototxt")
        caffemodel_path = os.path.join(models_dir, "res10_300x300_ssd_iter_140000.caffemodel")
        lbph_model_path = os.path.join(models_dir, "face_model.yml")
        students_path = os.path.join(data_dir, "students.json")

        if not os.path.exists(prototxt_path):
            raise FileNotFoundError(f"❌ Не найден prototxt: {prototxt_path}")
        if not os.path.exists(caffemodel_path):
            raise FileNotFoundError(f"❌ Не найден caffemodel: {caffemodel_path}")

        self.dnn_net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)

        self.lbph_recognizer = cv2.face.LBPHFaceRecognizer_create()
        if os.path.exists(lbph_model_path):
            self.lbph_recognizer.read(lbph_model_path)
            print("✅ LBPH модель загружена")
        else:
            print("⚠️ LBPH модель НЕ найдена (face_model.yml). Распознавание будет падать/давать мусор.")

        # ✅ Грузим students.json
        self.students = {}
        if os.path.exists(students_path):
            with open(students_path, "r", encoding="utf-8") as f:
                self.students = json.load(f)

        # ✅ ключи строго строками
        if isinstance(self.students, dict):
            self.students = {str(k): v for k, v in self.students.items()}

        self.min_confidence = 0.5

        print(f"✅ Загружено студентов: {len(self.students)}")
        # print(self.students)  # если хочешь увидеть содержимое

    def detect_faces_dnn(self, frame):
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )
        self.dnn_net.setInput(blob)
        detections = self.dnn_net.forward()

        faces = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf > self.min_confidence:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                faces.append({
                    "x": x1,
                    "y": y1,
                    "w": x2 - x1,
                    "h": y2 - y1,
                    "confidence": conf
                })
        return faces

    def recognize_face(self, face_bgr):
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (250, 250))

        sid, conf = self.lbph_recognizer.predict(gray)
        sid_str = str(sid)

        student = self.students.get(sid_str)
        if not isinstance(student, dict):
            return None

        # conf у LBPH: меньше = лучше. Мы делаем “процент похожести”
        score = round(100 - float(conf), 2)

        return {
            "id": sid_str,
            "name": student.get("name", "Unknown"),
            "email": student.get("email"),
            "confidence": score
        }

    def process_frame(self, frame):
        results = []
        faces = self.detect_faces_dnn(frame)

        for f in faces:
            x, y, w, h = f["x"], f["y"], f["w"], f["h"]
            face_roi = frame[y:y + h, x:x + w]

            if face_roi.size == 0:
                continue

            rec = self.recognize_face(face_roi)
            if rec and rec.get("email"):
                results.append(rec)

        return results