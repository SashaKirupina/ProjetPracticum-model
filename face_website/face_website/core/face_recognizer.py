
import cv2
import os
import json
import numpy as np
from datetime import datetime


class FaceRecognizer:
    def __init__(self):
        self.model_path = "data/models/face_model.yml"
        self.students_path = "data/students.json"
        self.recognition_threshold = 70  # чем меньше — тем строже

        self.lbph_recognizer = cv2.face.LBPHFaceRecognizer_create()

        self.students = {}
        self._load_students()
        self._load_model()

        # ✅ Инициализируем каскад ОДИН РАЗ
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    # -----------------------------
    # Загрузка студентов
    # -----------------------------
    def _load_students(self):
        if os.path.exists(self.students_path):
            try:
                with open(self.students_path, "r", encoding="utf-8") as f:
                    self.students = json.load(f)
                print(f"👥 Загружено студентов: {len(self.students)}")
            except Exception as e:
                print(f"❌ Ошибка загрузки students.json: {e}")
                self.students = {}
        else:
            print("⚠️ students.json не найден")
            self.students = {}

    # -----------------------------
    # Загрузка модели
    # -----------------------------
    def _load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.lbph_recognizer.read(self.model_path)
                print("✅ LBPH модель загружена")
            except Exception as e:
                print(f"❌ Ошибка загрузки модели: {e}")
        else:
            print("⚠️ Модель не найдена, требуется обучение")

    # -----------------------------
    # Обучение модели
    # -----------------------------
    def train_model(self):
        images = []
        labels = []

        dataset_dir = "data/dataset"

        if not os.path.exists(dataset_dir):
            print("❌ Папка dataset не найдена")
            return False

        for student_dir in os.listdir(dataset_dir):
            student_path = os.path.join(dataset_dir, student_dir)
            if not os.path.isdir(student_path):
                continue

            try:
                label = int(student_dir.replace("student_", ""))
            except ValueError:
                continue

            for img_name in os.listdir(student_path):
                img_path = os.path.join(student_path, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                img = cv2.resize(img, (250, 250))
                images.append(img)
                labels.append(label)

        if not images:
            print("❌ Нет изображений для обучения")
            return False

        self.lbph_recognizer.train(images, np.array(labels))
        self.lbph_recognizer.save(self.model_path)

        print(f"✅ Модель обучена, классов: {len(set(labels))}")
        return True

    # -----------------------------
    # Распознавание одного лица
    # -----------------------------
    def recognize_face(self, face_gray):
        try:
            face_gray = cv2.resize(face_gray, (250, 250))
            sid, conf = self.lbph_recognizer.predict(face_gray)

            sid_str = str(sid)

            if conf < self.recognition_threshold:
                student = self.students.get(sid_str, {})
                return {
                    "student_id": sid_str,
                    "name": student.get("name", "Unknown"),
                    "confidence": round(100 - conf, 2)
                }

        except Exception as e:
            print(f"❌ Ошибка распознавания: {e}")

        return None

    # -----------------------------
    # Обработка кадра (много лиц)
    # -----------------------------
    def process_frame(self, frame):
        results = []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,minNeighbors=5,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:
            face = gray[y:y + h, x:x + w]
            result = self.recognize_face(face)

            if result:
                result["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                results.append(result)

        return results