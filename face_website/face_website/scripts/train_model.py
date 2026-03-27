# scripts/train_model.py
import cv2
import os
import sys


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(BASE_DIR)

def check_opencv_face():
    try:
        cv2.face.LBPHFaceRecognizer_create()
        return True
    except AttributeError:
        print("❌ Установите: pip install opencv-contrib-python==4.9.0.80")
        return False


def train_model():
    print("\nОБУЧЕНИЕ МОДЕЛИ")
    print("=" * 40)

    if not check_opencv_face():
        return False

    dataset_path = os.path.join(BASE_DIR, 'data', 'dataset')
    if not os.path.exists(dataset_path):
        print("❌ Папка data/dataset не найдена")
        return False

    try:
        from core.face_recognizer import FaceRecognizer

        recognizer = FaceRecognizer()

        print(f"📁 Dataset: {dataset_path}")

        success = recognizer.train_model()

        if not success:
            print("❌ Ошибка обучения модели")
            return False

        # 🔍 КРИТИЧЕСКАЯ ПРОВЕРКА
        students = recognizer.students
        print(f"👥 Студентов в базе: {len(students)}")

        if len(students) < 2:
            print("⚠️ ВНИМАНИЕ: обучен ТОЛЬКО 1 студент!")
            print("⚠️ Все лица будут распознаваться как ID=1")
        else:
            print("✅ Модель обучена корректно")

        return True

    except Exception as e:
        print(f"❌ Ошибка обучения: {e}")
        return False



if __name__ == "__main__":
    train_model()