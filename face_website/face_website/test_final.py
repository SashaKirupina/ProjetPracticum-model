# test_final.py
import sys
import os


sys.path.append(os.path.dirname(__file__))

print("Тест загрузки студентов...")

# Проверяем файл напрямую
if os.path.exists('data/students.json'):
    import json
    with open('data/students.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Файл прочитан напрямую:")
    for sid, student in data.items():
        print(f"  ID {sid}: {student.get('name')} (тип: {type(student.get('name'))})")

print("\nТест загрузки через DNNFaceRecognizer...")

from core.dnn_detector import DNNFaceRecognizer

try:
    recognizer = DNNFaceRecognizer()
    print("✅ Распознаватель загружен")
    
    # Простой тест с камерой
    import cv2
    cap = cv2.VideoCapture(0)
    
    if cap.isOpened():
        print("Камера доступна")
        ret, frame = cap.read()
        if ret:
            print(f"Кадр: {frame.shape}")
            
            # Пробуем распознать
            results = recognizer.process_frame(frame)
            print(f"Результаты: {len(results)}")
            
            for result in results:
                print(f"  Распознан: {result['name']}")
        
        cap.release()
    else:
        print("Камера недоступна")
        
except Exception as e:
    print(f"❌ Ошибка: {e}")