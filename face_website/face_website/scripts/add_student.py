# scripts/add_student.py - ИСПРАВЛЕННАЯ ВЕРСИЯ
import cv2
import json
import os
import time
import sys
import numpy as np

# Добавляем путь для импорта модулей
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def detect_faces_dnn(frame):
    """Обнаружение лиц через DNN"""
    try:
        prototxt = "data/models/deploy.prototxt"
        caffemodel = "data/models/res10_300x300_ssd_iter_140000.caffemodel"
        
        if not os.path.exists(prototxt):
            print(f"Файл не найден: {prototxt}")
            return []
        if not os.path.exists(caffemodel):
            print(f"Файл не найден: {caffemodel}")
            return []
        
        net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
        
        (h, w) = frame.shape[:2]
        
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 
            1.0, 
            (300, 300), 
            (104.0, 177.0, 123.0)
        )
        
        net.setInput(blob)
        detections = net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                faces.append((x1, y1, x2-x1, y2-y1, confidence))
        
        return faces
        
    except Exception as e:
        print(f"Ошибка в DNN детекторе: {e}")
        return []

def add_student_manually():
    """Добавить студента вручную"""
    print("ДОБАВЛЕНИЕ СТУДЕНТА В БАЗУ")
    print("=" * 40)
    
    student_id = input("ID студента: ")
    name = input("ФИО студента: ")
    group = input("Группа: ")
    student_email = input("Введите EMAIL студента (как в системе): ")
    
    student_dir = f"data/dataset/student_{student_id}"
    os.makedirs(student_dir, exist_ok=True)
    
    print(f"\nДелаем фото для {name}...")
    print("Нажмите ПРОБЕЛ чтобы сделать фото (нужно 5-10 фото)")
    print("ESC - выход, S - сохранить")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Ошибка: не удалось открыть камеру")
        return False
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    photos_taken = 0
    max_photos = 10
    last_capture_time = 0
    capture_delay = 0.5
    
    print(f"Цель: {max_photos} фото")
    
    while photos_taken < max_photos:
        ret, frame = cap.read()
        if not ret:
            print("Не удалось получить кадр")
            break
        
        frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=30)
        faces = detect_faces_dnn(frame)
        
        face_detected = False
        current_time = time.time()
        
        for (x, y, w, h, confidence) in faces:
            face_detected = True
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{confidence:.1%}", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 32 and face_detected:
                if current_time - last_capture_time > capture_delay:
                    face_img = frame[y:y+h, x:x+w]
                    
                    if face_img.size > 0 and w > 50 and h > 50:
                        face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                        face_gray = cv2.resize(face_gray, (300, 300))
                        
                        filename = f"{student_dir}/face_{photos_taken:03d}.jpg"
                        cv2.imwrite(filename, face_gray)
                        
                        print(f"Фото {photos_taken+1} сохранено")
                        photos_taken += 1
                        last_capture_time = current_time
        
        cv2.putText(frame, f"Студент: {name}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Фото: {photos_taken}/{max_photos}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "ПРОБЕЛ - сделать фото", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "ESC - выход", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if not face_detected:
            cv2.putText(frame, "Лицо не обнаружено", (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.imshow('Добавление студента', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('s'):  # S
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    students_db_path = 'data/students.json'
    students_db = {}
    
    if os.path.exists(students_db_path):
        try:
            with open(students_db_path, 'r', encoding='utf-8') as f:
                students_db = json.load(f)
        except:
            # Если ошибка чтения, создаем новый
            students_db = {}
    
    students_db[student_id] = {
        'name': name,
        'group': group,
        'email': student_email,
        'photos_count': photos_taken,
        'added_date': time.strftime("%Y-%m-%d %H:%M:%S"),
        'dataset_path': student_dir
    }
    
    # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Сохраняем с правильной кодировкой
    try:
        with open(students_db_path, 'w', encoding='utf-8') as f:
            # Преобразуем в JSON строку с ensure_ascii=False
            json_str = json.dumps(students_db, ensure_ascii=False, indent=2)
            # Принудительно записываем как UTF-8
            f.write(json_str)
        print(f"\nСтудент добавлен: {name}")
        print(f"ID: {student_id}")
        print(f"Фото: {photos_taken} шт.")
        
    except Exception as e:
        print(f"Ошибка сохранения: {e}")
        return False
    
    if photos_taken > 0:
        print("\nОбучить модель сейчас? (y/n)")
        train_choice = input("Ваш выбор: ").lower()
        if train_choice == 'y':
            train_model()
    
    return True

def show_current_students():
    """Показать текущих студентов"""
    students_db_path = 'data/students.json'
    
    if os.path.exists(students_db_path):
        try:
            with open(students_db_path, 'r', encoding='utf-8') as f:
                students = json.load(f)
            
            print("\nТЕКУЩИЕ СТУДЕНТЫ:")
            print("=" * 40)
            
            if students:
                for sid, data in students.items():
                    if isinstance(data, dict):
                        print(f"ID: {sid}")
                        print(f"  Имя: {data.get('name', 'Неизвестно')}")
                        print(f"  Группа: {data.get('group', 'Не указана')}")
                        print(f"  Фото: {data.get('photos_count', 0)} шт.")
                        print()
                    else:
                        print(f"ID: {sid} | Имя: {data}")
            else:
                print("Нет студентов в базе")
        except Exception as e:
            print(f"Ошибка чтения базы: {e}")
    else:
        print("База студентов не создана")

def train_model():
    """Обучить модель распознавания"""
    print("\nОБУЧЕНИЕ МОДЕЛИ...")
    print("=" * 40)
    
    try:
        from core.face_recognizer import FaceRecognizer
        
        recognizer = FaceRecognizer()
        success = recognizer.train_model()
        
        if success:
            print("Модель обучена")
            print(f"Студентов: {len(recognizer.students)}")
        else:
            print("Ошибка обучения")
            
    except ImportError:
        print("Ошибка: не найден FaceRecognizer")
    except Exception as e:
        print(f"Ошибка: {e}")

def delete_student():
    """Удалить студента из базы"""
    print("\nУДАЛЕНИЕ СТУДЕНТА")
    print("=" * 40)
    
    show_current_students()
    
    student_id = input("\nID студента для удаления: ")
    
    students_db_path = 'data/students.json'
    if os.path.exists(students_db_path):
        try:
            with open(students_db_path, 'r', encoding='utf-8') as f:
                students_db = json.load(f)
            
            if student_id in students_db:
                name = students_db[student_id].get('name', 'Неизвестно')
                
                print(f"\nУдалить {name} (ID: {student_id})? (yes/no)")
                confirm = input("Подтвердите: ").lower()
                
                if confirm == 'yes' or confirm == 'y':
                    student_dir = f"data/dataset/student_{student_id}"
                    if os.path.exists(student_dir):
                        import shutil
                        shutil.rmtree(student_dir)
                    
                    del students_db[student_id]
                    
                    with open(students_db_path, 'w', encoding='utf-8') as f:
                        json_str = json.dumps(students_db, ensure_ascii=False, indent=2)
                        f.write(json_str)
                    
                    print(f"Студент удален")
                    
                    print("\nПереобучить модель? (y/n)")
                    choice = input("Ваш выбор: ").lower()
                    if choice == 'y':
                        train_model()
                else:
                    print("Отменено")
            else:
                print(f"Студент не найден")
                
        except Exception as e:
            print(f"Ошибка: {e}")
    else:
        print("База не найдена")

def backup_database():
    """Создать резервную копию базы"""
    import shutil
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = f"backups/{timestamp}"
    
    os.makedirs(backup_dir, exist_ok=True)
    
    print("\nСОЗДАНИЕ РЕЗЕРВНОЙ КОПИИ...")
    
    if os.path.exists('data/students.json'):
        shutil.copy2('data/students.json', f'{backup_dir}/students.json')
        print("База студентов скопирована")
    
    if os.path.exists('data/models/face_model.yml'):
        shutil.copy2('data/models/face_model.yml', f'{backup_dir}/face_model.yml')
        print("Модель скопирована")
    
    print(f"\nРезервная копия создана: {backup_dir}")

def main():
    print("=" * 50)
    print("УПРАВЛЕНИЕ СТУДЕНТАМИ")
    print("=" * 50)
    
    os.makedirs('data/dataset', exist_ok=True)
    os.makedirs('data/models', exist_ok=True)
    os.makedirs('backups', exist_ok=True)
    
    if not os.path.exists('data/models/deploy.prototxt'):
        print("Внимание: deploy.prototxt не найден")
    
    show_current_students()
    
    while True:
        print("\nВЫБЕРИТЕ ДЕЙСТВИЕ:")
        print("1. Добавить студента")
        print("2. Показать студентов")
        print("3. Обучить модель")
        print("4. Удалить студента")
        print("5. Резервная копия")
        print("6. Выход")
        
        try:
            choice = input("\nВаш выбор (1-6): ")
            
            if choice == '1':
                add_student_manually()
            elif choice == '2':
                show_current_students()
            elif choice == '3':
                train_model()
            elif choice == '4':
                delete_student()
            elif choice == '5':
                backup_database()
            elif choice == '6':
                print("Выход")
                break
            else:
                print("Неверный выбор")
                
        except KeyboardInterrupt:
            print("\nВыход")
            break
        except Exception as e:
            print(f"Ошибка: {e}")

if __name__ == "__main__":
    main()