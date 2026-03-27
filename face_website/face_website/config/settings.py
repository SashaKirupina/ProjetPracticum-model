import os

# Базовые пути
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Пути к файлам
STUDENTS_DB = os.path.join(DATA_DIR, 'students.json')
DATASET_DIR = os.path.join(DATA_DIR, 'dataset')
MODELS_DIR = os.path.join(DATA_DIR, 'models')

# Настройки камеры
CAMERA = {
    'index': 0,
    'width': 1280,
    'height': 720,
    'fps': 30,
}

# Пороги распознавания
THRESHOLDS = {
    'detection_confidence': 0.5,  # для DNN
    'recognition_threshold': 70,   # для LBPH
}

# Сервер
SERVER = {
    'host': '0.0.0.0',
    'port': 5000,
}