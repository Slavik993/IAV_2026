"""
Скрипт для скачивания и подготовки моделей YOLO для детекции лиц и номеров.
"""

import os
import urllib.request
from pathlib import Path
import sys


def download_file(url: str, destination: str, description: str = ""):
    """Скачивание файла с прогрессом."""
    print(f"Скачивание {description or os.path.basename(destination)}...")
    
    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        sys.stdout.write(f"\rПрогресс: {percent}%")
        sys.stdout.flush()
    
    try:
        urllib.request.urlretrieve(url, destination, reporthook=progress_hook)
        print(f"\n✅ Скачано: {destination}")
        return True
    except Exception as e:
        print(f"\n❌ Ошибка скачивания: {e}")
        return False


def setup_models():
    """Настройка всех необходимых моделей."""
    
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    print("=" * 50)
    print("НАСТРОЙКА МОДЕЛЕЙ ДЛЯ АНОНИМИЗАТОРА")
    print("=" * 50)
    
    # Список моделей для скачивания
    # Используем Ultralytics YOLOv8
    models = {
        "yolov8n.pt": "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n.pt",
        "yolov8s.pt": "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8s.pt",
    }
    
    # Модели для детекции лиц
    # NOTE: Специализированные модели для лиц могут быть недоступны.
    # Будет использована базовая модель yolov8n.pt
    face_models = {
        # "yolov8n-face.pt": "https://example.com/yolov8n-face.pt",  # URL недоступен
    }
    
    # Модели для детекции автомобильных номеров
    # NOTE: Специализированные модели для номеров могут быть недоступны.
    # Детекция номеров будет недоступна
    plate_models = {
        # "yolov8n-plate.pt": "https://example.com/yolov8n-plate.pt",  # URL недоступен
    }
    
    # Модели для pose estimation (детекция ключевых точек)
    pose_models = {
        "yolov8n-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n-pose.pt",
    }
    
    downloaded = []
    failed = []
    
    # Скачивание базовых моделей YOLOv8
    print("\n📦 Базовые модели YOLOv8:")
    for model_name, url in models.items():
        model_path = models_dir / model_name
        if not model_path.exists():
            if download_file(url, str(model_path), model_name):
                downloaded.append(model_name)
            else:
                failed.append(model_name)
        else:
            print(f"✓ {model_name} уже существует")
            downloaded.append(model_name)
    
    # Скачивание моделей для детекции лиц
    print("\n👤 Модели для детекции лиц:")
    for model_name, url in face_models.items():
        model_path = models_dir / model_name
        if not model_path.exists():
            if download_file(url, str(model_path), model_name):
                downloaded.append(model_name)
            else:
                # Если не удалось скачать специализированную модель,
                # используем базовую
                print(f"⚠️ Не удалось скачать {model_name}")
                print(f"   Будет использована базовая модель yolov8n.pt")
        else:
            print(f"✓ {model_name} уже существует")
            downloaded.append(model_name)
    
    # Скачивание моделей для детекции номеров
    print("\n🚗 Модели для детекции номеров:")
    for model_name, url in plate_models.items():
        model_path = models_dir / model_name
        if not model_path.exists():
            if download_file(url, str(model_path), model_name):
                downloaded.append(model_name)
            else:
                print(f"⚠️ Не удалось скачать {model_name}")
                print(f"   Детекция номеров будет недоступна")
        else:
            print(f"✓ {model_name} уже существует")
            downloaded.append(model_name)
    
    # Скачивание моделей для pose estimation
    print("\n🎯 Модели для Pose Estimation:")
    for model_name, url in pose_models.items():
        model_path = models_dir / model_name
        if not model_path.exists():
            if download_file(url, str(model_path), model_name):
                downloaded.append(model_name)
            else:
                print(f"⚠️ Не удалось скачать {model_name}")
                print(f"   Точная детекция головы будет недоступна")
        else:
            print(f"✓ {model_name} уже существует")
            downloaded.append(model_name)
    
    print("\n" + "=" * 50)
    print("ИТОГИ:")
    print(f"  ✓ Успешно: {len(downloaded)} моделей")
    print(f"  ✗ Ошибок: {len(failed)}")
    print("=" * 50)
    
    # Создание симлинков или копий для совместимости
    base_model = models_dir / "yolov8n.pt"
    if base_model.exists():
        # Создаем копию/ссылку для использования как модель лиц
        face_fallback = models_dir / "yolov8n-face-fallback.pt"
        if not face_fallback.exists():
            import shutil
            shutil.copy(str(base_model), str(face_fallback))
            print(f"\n📋 Создана резервная копия: {face_fallback.name}")
    
    return len(failed) == 0


def verify_installation():
    """Проверка установки всех зависимостей."""
    print("\n🔍 Проверка зависимостей...")
    
    try:
        import ultralytics
        print("  ✓ ultralytics установлен")
    except ImportError:
        print("  ✗ ultralytics НЕ установлен")
        print("    Установите: pip install ultralytics")
        return False
    
    try:
        import cv2
        print("  ✓ opencv-python установлен")
    except ImportError:
        print("  ✗ opencv-python НЕ установлен")
        return False
    
    try:
        import numpy
        print("  ✓ numpy установлен")
    except ImportError:
        print("  ✗ numpy НЕ установлен")
        return False
    
    try:
        import streamlit
        print("  ✓ streamlit установлен")
    except ImportError:
        print("  ✗ streamlit НЕ установлен")
        return False
    
    print("\n✅ Все зависимости установлены!")
    return True


if __name__ == "__main__":
    # Проверка зависимостей
    deps_ok = verify_installation()
    
    # Настройка моделей
    models_ok = setup_models()
    
    if deps_ok and models_ok:
        print("\n🎉 Готово к использованию!")
        print("\nЗапуск веб-интерфейса:")
        print("  streamlit run app.py")
        print("\nИли используйте скрипт обработки:")
        print("  python process_video.py input.mp4 output.mp4")
    else:
        print("\n⚠️ Обнаружены проблемы. Установите зависимости:")
        print("  pip install -r requirements.txt")
