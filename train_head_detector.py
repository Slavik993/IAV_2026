"""
Скрипт для дообучения (fine-tuning) YOLOv8 на детекцию голов.
Использует датасет CrowdHuman или кастомный набор размеченных голов.
"""

import os
from pathlib import Path
from ultralytics import YOLO


def download_crowdhuman_dataset():
    """
    Скачивание и подготовка датасета CrowdHuman для детекции голов.
    CrowdHuman содержит bbox для голов в формате vbox (visible box).
    """
    print("📦 Подготовка датасета CrowdHuman...")
    
    # CrowdHuman можно скачать с:
    # https://www.crowdhuman.org/
    # https://github.com/JeffreyYH/head-detection-YOLOv5 (готовый конвертер)
    
    print("""
Для дообучения нужен датасет с размеченными головами.

Варианты:
1. CrowdHuman + конвертация vbox в head bbox
2. SCUT-HEAD датасет (только головы)
3. Кастомный датасет в YOLO формате

Быстрый старт:
- Скачайте CrowdHuman: https://www.crowdhuman.org/
- Используйте скрипт конвертации: https://github.com/JeffreyYH/head-detection-YOLOv5

Структура YOLO датасета:
    dataset/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── data.yaml
    """)
    
    return None


def create_data_yaml(dataset_path: str):
    """
    Создание data.yaml для обучения.
    """
    yaml_content = f"""path: {dataset_path}
train: train/images
val: val/images

names:
  0: head

nc: 1
"""
    yaml_path = Path(dataset_path) / "data.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"✅ Создан {yaml_path}")
    return str(yaml_path)


def train_head_detector(
    data_yaml: str,
    epochs: int = 50,
    img_size: int = 640,
    batch_size: int = 16,
    model_size: str = "n"
):
    """
    Обучение модели детекции голов.
    
    Args:
        data_yaml: путь к data.yaml
        epochs: количество эпох
        img_size: размер изображения
        batch_size: размер батча
        model_size: размер модели (n, s, m, l, x)
    """
    print(f"🚀 Начало обучения YOLOv8{model_size} на детекцию голов...")
    
    # Загружаем предобученную модель
    model = YOLO(f"yolov8{model_size}.pt")
    
    # Обучение
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        project="head_detector",
        name=f"yolov8{model_size}_heads",
        exist_ok=True,
        patience=10,  # Early stopping
        save=True,
        device=0 if os.system("nvidia-smi") == 0 else "cpu"
    )
    
    print(f"\n✅ Обучение завершено!")
    print(f"   Best mAP: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
    
    # Путь к лучшей модели
    best_model = Path("head_detector") / f"yolov8{model_size}_heads" / "weights" / "best.pt"
    print(f"   Модель сохранена: {best_model}")
    
    return str(best_model)


def export_model(model_path: str):
    """
    Экспорт модели в различные форматы.
    """
    model = YOLO(model_path)
    
    # ONNX
    print("🔄 Экспорт в ONNX...")
    model.export(format="onnx")
    
    # TensorRT (только для GPU)
    try:
        print("🔄 Экспорт в TensorRT...")
        model.export(format="engine")
    except Exception as e:
        print(f"   TensorRT недоступен: {e}")
    
    print("✅ Экспорт завершен")


def main():
    print("=" * 60)
    print("🎓 ОБУЧЕНИЕ ДЕТЕКТОРА ГОЛОВ")
    print("=" * 60)
    
    # Проверяем наличие датасета
    dataset_path = input("\nПуть к датасету (или Enter для инструкций): ").strip()
    
    if not dataset_path:
        download_crowdhuman_dataset()
        return
    
    if not Path(dataset_path).exists():
        print(f"❌ Путь не найден: {dataset_path}")
        return
    
    # Создаем data.yaml если нет
    yaml_path = Path(dataset_path) / "data.yaml"
    if not yaml_path.exists():
        yaml_path = create_data_yaml(dataset_path)
    else:
        yaml_path = str(yaml_path)
    
    # Параметры обучения
    print("\n⚙️ Параметры обучения:")
    epochs = int(input("Количество эпох [50]: ") or "50")
    model_size = input("Размер модели [n/s/m/l/x, default=n]: ").strip() or "n"
    
    # Обучение
    best_model = train_head_detector(
        data_yaml=yaml_path,
        epochs=epochs,
        model_size=model_size
    )
    
    # Экспорт
    if input("\nЭкспортировать модель? [y/N]: ").lower() == 'y':
        export_model(best_model)
    
    print(f"\n✅ Готово! Используйте модель: {best_model}")
    print(f"\nПример использования:")
    print(f"  python process_video.py input.mp4 output.mp4 -m {best_model}")


if __name__ == "__main__":
    main()
