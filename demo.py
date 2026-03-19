"""
Скрипт демонстрации работы анонимизатора.
Создает тестовое видео с движущимися объектами и показывает обработку.
"""

import cv2
import numpy as np
from pathlib import Path
import tempfile
import time

from anonymizer import VideoAnonymizer


def create_demo_video(output_path: str, duration_sec: int = 5, fps: int = 30):
    """
    Создание демонстрационного видео с движущимися 'лицами'.
    Использует круги и прямоугольники для имитации объектов.
    """
    width, height = 640, 480
    total_frames = duration_sec * fps
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Объекты: [(x, y, size, speed_x, speed_y, color), ...]
    objects = [
        {"x": 100, "y": 100, "size": 60, "vx": 3, "vy": 2, "color": (100, 200, 100)},
        {"x": 400, "y": 300, "size": 50, "vx": -2, "vy": 3, "color": (200, 100, 100)},
        {"x": 200, "y": 400, "size": 70, "vx": 2, "vy": -2, "color": (100, 100, 200)},
    ]
    
    for frame_num in range(total_frames):
        # Черный фон
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Добавляем "шум" - случайные пиксели для имитации фона
        noise = np.random.randint(0, 30, (height, width, 3), dtype=np.uint8)
        frame = cv2.add(frame, noise)
        
        # Рисуем движущиеся объекты (имитация лиц)
        for obj in objects:
            # Обновление позиции
            obj["x"] += obj["vx"]
            obj["y"] += obj["vy"]
            
            # Отскок от границ
            if obj["x"] - obj["size"] < 0 or obj["x"] + obj["size"] > width:
                obj["vx"] *= -1
            if obj["y"] - obj["size"] < 0 or obj["y"] + obj["size"] > height:
                obj["vy"] *= -1
            
            # Рисуем круг (имитация головы)
            center = (int(obj["x"]), int(obj["y"]))
            cv2.circle(frame, center, obj["size"], obj["color"], -1)
            
            # Рисуем "глаза"
            eye_offset = obj["size"] // 3
            eye_size = obj["size"] // 5
            cv2.circle(frame, (center[0] - eye_offset, center[1] - eye_offset), 
                      eye_size, (255, 255, 255), -1)
            cv2.circle(frame, (center[0] + eye_offset, center[1] - eye_offset), 
                      eye_size, (255, 255, 255), -1)
            cv2.circle(frame, (center[0] - eye_offset, center[1] - eye_offset), 
                      eye_size // 2, (0, 0, 0), -1)
            cv2.circle(frame, (center[0] + eye_offset, center[1] - eye_offset), 
                      eye_size // 2, (0, 0, 0), -1)
            
            # Добавляем "номер" на некоторых кадрах
            if frame_num % 60 < 30:
                plate_x = center[0] - obj["size"]
                plate_y = center[1] + obj["size"] + 10
                cv2.rectangle(frame, 
                            (plate_x, plate_y), 
                            (plate_x + obj["size"] * 2, plate_y + 20),
                            (255, 255, 255), -1)
                cv2.putText(frame, "ABC123", (plate_x + 5, plate_y + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Добавляем текст с номером кадра
        cv2.putText(frame, f"Frame: {frame_num}/{total_frames}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print(f"✅ Демо-видео создано: {output_path}")
    print(f"   Параметры: {duration_sec} сек, {fps} FPS, {total_frames} кадров")
    return output_path


def run_demo():
    """Запуск полной демонстрации."""
    
    print("=" * 60)
    print("🎬 ДЕМОНСТРАЦИЯ АНОНИМИЗАТОРА ВИДЕО")
    print("=" * 60)
    
    # Создаем временную директорию для демо
    demo_dir = Path("demo_output")
    demo_dir.mkdir(exist_ok=True)
    
    input_video = str(demo_dir / "demo_input.mp4")
    output_video = str(demo_dir / "demo_output.mp4")
    
    # Шаг 1: Создание тестового видео
    print("\n📹 Шаг 1: Создание тестового видео...")
    create_demo_video(input_video, duration_sec=5, fps=30)
    
    # Шаг 2: Инициализация анонимизатора
    print("\n🔧 Шаг 2: Инициализация анонимизатора...")
    
    # Проверяем наличие модели
    model_path = "yolov8n.pt"
    if not Path(model_path).exists():
        model_path = "models/yolov8n.pt"
    
    anonymizer = VideoAnonymizer(
        face_model=model_path,
        conf_threshold=0.3,
        blur_type="gaussian",
        blur_kernel=31,
        device="auto",
        use_memory_tracker=True,
        memory_frames=5
    )
    
    # Шаг 3: Обработка
    print("\n🚀 Шаг 3: Обработка видео...")
    start_time = time.time()
    
    stats = anonymizer.process_video(
        input_video,
        output_video,
        use_tracking=True,
        show_progress=True
    )
    
    elapsed = time.time() - start_time
    
    # Шаг 4: Результаты
    print("\n" + "=" * 60)
    print("📊 РЕЗУЛЬТАТЫ")
    print("=" * 60)
    print(f"Входной файл:     {input_video}")
    print(f"Выходной файл:    {output_video}")
    print(f"Обработано:       {stats['processed_frames']} кадров")
    print(f"Всего детекций:   {stats['total_detections']}")
    print(f"Скорость:         {stats['processing_fps']:.1f} FPS")
    print(f"Устройство:       {stats['device'].upper()}")
    print(f"Время обработки:  {elapsed:.1f} сек")
    print("=" * 60)
    
    print("\n💡 Для просмотра результатов:")
    print(f"   Вход:  {Path(input_video).absolute()}")
    print(f"   Выход: {Path(output_video).absolute()}")
    
    # Предложение удалить временные файлы
    print("\n🧹 Очистка:")
    response = input("   Удалить демо-файлы? (y/n): ").strip().lower()
    if response == 'y':
        import shutil
        shutil.rmtree(demo_dir)
        print("   ✅ Временные файлы удалены")
    else:
        print(f"   📁 Файлы сохранены в: {demo_dir.absolute()}")


if __name__ == "__main__":
    run_demo()
