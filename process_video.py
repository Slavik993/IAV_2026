"""
Скрипт для обработки видео из командной строки.
Пример использования:
    python process_video.py input.mp4 output.mp4 --blur-type gaussian --conf 0.3
"""

import argparse
import sys
from pathlib import Path
from anonymizer import VideoAnonymizer


def main():
    parser = argparse.ArgumentParser(
        description="Автоматическая анонимизация видео - размытие лиц и номеров",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  %(prog)s input.mp4 output.mp4
  %(prog)s input.mp4 output.mp4 --blur-type pixelate --kernel 31
  %(prog)s input.mp4 output.mp4 --no-tracking --conf 0.5
  %(prog)s input.mp4 output.mp4 --model models/yolov8s-face.pt
  %(prog)s input.mp4 output.mp4 -p models/yolov8n-plate.pt  # + номера
  %(prog)s input.mp4 output.mp4 --device cuda  # GPU ускорение
  %(prog)s input.mp4 output.mp4 --use-pose  # Точная детекция головы
  %(prog)s input.mp4 output.mp4 -p models/plate.pt --plate-iou 0.3  # Настройка NMS
        """
    )
    
    # Обязательные аргументы
    parser.add_argument(
        "input",
        help="Путь к входному видео"
    )
    parser.add_argument(
        "output",
        help="Путь для сохранения результата"
    )
    
    # Опциональные аргументы
    parser.add_argument(
        "--model", "-m",
        default="yolov8n.pt",
        help="Путь к модели YOLO (default: yolov8n.pt)"
    )
    parser.add_argument(
        "--plate-model", "-p",
        default=None,
        help="Путь к модели для детекции номеров (default: None)"
    )
    parser.add_argument(
        "--use-pose",
        action="store_true",
        help="Использовать Pose Estimation для точной детекции головы (требует yolov8-pose)"
    )
    parser.add_argument(
        "--plate-iou",
        type=float,
        default=0.5,
        help="Порог IoU для NMS номеров 0.1-1.0 (default: 0.5). Меньше = строже фильтрация"
    )
    parser.add_argument(
        "--blur-type", "-b",
        choices=["gaussian", "pixelate", "black", "emoji", "solid_color"],
        default="gaussian",
        help="Тип размытия: gaussian, pixelate, black, emoji, solid_color (default: gaussian)"
    )
    parser.add_argument(
        "--kernel", "-k",
        type=int,
        default=51,
        help="Размер ядра размытия, нечетное число (default: 51)"
    )
    parser.add_argument(
        "--shrink", "-s",
        type=float,
        default=0.8,
        help="Уменьшение области размытия 0.1-1.0 (default: 0.8 = 80%%)"
    )
    parser.add_argument(
        "--conf", "-c",
        type=float,
        default=0.3,
        help="Порог уверенности детекции 0.0-1.0 (default: 0.3)"
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="Отключить трекинг объектов"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default="auto",
        help="Устройство для инференса (default: auto)"
    )
    parser.add_argument(
        "--two-pass", "-2p",
        action="store_true",
        help="Двухпроходная обработка для 100%% анонимизации (медленнее, но надежнее)"
    )
    parser.add_argument(
        "--margin", "-m",
        type=int,
        default=5,
        help="Дополнительные кадры размытия до/после детекции (default: 5, используется с --two-pass)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Тихий режим без прогресс-бара"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Создать превью первого кадра и выйти"
    )
    
    args = parser.parse_args()
    
    # Проверка входного файла
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Ошибка: Файл не найден: {args.input}")
        sys.exit(1)
    
    # Проверка и создание директории для выхода
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Корректировка размера ядра
    kernel = args.kernel if args.kernel % 2 == 1 else args.kernel + 1
    
    print("=" * 50)
    print("🔒 АНОНИМИЗАТОР ВИДЕО")
    print("=" * 50)
    print(f"Входной файл:  {input_path.absolute()}")
    print(f"Выходной файл: {output_path.absolute()}")
    print(f"Модель лиц:    {args.model}")
    print(f"Модель номеров: {args.plate_model if args.plate_model else 'НЕТ'}")
    print(f"Pose детекция:   {'ВКЛ' if args.use_pose else 'ВЫКЛ'}")
    if args.plate_model:
        print(f"Plate NMS IoU:   {args.plate_iou}")
    print(f"Тип размытия:  {args.blur_type}")
    print(f"Ядро размытия: {kernel}")
    print(f"Уменьшение:    {args.shrink}")
    print(f"Порог conf:    {args.conf}")
    print(f"Трекинг:       {'ВЫКЛ' if args.no_tracking else 'ВКЛ'}")
    print(f"Двухпроходная: {'ВКЛ' if args.two_pass else 'ВЫКЛ'}")
    if args.two_pass:
        print(f"Мargin кадров: {args.margin}")
    print(f"Устройство:    {args.device}")
    print("=" * 50)
    
    try:
        # Инициализация анонимизатора
        print("\n🔄 Загрузка модели...")
        pose_model = "yolov8n-pose.pt" if args.use_pose else None
        anonymizer = VideoAnonymizer(
            face_model=args.model,
            plate_model=args.plate_model,
            pose_model=pose_model,
            conf_threshold=args.conf,
            blur_type=args.blur_type,
            blur_kernel=kernel,
            device=args.device,
            shrink_factor=args.shrink,
            use_pose_for_head=args.use_pose,
            plate_iou_threshold=args.plate_iou
        )
        print("✅ Модель загружена")
        
        # Режим превью
        if args.preview:
            import cv2
            cap = cv2.VideoCapture(str(input_path))
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                preview = anonymizer.preview_frame(frame)
                preview_path = output_path.parent / f"{output_path.stem}_preview.jpg"
                cv2.imwrite(str(preview_path), preview)
                print(f"✅ Превью сохранено: {preview_path}")
            else:
                print("❌ Не удалось прочитать видео")
                sys.exit(1)
            return
        
        # Обработка видео
        print("\n🎬 Начало обработки...")
        
        if args.two_pass:
            # Двухпроходная обработка для 100% анонимизации
            stats = anonymizer.process_video_two_pass(
                str(input_path),
                str(output_path),
                show_progress=not args.quiet,
                margin_frames=args.margin
            )
        else:
            # Обычная обработка
            stats = anonymizer.process_video(
                str(input_path),
                str(output_path),
                use_tracking=not args.no_tracking,
                show_progress=not args.quiet
            )
        
        print("\n" + "=" * 50)
        print("✅ ОБРАБОТКА ЗАВЕРШЕНА")
        print("=" * 50)
        print(f"Обработано кадров: {stats['processed_frames']}/{stats['total_frames']}")
        print(f"Всего детекций:    {stats['total_detections']}")
        print(f"Длительность:      {stats['video_duration']:.1f} сек")
        print(f"Среднее на кадр:   {stats['total_detections']/max(stats['processed_frames'], 1):.2f}")
        print(f"\nРезультат: {output_path.absolute()}")
        
    except FileNotFoundError as e:
        print(f"\n❌ Ошибка: {e}")
        print("\n💡 Совет: Запустите setup_models.py для скачивания моделей:")
        print("   python setup_models.py")
        sys.exit(1)
        
    except Exception as e:
        print(f"\n❌ Ошибка при обработке: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
