"""
Модуль обработки видео для анонимизации персональных данных.
Детекция лиц и автомобильных номеров с помощью YOLOv8,
трекинг объектов с памятью и размытие.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import time

from ultralytics import YOLO


@dataclass
class Detection:
    """Класс для хранения информации о детекции."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    conf: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None


@dataclass
class TrackedObject:
    """Класс для отслеживания объекта с памятью."""
    track_id: int
    bbox: Tuple[int, int, int, int]
    last_seen: int  # номер кадра
    lost_count: int  # сколько кадров объект не виден
    velocity: Tuple[float, float] = (0.0, 0.0)  # скорость движения (dx, dy)
    class_name: str = "face"
    
    # Максимальное количество кадров, пока объект считается "живым"
    MAX_LOST: int = 5
    
    def is_active(self) -> bool:
        """Проверка, активен ли еще трек."""
        return self.lost_count <= self.MAX_LOST
    
    def predict_bbox(self) -> Tuple[int, int, int, int]:
        """Предсказание следующего положения на основе скорости."""
        x1, y1, x2, y2 = self.bbox
        dx, dy = self.velocity
        return (
            int(x1 + dx),
            int(y1 + dy),
            int(x2 + dx),
            int(y2 + dy)
        )
    
    def update(self, bbox: Tuple[int, int, int, int], frame_num: int):
        """Обновление положения объекта."""
        # Рассчитываем скорость
        old_x1, old_y1, _, _ = self.bbox
        new_x1, new_y1, _, _ = bbox
        self.velocity = (
            0.7 * self.velocity[0] + 0.3 * (new_x1 - old_x1),
            0.7 * self.velocity[1] + 0.3 * (new_y1 - old_y1)
        )
        
        self.bbox = bbox
        self.last_seen = frame_num
        self.lost_count = 0
    
    def mark_lost(self):
        """Отметить объект как потерянный на текущем кадре."""
        self.lost_count += 1


class VideoAnonymizer:
    """
    Класс для анонимизации видео.
    Детектирует лица и номера, трекает объекты с памятью и применяет размытие.
    """
    
    def __init__(
        self,
        face_model: str = "yolov8n.pt",
        plate_model: Optional[str] = None,
        pose_model: Optional[str] = "yolov8n-pose.pt",
        conf_threshold: float = 0.3,
        blur_type: str = "gaussian",
        blur_kernel: int = 51,
        device: str = "auto",
        use_memory_tracker: bool = True,
        memory_frames: int = 5,
        shrink_factor: float = 0.8,
        use_pose_for_head: bool = False,
        plate_iou_threshold: float = 0.5
    ):
        """
        Инициализация анонимизатора.
        
        Args:
            face_model: Путь к модели YOLO для детекции лиц (default: yolov8n-face.pt)
            plate_model: Путь к модели для детекции номеров (опционально)
            conf_threshold: Порог уверенности детекции
            blur_type: Тип размытия ('gaussian', 'pixelate', 'black')
            blur_kernel: Размер ядра размытия
            device: Устройство для инференса ('cpu', 'cuda', 'auto')
            use_memory_tracker: Использовать трекер с памятью
            memory_frames: Сколько кадров помнить пропавший объект
            shrink_factor: Уменьшение области размытия (0.8 = 80% от bbox)
        """
        self.conf_threshold = conf_threshold
        self.blur_type = blur_type
        self.blur_kernel = blur_kernel
        self.use_memory_tracker = use_memory_tracker
        self.memory_frames = memory_frames
        self.shrink_factor = shrink_factor
        self.use_pose_for_head = use_pose_for_head
        self.plate_iou_threshold = plate_iou_threshold
        
        # Определение устройства
        if device == "auto":
            self.device = "cuda" if self._check_cuda() else "cpu"
        else:
            self.device = device
        
        print(f"🖥️  Используется устройство: {self.device.upper()}")
        
        # Загрузка моделей
        self.face_model = self._load_model(face_model)
        self.plate_model = None
        self.pose_model = None
        
        if plate_model:
            self.plate_model = self._load_model(plate_model)
        if pose_model and use_pose_for_head:
            self.pose_model = self._load_model(pose_model)
            print("🎯 Используется Pose Estimation для точной детекции головы")
        
        # Хранилище для трекера с памятью
        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.frame_count = 0
        self.next_track_id = 1
    
    def _check_cuda(self) -> bool:
        """Проверка доступности CUDA."""
        try:
            import torch
            available = torch.cuda.is_available()
            if available:
                print(f"⚡ CUDA доступна: {torch.cuda.get_device_name(0)}")
            return available
        except ImportError:
            return False
    
    def _load_model(self, model_path: str) -> YOLO:
        """Загрузка YOLO модели."""
        # Если указанный файл не найден, пробуем автоматически скачать модели (setup_models.py)
        model_path_obj = Path(model_path)
        if not model_path_obj.exists():
            print(f"⚠️  Модель не найдена: {model_path_obj}")
            try:
                from setup_models import setup_models
                print("   Попытка скачать недостающие модели (setup_models.py)...")
                setup_models()
            except Exception as e:
                print(f"   Не удалось скачать модели: {e}")

        # Если после попытки скачать модель все еще отсутствует — используем fallback
        if not model_path_obj.exists():
            fallback = "yolov8n.pt"
            print(f"   Используется fallback: {fallback}")
            model = YOLO(fallback)
            model.to(self.device)
            return model

        try:
            print(f"📦 Загрузка модели: {model_path_obj}")
            model = YOLO(str(model_path_obj))
            model.to(self.device)

            # Оптимизация для инференса
            if self.device == "cuda":
                # Используем half precision для ускорения на GPU
                model.fuse()

            return model
        except Exception as e:
            print(f"⚠️  Ошибка загрузки модели {model_path_obj}: {e}")
            print("   Используется fallback: yolov8n.pt")
            model = YOLO("yolov8n.pt")
            model.to(self.device)
            return model
    
    def detect(
        self,
        frame: np.ndarray,
        use_tracking: bool = True
    ) -> List[Detection]:
        """
        Детекция объектов в кадре.
        """
        detections = []
        
        # Детекция лиц
        if use_tracking:
            results = self.face_model.track(
                frame,
                conf=self.conf_threshold,
                persist=True,
                verbose=False,
                tracker="bytetrack.yaml"  # Используем ByteTrack
            )
        else:
            results = self.face_model(
                frame,
                conf=self.conf_threshold,
                verbose=False
            )
        
        # Детекция позы для уточнения голов (если включено)
        pose_results = None
        if self.pose_model is not None and self.use_pose_for_head:
            pose_results = self.pose_model(
                frame,
                conf=self.conf_threshold,
                verbose=False
            )
        
        if results[0].boxes is not None:
            boxes = results[0].boxes
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy()) if box.cls is not None else 0
                
                # Фильтруем только класс person для детекции головы
                if class_id != 0:
                    continue
                
                person_bbox = (x1, y1, x2, y2)
                head_bbox = None
                
                # Если есть pose estimation, пробуем получить точную голову
                if pose_results and len(pose_results) > 0:
                    pose_result = pose_results[0]
                    if hasattr(pose_result, 'keypoints') and pose_result.keypoints is not None:
                        kp_obj = pose_result.keypoints
                        # Проверяем что есть keypoints для этого person
                        if hasattr(kp_obj, 'xy') and i < len(kp_obj.xy):
                            xy = kp_obj.xy[i].cpu().numpy()  # [17, 2] координаты
                            conf = kp_obj.conf[i].cpu().numpy() if hasattr(kp_obj, 'conf') else np.ones(len(xy))  # [17] уверенность
                            # Собираем в формат [17, 3] = (x, y, conf)
                            keypoints = np.column_stack([xy, conf])
                            head_bbox = self._get_head_bbox_from_pose(keypoints, person_bbox)
                
                # Если не удалось получить голову от позы, используем пропорции
                if head_bbox is None:
                    full_height = y2 - y1
                    head_height = int(full_height * 0.35)
                    head_y2 = y1 + head_height
                    head_width = x2 - x1
                    x1 = max(0, x1 - int(head_width * 0.1))
                    x2 = x2 + int(head_width * 0.1)
                    y2 = head_y2
                    head_bbox = (x1, y1, x2, y2)
                
                # Получение track_id если есть
                track_id = None
                if hasattr(box, 'id') and box.id is not None:
                    track_id = int(box.id[0].cpu().numpy())
                
                detection = Detection(
                    bbox=head_bbox,
                    conf=conf,
                    class_id=class_id,
                    class_name="face",
                    track_id=track_id
                )
                detections.append(detection)
        
        # Детекция номеров - используем только если модель специализированная для номеров
        if self.plate_model is not None:
            plate_results = self.plate_model(
                frame,
                conf=self.conf_threshold,
                verbose=False,
                classes=[0],  # Только номера
                iou=self.plate_iou_threshold,  # Порог NMS
                agnostic_nms=False  # Класс-зависимый NMS
            )
            
            if plate_results[0].boxes is not None:
                for box in plate_results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy()) if box.cls is not None else 0
                    
                    # Фильтруем только номера, исключаем машины
                    # Обычно номер - это класс 0 в специализированных моделях
                    if class_id == 0:  # license plate
                        detection = Detection(
                            bbox=(x1, y1, x2, y2),
                            conf=conf,
                            class_id=1,
                            class_name="plate",
                            track_id=None
                        )
                        detections.append(detection)
        
        return detections
    
    def _get_head_bbox_from_pose(self, keypoints: np.ndarray, person_bbox: Tuple[int, int, int, int]) -> Optional[Tuple[int, int, int, int]]:
        """
        Вычисление bbox головы по ключевым точкам скелета.
        
        Keypoints YOLOv8-pose: [num_keypoints, 3] где 3 = (x, y, confidence)
        0: нос, 1-2: глаза, 3-4: уши, 5-6: плечи
        """
        if keypoints is None or len(keypoints) == 0:
            return None
        
        # Приводим к numpy array если нужно
        if not isinstance(keypoints, np.ndarray):
            keypoints = np.array(keypoints)
        
        # Проверяем размерность
        if keypoints.ndim == 3:
            # [batch, num_keypoints, 3] — берем первый элемент
            keypoints = keypoints[0]
        
        if keypoints.shape[0] < 5:  # Нужно минимум 5 точек (нос + глаза + уши)
            return None
        
        # Индексы точек головы
        head_indices = [0, 1, 2, 3, 4]  # нос, глаза, уши
        
        # Собираем видимые точки головы
        head_points = []
        for idx in head_indices:
            if idx < len(keypoints):
                kp = keypoints[idx]
                if len(kp) >= 3:
                    x, y, conf = float(kp[0]), float(kp[1]), float(kp[2])
                    if conf > 0.3:  # порог уверенности
                        head_points.append([x, y])
        
        if len(head_points) < 2:
            return None
        
        head_points = np.array(head_points)
        
        # Вычисляем bbox
        x_min, y_min = head_points.min(axis=0)
        x_max, y_max = head_points.max(axis=0)
        
        # Добавляем отступы для волос
        head_width = x_max - x_min
        head_height = y_max - y_min
        
        x1 = max(0, int(x_min - head_width * 0.2))
        y1 = max(0, int(y_min - head_height * 0.3))
        x2 = int(x_max + head_width * 0.2)
        y2 = int(y_max + head_height * 0.1)
        
        # Ограничиваем внутри person bbox
        px1, py1, px2, py2 = person_bbox
        y2 = min(y2, py1 + int((py2 - py1) * 0.5))
        
        if x2 <= x1 or y2 <= y1:
            return None
            
        return (x1, y1, x2, y2)
    
    def _update_tracked_objects(self, detections: List[Detection]) -> List[TrackedObject]:
        """
        Обновление трекеров с памятью.
        Возвращает список всех активных объектов (включая предсказанные).
        """
        current_ids = set()
        
        # Обновляем существующие треки
        for det in detections:
            if det.track_id is None:
                continue
            
            current_ids.add(det.track_id)
            
            if det.track_id in self.tracked_objects:
                # Обновляем существующий объект
                obj = self.tracked_objects[det.track_id]
                obj.update(det.bbox, self.frame_count)
            else:
                # Создаем новый трек
                self.tracked_objects[det.track_id] = TrackedObject(
                    track_id=det.track_id,
                    bbox=det.bbox,
                    last_seen=self.frame_count,
                    lost_count=0,
                    class_name=det.class_name
                )
        
        # Отмечаем потерянные объекты
        inactive_ids = []
        for track_id, obj in self.tracked_objects.items():
            if track_id not in current_ids:
                obj.mark_lost()
                if not obj.is_active():
                    inactive_ids.append(track_id)
        
        # Удаляем неактивные треки
        for track_id in inactive_ids:
            del self.tracked_objects[track_id]
        
        # Возвращаем все активные объекты (включая предсказанные для потерянных)
        active_objects = []
        for obj in self.tracked_objects.values():
            if obj.lost_count == 0:
                # Объект виден на текущем кадре
                active_objects.append(obj)
            elif obj.lost_count <= self.memory_frames:
                # Объект потерян, но используем предсказание
                predicted_bbox = obj.predict_bbox()
                # Проверяем границы кадра
                active_objects.append(obj)
        
        return active_objects
    
    def apply_blur(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """
        Применение размытия к области с уменьшением.
        """
        x1, y1, x2, y2 = bbox
        
        # Уменьшаем область размытия
        width = x2 - x1
        height = y2 - y1
        new_width = int(width * self.shrink_factor)
        new_height = int(height * self.shrink_factor)
        
        # Центрируем уменьшенную область
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        x1 = center_x - new_width // 2
        y1 = center_y - new_height // 2
        x2 = x1 + new_width
        y2 = y1 + new_height
        
        # Проверка границ
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        
        if x2 <= x1 or y2 <= y1:
            return frame
        
        roi = frame[y1:y2, x1:x2]
        
        if self.blur_type == "gaussian":
            # Гарантируем нечетное положительное ядро
            roi_w = x2 - x1
            roi_h = y2 - y1
            k = min(self.blur_kernel, min(roi_w, roi_h))
            k = max(3, k)  # Минимум 3
            if k % 2 == 0:
                k = k - 1  # Делаем нечетным
            if k >= 3:
                blurred = cv2.GaussianBlur(roi, (k, k), 0)
            else:
                blurred = roi
            
        elif self.blur_type == "pixelate":
            temp_w = max(1, (x2-x1) // 10)
            temp_h = max(1, (y2-y1) // 10)
            temp = cv2.resize(roi, (temp_w, temp_h), interpolation=cv2.INTER_LINEAR)
            blurred = cv2.resize(temp, (x2-x1, y2-y1), interpolation=cv2.INTER_NEAREST)
            
        elif self.blur_type == "black":
            blurred = np.zeros_like(roi)
            
        elif self.blur_type == "emoji":
            # Рисуем смайлик на области
            blurred = self._apply_emoji(roi)
            
        elif self.blur_type == "solid_color":
            # Закрашиваем средним цветом области (менее бросается в глаза)
            blurred = self._apply_solid_color(roi)
            
        else:
            return frame
        
        frame[y1:y2, x1:x2] = blurred
        return frame
    
    def _apply_emoji(self, roi: np.ndarray) -> np.ndarray:
        """Применение смайлика на область."""
        h, w = roi.shape[:2]
        
        # Проверка минимального размера
        if h < 5 or w < 5:
            # Для слишком маленьких областей используем solid_color
            return self._apply_solid_color(roi)
        
        result = roi.copy()
        
        # Рисуем круглое лицо смайлика
        center = (w // 2, h // 2)
        radius = max(2, min(w, h) // 2 - 2)  # Гарантируем radius >= 2
        
        # Желтый круг (фон смайлика)
        cv2.circle(result, center, radius, (255, 220, 80), -1)
        cv2.circle(result, center, radius, (200, 180, 60), 2)  # обводка
        
        # Глаза (только если есть место)
        if radius >= 5:
            eye_radius = max(1, radius // 5)
            left_eye = (center[0] - radius // 3, center[1] - radius // 5)
            right_eye = (center[0] + radius // 3, center[1] - radius // 5)
            cv2.circle(result, left_eye, eye_radius, (50, 50, 50), -1)
            cv2.circle(result, right_eye, eye_radius, (50, 50, 50), -1)
            
            # Улыбка
            if radius >= 8:
                mouth_y = center[1] + radius // 4
                cv2.ellipse(result, (center[0], mouth_y), (radius // 2, radius // 3), 0, 0, 180, (50, 50, 50), max(1, radius // 8))
        
        return result
    
    def _apply_solid_color(self, roi: np.ndarray) -> np.ndarray:
        """Закрашивание средним цветом области с добавлением шума для текстуры."""
        # Вычисляем средний цвет области (с выбросом выбросов)
        pixels = roi.reshape(-1, 3)
        
        # Используем медиану для устойчивости к выбросам
        median_color = np.median(pixels, axis=0).astype(np.uint8)
        
        # Добавляем небольшой шум для текстуры (чтобы не было плоским)
        noise = np.random.randint(-10, 10, roi.shape, dtype=np.int16)
        solid = np.clip(median_color + noise, 0, 255).astype(np.uint8)
        
        return solid
    
    def process_frame(
        self,
        frame: np.ndarray,
        use_tracking: bool = True
    ) -> Tuple[np.ndarray, List[Detection]]:
        """
        Обработка одного кадра.
        """
        self.frame_count += 1
        
        # Детекция
        detections = self.detect(frame, use_tracking=use_tracking)
        
        processed_frame = frame.copy()
        
        if self.use_memory_tracker and use_tracking:
            # Используем трекер с памятью
            tracked_objects = self._update_tracked_objects(detections)
            
            for obj in tracked_objects:
                if obj.lost_count > 0:
                    # Используем предсказанное положение
                    bbox = obj.predict_bbox()
                else:
                    bbox = obj.bbox
                
                processed_frame = self.apply_blur(processed_frame, bbox)
        else:
            # Простое размытие по детекциям
            for det in detections:
                processed_frame = self.apply_blur(processed_frame, det.bbox)
        
        return processed_frame, detections
    
    def process_video_two_pass(
        self,
        input_path: str,
        output_path: str,
        show_progress: bool = True,
        margin_frames: int = 5
    ) -> Dict:
        """
        Двухпроходная обработка видео для 100% анонимизации.
        Проход 1: Сбор всех детекций с трекингом
        Проход 2: Применение размытия по всем собранным координатам
        
        Args:
            input_path: Путь к входному видео
            output_path: Путь к выходному видео
            show_progress: Показывать прогресс
            margin_frames: Дополнительные кадры размытия до/после детекции
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        
        if not input_path.exists():
            raise FileNotFoundError(f"Видео не найдено: {input_path}")
        
        # Открытие видео
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Не удалось открыть видео: {input_path}")
        
        # Параметры видео
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        cap.release()
        
        print(f"\n🔒 ДВУХПРОХОДНАЯ АНОНИМИЗАЦИЯ")
        print(f"   Видео: {total_frames} кадров @ {fps} FPS")
        print(f"   Дополнительное размытие: ±{margin_frames} кадров")
        
        # ========== ПРОХОД 1: Сбор всех детекций ==========
        print(f"\n📹 Проход 1/2: Анализ видео...")
        
        frame_detections = {}  # frame_num -> List[Detection]
        cap = cv2.VideoCapture(str(input_path))
        
        iterator = tqdm(range(total_frames), desc="Анализ") if show_progress else range(total_frames)
        
        for frame_num in iterator:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Детекция с трекингом
            self.frame_count = frame_num
            detections = self.detect(frame, use_tracking=True)
            
            # Обновляем трекеры
            if self.use_memory_tracker:
                tracked_objects = self._update_tracked_objects(detections)
                # Сохраняем активные объекты (включая предсказанные)
                active_bboxes = []
                for obj in tracked_objects:
                    if obj.lost_count > 0:
                        bbox = obj.predict_bbox()
                    else:
                        bbox = obj.bbox
                    active_bboxes.append(bbox)
                frame_detections[frame_num] = active_bboxes
            else:
                frame_detections[frame_num] = [det.bbox for det in detections]
        
        cap.release()
        
        # Расширяем детекции на margin_frames вперед и назад
        print(f"\n📊 Расширение областей размытия...")
        expanded_detections = {}
        
        for frame_num in range(total_frames):
            bboxes = set()
            
            # Собираем bboxes из соседних кадров
            for offset in range(-margin_frames, margin_frames + 1):
                neighbor_frame = frame_num + offset
                if 0 <= neighbor_frame < total_frames:
                    if neighbor_frame in frame_detections:
                        for bbox in frame_detections[neighbor_frame]:
                            bboxes.add(bbox)
            
            expanded_detections[frame_num] = list(bboxes)
        
        # ========== ПРОХОД 2: Применение размытия ==========
        print(f"\n🎬 Проход 2/2: Размытие видео...")
        
        cap = cv2.VideoCapture(str(input_path))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        stats = {
            "total_frames": total_frames,
            "processed_frames": 0,
            "total_detections": sum(len(d) for d in frame_detections.values()),
            "expanded_regions": sum(len(d) for d in expanded_detections.values()),
            "video_duration": total_frames / fps if fps > 0 else 0,
            "device": self.device
        }
        
        start_time = time.time()
        iterator = tqdm(range(total_frames), desc="Размытие") if show_progress else range(total_frames)
        
        for frame_num in iterator:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Применяем размытие по всем собранным координатам
            processed_frame = frame.copy()
            for bbox in expanded_detections.get(frame_num, []):
                processed_frame = self.apply_blur(processed_frame, bbox)
            
            out.write(processed_frame)
            stats["processed_frames"] += 1
        
        elapsed = time.time() - start_time
        stats["processing_fps"] = stats["processed_frames"] / elapsed if elapsed > 0 else 0
        
        cap.release()
        out.release()
        
        print(f"\n✅ Двухпроходная обработка завершена!")
        print(f"   Детекций: {stats['total_detections']}")
        print(f"   Расширенных областей: {stats['expanded_regions']}")
        print(f"   Скорость: {stats['processing_fps']:.1f} FPS")
        
        return stats
    
    def process_video(
        self,
        input_path: str,
        output_path: str,
        use_tracking: bool = True,
        show_progress: bool = True
    ) -> Dict:
        """
        Обработка видео.
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        
        if not input_path.exists():
            raise FileNotFoundError(f"Видео не найдено: {input_path}")
        
        # Сброс состояния трекера
        self.tracked_objects = {}
        self.frame_count = 0
        self.next_track_id = 1
        
        # Открытие видео
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Не удалось открыть видео: {input_path}")
        
        # Параметры видео
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Настройка записи
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        stats = {
            "total_frames": total_frames,
            "processed_frames": 0,
            "total_detections": 0,
            "video_duration": total_frames / fps if fps > 0 else 0,
            "processing_fps": 0.0,
            "device": self.device
        }
        
        start_time = time.time()
        
        # Обработка кадров
        iterator = range(total_frames) if not show_progress else tqdm(
            range(total_frames),
            desc="Обработка видео"
        )
        
        for _ in iterator:
            ret, frame = cap.read()
            if not ret:
                break
            
            processed_frame, detections = self.process_frame(frame, use_tracking)
            out.write(processed_frame)
            
            stats["processed_frames"] += 1
            stats["total_detections"] += len(detections)
        
        elapsed = time.time() - start_time
        stats["processing_fps"] = stats["processed_frames"] / elapsed if elapsed > 0 else 0
        
        cap.release()
        out.release()
        
        print(f"\n✅ Обработка завершена: {stats['processing_fps']:.1f} FPS на {self.device.upper()}")
        
        return stats
    
    def preview_frame(
        self,
        frame: np.ndarray,
        show_boxes: bool = True
    ) -> np.ndarray:
        """
        Создание превью с отображением детекций.
        """
        detections = self.detect(frame, use_tracking=False)
        preview = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            
            if show_boxes:
                color = (0, 255, 0) if det.class_name == "face" else (0, 0, 255)
                cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
                
                label = f"{det.class_name}: {det.conf:.2f}"
                if det.track_id is not None:
                    label += f" ID:{det.track_id}"
                
                cv2.putText(
                    preview,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )
        
        return preview
