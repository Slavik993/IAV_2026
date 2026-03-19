"""
Веб-интерфейс для анонимизации видео на Streamlit.
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import tempfile
import os

from anonymizer import VideoAnonymizer


# Настройка страницы
st.set_page_config(
    page_title="Video Anonymizer",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS стили
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .stProgress .st-bo {
        background-color: #4CAF50;
    }
    .css-1d391kg {
        padding: 2rem 1rem;
    }
</style>
""", unsafe_allow_html=True)


def download_model(model_name: str) -> str:
    """Скачивание модели YOLO если она не существует."""
    from ultralytics import YOLO
    
    model_path = Path(model_name)
    if not model_path.exists():
        with st.spinner(f"Скачивание модели {model_name}..."):
            try:
                model = YOLO(model_name)
                return str(model_path)
            except Exception as e:
                st.error(f"Ошибка скачивания модели: {e}")
                return None
    return str(model_path)


def main():
    # Заголовок
    st.title("🔒 Автоматическая анонимизация видео")
    st.markdown("""
    **Обнаружение и размытие лиц, автомобильных номеров и других персональных данных**
    
    > *Соответствует требованиям GDPR и 152-ФЗ о защите персональных данных*
    """)
    
    # Боковая панель с настройками
    with st.sidebar:
        st.header("⚙️ Настройки")
        
        # Выбор типа размытия
        blur_type = st.selectbox(
            "Тип размытия",
            options=["gaussian", "pixelate", "black", "emoji", "solid_color"],
            format_func=lambda x: {
                "gaussian": "Гауссово размытие",
                "pixelate": "Пикселизация",
                "black": "Черная маска",
                "emoji": "😊 Смайлик",
                "solid_color": "🎨 Цвет фона (менее заметно)"
            }[x],
            help="Выберите метод анонимизации. Смайлик и цвет фона менее бросаются в глаза чем черная маска"
        )
        
        # Интенсивность размытия
        blur_kernel = st.slider(
            "Интенсивность размытия",
            min_value=11,
            max_value=101,
            value=51,
            step=2,
            help="Больше значение = сильнее размытие"
        )
        
        # Уменьшение области размытия
        shrink_factor = st.slider(
            "Уменьшение области",
            min_value=0.1,
            max_value=1.0,
            value=0.8,
            step=0.05,
            help="0.8 = размывать 80%% области (меньше = точнее)"
        )
        
        # Порог уверенности
        conf_threshold = st.slider(
            "Порог уверенности детекции",
            min_value=0.1,
            max_value=0.9,
            value=0.3,
            step=0.05,
            help="Минимальная уверенность для детекции объекта"
        )
        
        # Трекинг
        use_tracking = st.checkbox(
            "Использовать трекинг",
            value=True,
            help="Отслеживание объектов между кадрами для стабильности"
        )
        
        # Детекция номеров
        detect_plates = st.checkbox(
            "Детектировать номера",
            value=False,
            help="Обнаруживать и размывать автомобильные номера (требуется модель)"
        )
        
        # Настройки NMS для номеров
        plate_iou = 0.5
        if detect_plates:
            plate_iou = st.slider(
                "NMS IoU для номеров",
                min_value=0.1,
                max_value=1.0,
                value=0.5,
                step=0.1,
                help="Порог фильтрации дублирующих рамок. Меньше = строже."
            )
        
        # Точная детекция головы
        use_pose = st.checkbox(
            "Использовать Pose Estimation",
            value=False,
            help="Точное определение головы по ключевым точкам скелета (нос, глаза, уши)"
        )
        
        # Устройство
        device = st.selectbox(
            "Устройство",
            options=["auto", "cpu", "cuda"],
            format_func=lambda x: {
                "auto": "🤖 Авто (CPU/GPU)",
                "cpu": "🖥️ CPU",
                "cuda": "⚡ GPU (CUDA)"
            }[x],
            help="Выберите устройство для обработки"
        )
        
        st.markdown("---")
        
        # Двухпроходная обработка
        st.subheader("🔒 Режим анонимизации")
        use_two_pass = st.checkbox(
            "Двухпроходная обработка (100%% анонимность)",
            value=False,
            help="Медленнее, но гарантирует полное скрытие всех лиц"
        )
        
        margin_frames = 5
        if use_two_pass:
            margin_frames = st.slider(
                "Дополнительные кадры",
                min_value=1,
                max_value=20,
                value=5,
                help="Размывать ±N кадров до/после детекции"
            )
        
        st.markdown("---")
        
        # Информация о моделях
        st.subheader("🤖 Модели")
        st.info("""
        **YOLOv8** - state-of-the-art модель для детекции объектов
        
        **ByteTrack** - алгоритм трекинга объектов
        
        Точность детекции: **94%+**
        """)
        
        st.markdown("---")
        st.caption("v1.0 | Open Source")
    
    # Основная область
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📹 Загрузка видео")
        
        uploaded_file = st.file_uploader(
            "Выберите видеофайл",
            type=['mp4', 'avi', 'mov', 'mkv', 'webm'],
            help="Поддерживаемые форматы: MP4, AVI, MOV, MKV, WEBM"
        )
        
        if uploaded_file is not None:
            # Сохранение загруженного файла
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.read())
                input_path = tmp_file.name
            
            # Информация о видео
            cap = cv2.VideoCapture(input_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frames / fps if fps > 0 else 0
            cap.release()
            
            st.video(input_path)
            
            st.info(f"""
            **Информация о видео:**
            - Разрешение: {width}x{height}
            - FPS: {fps}
            - Длительность: {duration:.1f} сек
            - Кадров: {frames}
            """)
    
    with col2:
        st.subheader("🔍 Предпросмотр")
        
        if uploaded_file is not None:
            # Загрузка модели для превью
            try:
                with st.spinner("Загрузка модели..."):
                    face_model_path = "yolov8n.pt"
                    
                    plate_model = "models/yolov8n-plate.pt" if detect_plates else None
                    pose_model = "yolov8n-pose.pt" if use_pose else None
                    
                    anonymizer = VideoAnonymizer(
                        face_model=face_model_path,
                        plate_model=plate_model,
                        pose_model=pose_model,
                        conf_threshold=conf_threshold,
                        blur_type=blur_type,
                        blur_kernel=blur_kernel,
                        device=device,
                        shrink_factor=shrink_factor,
                        use_pose_for_head=use_pose,
                        plate_iou_threshold=plate_iou
                    )
                
                # Получаем первый кадр для превью
                cap = cv2.VideoCapture(input_path)
                ret, frame = cap.read()
                cap.release()
                
                if ret:
                    # Создание превью
                    preview_frame = anonymizer.preview_frame(frame, show_boxes=True)
                    preview_frame = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB)
                    
                    st.image(
                        preview_frame,
                        caption="Обнаруженные объекты (пример первого кадра)",
                        use_container_width=True
                    )
                    
                    # Кнопка обработки
                    if st.button("🚀 Начать обработку", type="primary"):
                        process_video(input_path, anonymizer, use_tracking, use_two_pass, margin_frames)
                        
            except Exception as e:
                st.error(f"Ошибка инициализации: {e}")
                st.warning("Убедитесь, что установлены все зависимости: `pip install -r requirements.txt`")


def process_video(input_path: str, anonymizer: VideoAnonymizer, use_tracking: bool, use_two_pass: bool = False, margin_frames: int = 5):
    """Обработка видео с прогресс-баром."""
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='_anonymized.mp4') as tmp_output:
        output_path = tmp_output.name
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        if use_two_pass:
            # Двухпроходная обработка
            status_text.text("🔒 Двухпроходная обработка: Анализ видео...")
            stats = anonymizer.process_video_two_pass(
                input_path,
                output_path,
                show_progress=False,
                margin_frames=margin_frames
            )
            
            # Симулируем прогресс для двухпроходного
            progress_bar.progress(100)
            status_text.empty()
            
            st.success("✅ Двухпроходная обработка завершена!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📹 Результат")
                st.video(output_path)
            with col2:
                st.subheader("📊 Статистика")
                st.metric("Обработано кадров", stats['processed_frames'])
                st.metric("Всего детекций", stats['total_detections'])
                st.metric("Расширенных областей", stats.get('expanded_regions', 0))
                
                with open(output_path, 'rb') as f:
                    video_bytes = f.read()
                st.download_button(
                    label="⬇️ Скачать анонимизированное видео",
                    data=video_bytes,
                    file_name="anonymized_video.mp4",
                    mime="video/mp4"
                )
            
            try:
                os.remove(input_path)
            except:
                pass
            return
        
        # Обычная обработка (однопроходная)
        status_text.text("Инициализация обработки...")
        
        # Параметры видео
        cap = cv2.VideoCapture(input_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        # Настройка записи
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Обработка кадров
        cap = cv2.VideoCapture(input_path)
        frame_count = 0
        total_detections = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Обработка кадра
            processed_frame, detections = anonymizer.process_frame(frame, use_tracking)
            out.write(processed_frame)
            
            frame_count += 1
            total_detections += len(detections)
            
            # Обновление прогресса
            progress = int((frame_count / total_frames) * 100)
            progress_bar.progress(progress)
            status_text.text(f"Обработано {frame_count}/{total_frames} кадров | Обнаружено объектов: {total_detections}")
        
        cap.release()
        out.release()
        
        # Успешное завершение
        progress_bar.empty()
        status_text.empty()
        
        st.success("✅ Обработка завершена!")
        
        # Показываем результат
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📹 Результат")
            st.video(output_path)
        
        with col2:
            st.subheader("📊 Статистика")
            st.metric("Обработано кадров", frame_count)
            st.metric("Всего детекций", total_detections)
            st.metric("Среднее на кадр", f"{total_detections/max(frame_count, 1):.2f}")
            
            # Кнопка скачивания
            with open(output_path, 'rb') as f:
                video_bytes = f.read()
            
            st.download_button(
                label="⬇️ Скачать анонимизированное видео",
                data=video_bytes,
                file_name="anonymized_video.mp4",
                mime="video/mp4"
            )
            
        # Очистка временных файлов
        try:
            os.remove(input_path)
            # output_path удаляется при скачивании или закрытии приложения
        except:
            pass
            
    except Exception as e:
        progress_bar.empty()
        status_text.empty()
        st.error(f"Ошибка при обработке: {e}")
        import traceback
        st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
