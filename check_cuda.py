"""
Скрипт для проверки доступности CUDA и производительности GPU.
"""

import sys
from pathlib import Path


def check_cuda():
    """Проверка доступности CUDA."""
    print("=" * 50)
    print("🔍 ПРОВЕРКА CUDA И GPU")
    print("=" * 50)
    
    # Проверка PyTorch
    print("\n📦 PyTorch:")
    try:
        import torch
        print(f"   Версия: {torch.__version__}")
        print(f"   CUDA доступна: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"   Устройство: {torch.cuda.get_device_name(0)}")
            print(f"   Версия CUDA: {torch.version.cuda}")
            print(f"   Память GPU: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
            
            # Тест производительности
            print("\n⚡ Тест производительности:")
            x = torch.randn(1000, 1000)
            
            # CPU
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            
            import time
            t0 = time.time()
            x_cpu = x @ x.T
            cpu_time = time.time() - t0
            print(f"   CPU: {cpu_time*1000:.1f} ms")
            
            # GPU
            x_gpu = x.cuda()
            torch.cuda.synchronize()
            start.record()
            y_gpu = x_gpu @ x_gpu.T
            end.record()
            torch.cuda.synchronize()
            gpu_time = start.elapsed_time(end)
            print(f"   GPU: {gpu_time:.1f} ms")
            print(f"   Ускорение: {cpu_time*1000/gpu_time:.1f}x")
            
            return True
        else:
            print("\n❌ CUDA недоступна")
            print("   Возможные причины:")
            print("   • Нет NVIDIA GPU")
            print("   • Не установлены драйверы NVIDIA")
            print("   • PyTorch установлен без CUDA поддержки")
            print("\n💡 Для установки PyTorch с CUDA:")
            print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
            return False
            
    except ImportError:
        print("   ❌ PyTorch не установлен")
        print("   Установите: pip install torch torchvision")
        return False


def check_opencv_cuda():
    """Проверка CUDA в OpenCV."""
    print("\n📦 OpenCV CUDA:")
    try:
        import cv2
        print(f"   Версия: {cv2.__version__}")
        cuda_count = cv2.cuda.getCudaEnabledDeviceCount()
        print(f"   CUDA устройств: {cuda_count}")
        
        if cuda_count > 0:
            print("   ✅ OpenCV собран с CUDA поддержкой")
        else:
            print("   ⚠️  OpenCV без CUDA (обычная версия)")
            
    except Exception as e:
        print(f"   ❌ Ошибка: {e}")


def check_ultralytics():
    """Проверка Ultralytics."""
    print("\n📦 Ultralytics:")
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"   Версия: {ultralytics.__version__}")
        
        # Проверка устройства по умолчанию
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"   Устройство по умолчанию: {device.upper()}")
        
    except ImportError:
        print("   ❌ Ultralytics не установлен")
        print("   Установите: pip install ultralytics")


def recommend_device():
    """Рекомендации по использованию устройства."""
    print("\n" + "=" * 50)
    print("💡 РЕКОМЕНДАЦИИ")
    print("=" * 50)
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            
            if gpu_memory >= 8:
                print("✅ Рекомендуется использовать GPU (--device cuda)")
                print("   Большой объем памяти позволяет обрабатывать видео в высоком разрешении")
            elif gpu_memory >= 4:
                print("✅ Рекомендуется использовать GPU (--device cuda)")
                print("   Для видео 1080p+ может потребоваться уменьшить разрешение")
            else:
                print("⚠️  GPU доступна, но мало памяти (< 4GB)")
                print("   Для больших видео используйте CPU или уменьшите разрешение")
        else:
            print("ℹ️  Используется CPU (--device cpu)")
            print("   Для ускорения:")
            print("   1. Установите PyTorch с CUDA")
            print("   2. Используйте меньшую модель (yolov8n.pt)")
            print("   3. Уменьшите разрешение видео перед обработкой")
                
    except ImportError:
        pass


def main():
    """Главная функция проверки."""
    cuda_ok = check_cuda()
    check_opencv_cuda()
    check_ultralytics()
    recommend_device()
    
    print("\n" + "=" * 50)
    if cuda_ok:
        print("✅ CUDA готова к использованию!")
    else:
        print("⚠️  Работа будет на CPU (медленнее)")
    print("=" * 50)
    
    return 0 if cuda_ok else 1


if __name__ == "__main__":
    sys.exit(main())
