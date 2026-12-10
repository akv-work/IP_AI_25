"""Лабораторная работа 3, вариант 12: детектор YOLO12m, датасет Rock-Paper-Scissors (Roboflow, v14).

Подготовка датасета:
  1. Откройте https://universe.roboflow.com/roboflow-58fyf/rock-paper-scissors-sxsw/dataset/14
  2. Download Dataset -> формат "YOLOv11" (или YOLOv8) -> скачать zip.
  3. Распакуйте в папку  rps_dataset/  (внутри должен быть data.yaml, папки train/ valid/ test/).
Установка:  pip install ultralytics   (нужна версия с поддержкой YOLO12, >= 8.3.78)
"""
from ultralytics import YOLO

DATA = "rps_dataset/data.yaml"

if __name__ == "__main__":
    model = YOLO("yolo12m.pt")            # предобученные веса YOLO12m (скачаются автоматически)
    # Более длительное обучение: 15 эпох, вся обучающая выборка (около 45 минут на RTX 3060 - оценка)
    model.train(data=DATA, epochs=15, imgsz=512, batch=8, workers=2,
                project="runs_lab3", name="yolo12m_rps", exist_ok=True)

    # оценка на тестовой выборке (mAP)
    best = YOLO(str(model.trainer.best))   # путь к лучшим весам определяется автоматически
    print("Лучшие веса:", model.trainer.best)
    m = best.val(data=DATA, split="test")
    print(f"mAP50    = {m.box.map50:.4f}")
    print(f"mAP50-95 = {m.box.map:.4f}")
    print(f"precision = {m.box.mp:.4f}, recall = {m.box.mr:.4f}")
    # графики (results.png - кривые ошибок, confusion_matrix.png и др.) лежат в папке запуска (см. строку "Results saved to" в выводе)
