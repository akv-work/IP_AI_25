import os
import time
import tkinter as tk
from tkinter import filedialog

import cv2
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

MODEL_PATH = 'best.pt'
OUTPUT_DIR = 'outputs'
PLOT_PATH = 'tracking_comparison.png'

IMGSZ = 320
CONF = 0.25
VID_STRIDE = 2
MAX_FRAMES = 120

CONFIGS = [
    ('BoT-SORT (default)', 'botsort_default.yaml', 'botsort_default.mp4'),
    ('BoT-SORT (tuned)', 'botsort_tuned.yaml', 'botsort_tuned.mp4'),
    ('ByteTrack (default)', 'bytetrack_default.yaml', 'bytetrack_default.mp4'),
    ('ByteTrack (tuned)', 'bytetrack_tuned.yaml', 'bytetrack_tuned.mp4'),
]


def choose_video():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    file_path = filedialog.askopenfilename(
        title='Выбери видео с котами для трекинга',
        filetypes=[('Видео', '*.mp4 *.avi *.mov *.mkv'), ('Все файлы', '*.*')]
    )
    root.destroy()
    return file_path


def run_tracker(video_path, tracker_yaml, out_video_path, device):
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Не удалось открыть видео: {video_path}')

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_out = max(1.0, fps_in / VID_STRIDE)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_video_path, fourcc, fps_out, (width, height))

    unique_ids = set()
    total_boxes = 0
    processed = 0
    frame_idx = 0
    sample_frame_rgb = None
    target_sample_idx = MAX_FRAMES // 3

    t_start = time.time()

    while processed < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if (frame_idx - 1) % VID_STRIDE != 0:
            continue

        results = model.track(
            source=frame,
            persist=True,
            tracker=tracker_yaml,
            imgsz=IMGSZ,
            conf=CONF,
            device=device,
            verbose=False
        )

        res = results[0]
        annotated_bgr = res.plot()
        writer.write(annotated_bgr)

        if res.boxes is not None and res.boxes.id is not None:
            ids = res.boxes.id.int().cpu().tolist()
            unique_ids.update(ids)
            total_boxes += len(ids)

        if processed == target_sample_idx or (sample_frame_rgb is None and res.boxes is not None and len(res.boxes) > 0):
            sample_frame_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        processed += 1

    elapsed = time.time() - t_start
    cap.release()
    writer.release()

    avg_fps = processed / elapsed if elapsed > 0 else 0.0
    avg_dets = total_boxes / processed if processed > 0 else 0.0

    return {
        'frames': processed,
        'unique_ids': len(unique_ids),
        'avg_dets': avg_dets,
        'fps': avg_fps,
        'sample_rgb': sample_frame_rgb,
    }


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f'Не найден файл весов {MODEL_PATH} (перенеси его из ЛР 3).')

    video_path = choose_video()
    if not video_path:
        print('Видео не выбрано.')
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = 0 if torch.cuda.is_available() else 'cpu'

    summary = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for idx, (title, yaml_file, out_name) in enumerate(CONFIGS):
        print(f'Запуск: {title}...')
        out_path = os.path.join(OUTPUT_DIR, out_name)
        stats = run_tracker(video_path, yaml_file, out_path, device)
        summary.append((title, stats))

        if stats['sample_rgb'] is not None:
            axes[idx].imshow(stats['sample_rgb'])
        axes[idx].set_title(
            f"{title}\nУникальных ID: {stats['unique_ids']} | FPS: {stats['fps']:.1f}",
            fontsize=10,
            fontweight='bold'
        )
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f'\nСравнительный кадр сохранён в {PLOT_PATH}')
    plt.show()

    print('\n--- Итоговое сравнение ---')
    for title, s in summary:
        print(
            f'{title:22s} | Кадров: {s["frames"]:3d} | '
            f'Уникальных ID: {s["unique_ids"]:2d} | '
            f'Сред. объектов/кадр: {s["avg_dets"]:.2f} | '
            f'FPS: {s["fps"]:.2f}'
        )


if __name__ == '__main__':
    main()