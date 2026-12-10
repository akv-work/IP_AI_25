"""Лабораторная работа 4, вариант 12: трекинг объектов детектором YOLO12m из ЛР3 (Rock-Paper-Scissors).
Алгоритмы: BoT-SORT и ByteTrack (Ultralytics). Запускается серия экспериментов с разными параметрами
конфигурационных файлов, для каждого считаются простые метрики и сохраняется видео с треками.

Использование:  python lab4_track.py путь/к/видео.mp4 [путь/к/best.pt]
"""
import sys, glob, os, time, csv
from collections import defaultdict
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ---------- веса детектора из ЛР3 ----------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)                       # работаем в папке скрипта, как бы он ни был запущен

VIDEO = ""   # <-- можно вписать имя видео сюда, например "rps.mp4" (иначе возьмётся первый .mp4 в папке)

if len(sys.argv) > 1:
    video = sys.argv[1]
elif VIDEO:
    video = VIDEO
else:
    mp4 = sorted(glob.glob("*.mp4") + glob.glob("*.avi") + glob.glob("*.mov") + glob.glob("*.mkv"))
    if not mp4:
        sys.exit("Видео не найдено. Положите видео (.mp4) в папку со скриптом "
                 "или впишите имя файла в переменную VIDEO в начале lab4_track.py")
    video = mp4[0]

if len(sys.argv) > 2:
    weights = sys.argv[2]
else:
    found = glob.glob("**/yolo12m_rps*/weights/best.pt", recursive=True)
    if not found:   # на случай, если ЛР3 лежит в соседней папке (например, ..\lab_3)
        found = glob.glob(os.path.join("..", "lab_3", "**", "yolo12m_rps*", "weights", "best.pt"), recursive=True)
    if not found:
        sys.exit("best.pt не найден: укажите путь к весам вторым аргументом, "
                 "например: python lab4_track.py video.mp4 ..\\lab_3\\runs\\detect\\runs_lab3\\yolo12m_rps\\weights\\best.pt")
    weights = max(found, key=os.path.getmtime)
print("Веса:", weights, "| Видео:", video)

# ---------- конфигурационные файлы трекеров (значения по умолчанию Ultralytics + изменения) ----------
BOT = dict(tracker_type="botsort", track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
           track_buffer=30, match_thresh=0.8, fuse_score=True, gmc_method="sparseOptFlow",
           proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False)
BYTE = dict(tracker_type="bytetrack", track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
            track_buffer=30, match_thresh=0.8, fuse_score=True)

# (название, базовый конфиг, изменённые параметры, сохранять видео)
EXPERIMENTS = [
    ("ByteTrack default",       BYTE, {}, True),
    ("BoT-SORT default",        BOT,  {}, True),
    ("ByteTrack buffer=90",     BYTE, {"track_buffer": 90}, False),
    ("ByteTrack high_thresh=0.5", BYTE, {"track_high_thresh": 0.5, "new_track_thresh": 0.5}, False),
    ("ByteTrack match=0.6",     BYTE, {"match_thresh": 0.6}, False),
    ("BoT-SORT buffer=90",      BOT,  {"track_buffer": 90}, False),
    ("BoT-SORT gmc=none",       BOT,  {"gmc_method": "none"}, False),
    ("BoT-SORT match=0.6",      BOT,  {"match_thresh": 0.6}, False),
]

os.makedirs("trackers_cfg", exist_ok=True)


def write_cfg(name, base, changes):
    cfg = {**base, **changes}
    path = os.path.join("trackers_cfg", name.replace(" ", "_").replace("=", "") + ".yaml")
    with open(path, "w", encoding="utf-8") as f:
        for k, v in cfg.items():
            f.write(f"{k}: {str(v).lower() if isinstance(v, bool) else v}\n")
    return path


rows = []
for name, base, changes, save in EXPERIMENTS:
    cfg_path = write_cfg(name, base, changes)
    model = YOLO(weights)                       # новая модель на каждый эксперимент (чистое состояние трекера)
    lengths = defaultdict(int)                  # id -> число кадров, где объект виден
    frames = 0
    t0 = time.time()
    for r in model.track(source=video, tracker=cfg_path, conf=0.25, stream=True, verbose=False,
                         save=save, project="runs_lab4", name=name.replace(" ", "_"), exist_ok=True):
        frames += 1
        if r.boxes.id is not None:
            for i in r.boxes.id.int().tolist():
                lengths[i] += 1
    dt = time.time() - t0
    n_ids = len(lengths)
    short = sum(1 for v in lengths.values() if v < 15)       # "обрывки" треков короче 15 кадров
    mean_len = sum(lengths.values()) / n_ids if n_ids else 0
    rows.append([name, base["tracker_type"], str(changes) if changes else "по умолчанию",
                 n_ids, short, round(mean_len, 1), round(frames / dt, 1)])
    print(f"{name:28s} ID: {n_ids:4d}  коротких: {short:4d}  ср.длина: {mean_len:6.1f}  FPS: {frames/dt:5.1f}")

# ---------- таблица и график ----------
with open("tracking_results.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Эксперимент", "Трекер", "Параметры", "Уникальных ID", "Коротких треков", "Ср. длина трека", "FPS"])
    w.writerows(rows)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh([r[0] for r in rows], [r[3] for r in rows])
ax.set_xlabel("число уникальных ID (меньше – меньше обрывов треков при том же числе объектов)")
ax.invert_yaxis()
plt.savefig("tracking_results.png", dpi=150, bbox_inches="tight")
print("Готово: tracking_results.csv, tracking_results.png, видео в runs_lab4/")
