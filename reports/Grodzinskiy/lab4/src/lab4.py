import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
LAB3 = ROOT.parent / "lab3"
WEIGHTS = LAB3 / "runs" / "train" / "weights" / "best.pt"
VIDEO = ROOT / "cats.mp4"


def video_path():
    if VIDEO.exists():
        return VIDEO


def track(source, tracker_cfg="bytetrack.yaml"):
    model = YOLO(str(WEIGHTS if WEIGHTS.exists() else "yolo11s.pt"))
    tracks = defaultdict(list)
    counts = []
    writer = None
    mid = None
    for i, r in enumerate(
        model.track(
            str(source), persist=True, stream=True, tracker=tracker_cfg,
            device="mps", conf=0.25,
        )
    ):
        n = 0
        if r.boxes is not None and r.boxes.id is not None:
            for tid, box, c in zip(
                r.boxes.id.int().tolist(),
                r.boxes.xyxy.cpu().tolist(),
                r.boxes.cls.int().tolist(),
            ):
                tracks[int(tid)].append(
                    (i, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, int(c))
                )
                n += 1
        counts.append(n)
        frame = r.plot()
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(
                str(ROOT / f"tracked_{tracker_cfg.split('.')[0]}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h),
            )
        writer.write(frame)
        if mid is None and n:
            mid = frame
    if writer:
        writer.release()
    if mid is not None:
        cv2.imwrite(str(ROOT / f"preview_{tracker_cfg.split('.')[0]}.png"), mid)
    return tracks, counts


def plots(tracks, counts, tag="bytetrack"):
    # Траектории котов
    plt.figure(figsize=(8, 5))
    for pts in tracks.values():
        plt.plot([p[1] for p in pts], [p[2] for p in pts], linewidth=1)
    plt.gca().invert_yaxis()
    plt.xlabel("x, px")
    plt.ylabel("y, px")
    plt.title(f"Траектории котов (YOLO11s + {tag})")
    plt.tight_layout()
    plt.savefig(ROOT / f"trajectories_{tag}.png")
    plt.close()

    # Количество отслеживаемых котов по кадрам
    plt.figure(figsize=(8, 4))
    plt.plot(counts)
    plt.xlabel("кадр")
    plt.ylabel("число котов")
    plt.title(f"Количество отслеживаемых котов ({tag})")
    plt.tight_layout()
    plt.savefig(ROOT / f"counts_{tag}.png")
    plt.close()

    # Длительность треков
    plt.figure(figsize=(8, 4))
    plt.hist([len(v) for v in tracks.values()] or [0], bins=12)
    plt.xlabel("длина трека, кадры")
    plt.ylabel("число треков")
    plt.title(f"Длительность треков котов ({tag})")
    plt.tight_layout()
    plt.savefig(ROOT / f"track_lengths_{tag}.png")
    plt.close()


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else video_path()
    results = []
    for tracker_cfg, tag in [("bytetrack.yaml", "bytetrack"), ("botsort.yaml", "botsort")]:
        print(f"\n=== Трекер: {tag} ===")
        tracks, counts = track(src, tracker_cfg)
        plots(tracks, counts, tag)
        line = (
            f"[{tag}] tracks={len(tracks)} frames={len(counts)} "
            f"max_objects={max(counts) if counts else 0} "
            f"mean_objects={sum(counts) / len(counts) if counts else 0:.2f}"
        )
        print(line)
        results.append(line)

    (ROOT / "metrics.txt").write_text("\n".join(results) + "\n")