import os
import glob
import time
import requests
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from tqdm import tqdm

API_URL = "http://localhost:8000/detect"
IOU_THRESHOLD = 0.5


def iou(boxA, boxB):
    """IoU между двумя боксами"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter <= 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter)


def read_yolo_labels(label_path, w, h):
    """Загрузка GT-боксов из YOLO .txt"""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f:
            cls, x, y, bw, bh = map(float, line.strip().split())
            x_min = (x - bw / 2) * w
            y_min = (y - bh / 2) * h
            x_max = (x + bw / 2) * w
            y_max = (y + bh / 2) * h
            boxes.append([x_min, y_min, x_max, y_max])
    return boxes


def evaluate(preds, gts, iou_thr=0.5):
    """Счёт Precision, Recall, F1 при IoU=0.5"""
    tp, fp, fn = 0, 0, 0
    for img_id, gt_boxes in gts.items():
        pred_boxes = preds.get(img_id, [])
        matched = set()

        for pb in pred_boxes:
            best_iou, best_gt = 0, -1
            for gi, gb in enumerate(gt_boxes):
                if gi in matched:
                    continue
                i = iou(pb, gb)
                if i > best_iou:
                    best_iou, best_gt = i, gi
            if best_iou >= iou_thr:
                tp += 1
                matched.add(best_gt)
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched)

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    print("\n=== Метрики @IoU=0.5 ===")
    print(f"TP={tp}, FP={fp}, FN={fn}")
    print(f"Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
    return precision, recall, f1


def visualize(image_paths, preds, gts, out_dir="val_output", num_samples=10):
    """Сохраняет примеры с предсказаниями"""
    os.makedirs(out_dir, exist_ok=True)
    for i, img_path in enumerate(image_paths[:num_samples]):
        img_id = Path(img_path).stem
        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        for b in gts.get(img_id, []):
            draw.rectangle(b, outline="green", width=2)  # GT
        for b in preds.get(img_id, []):
            draw.rectangle(b, outline="red", width=2)    # Pred
        img.save(os.path.join(out_dir, f"sample_{i}.jpg"))
    print(f"Сохранено {min(num_samples, len(image_paths))} примеров в {out_dir}")


def validate(val_dir):
    images_dir = Path(val_dir) / "images"
    labels_dir = Path(val_dir) / "labels"

    preds, gts = {}, {}
    image_paths = glob.glob(str(images_dir / "*.jpg"))

    durations = []  # время ответа API на каждый запрос
    t_total_start = time.perf_counter()

    for img_path in tqdm(image_paths, desc="API-запросы"):
        img_id = Path(img_path).stem
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        # GT
        gts[img_id] = read_yolo_labels(labels_dir / f"{img_id}.txt", w, h)

        # API (замер времени)
        with open(img_path, "rb") as f:
            t_req_start = time.perf_counter()
            resp = requests.post(API_URL, files={"file": f})
            t_req = time.perf_counter() - t_req_start
            durations.append(t_req)

        if resp.status_code != 200:
            # в случае ошибки считаем, что предсказаний нет
            preds[img_id] = []
            continue

        try:
            pred_data = resp.json()
        except Exception:
            preds[img_id] = []
            continue

        preds[img_id] = [
            [d["bbox"]["x_min"], d["bbox"]["y_min"], d["bbox"]["x_max"], d["bbox"]["y_max"]]
            for d in pred_data.get("detections", [])
        ]

    t_total = time.perf_counter() - t_total_start

    # Метрики
    evaluate(preds, gts, iou_thr=IOU_THRESHOLD)
    visualize(image_paths, preds, gts)

    # Скорость
    n = len(image_paths)
    if durations:
        avg_ms = np.mean(durations) * 1000
        med_ms = np.median(durations) * 1000
        p95_ms = np.percentile(durations, 95) * 1000
        print("\n=== Скорость обработки ===")
        print(f"Всего изображений: {n}")
        print(f"Общее время валидации: {t_total:.3f} с")
        print(f"Среднее время на изображение: {avg_ms:.1f} мс")
        print(f"Медиана: {med_ms:.1f} мс, P95: {p95_ms:.1f} мс")
        print(f"Пропускная способность: {n / t_total:.2f} img/s")
    else:
        print("\n=== Скорость обработки ===")
        print("Нет данных о длительности запросов (возможно, все запросы завершились ошибкой).")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_dir", type=str, required=True)
    args = parser.parse_args()
    validate(args.val_dir)
