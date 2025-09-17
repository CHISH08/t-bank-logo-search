import io
import time
from typing import List
from PIL import Image
from ultralytics import YOLO

from .models import Detection, BoundingBox
from .config import TIMEOUT_SEC, CONF_THRESHOLD, IOU_THRESHOLD


class LogoDetector:
    """Класс-обёртка над моделью YOLO для детекции логотипа Т-Банка"""

    def __init__(self, weights_path: str = "yolov8n.pt", device: int | str = 0):
        self.model = YOLO(weights_path)
        self.device = device

    def _filter_boxes(self, boxes) -> List[Detection]:
        """
        Фильтрует боксы по confidence и преобразует в Detection.
        """
        detections: List[Detection] = []
        for xyxy, conf in zip(boxes.xyxy, boxes.conf):
            if conf < CONF_THRESHOLD:
                continue

            x_min, y_min, x_max, y_max = map(int, xyxy.tolist())
            detections.append(
                Detection(
                    bbox=BoundingBox(
                        x_min=x_min,
                        y_min=y_min,
                        x_max=x_max,
                        y_max=y_max,
                    )
                )
            )
        return detections

    def predict(self, image_bytes: bytes) -> List[Detection]:
        start = time.time()

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        results = self.model.predict(
            source=img,
            device=self.device,
            imgsz=512,
            conf=CONF_THRESHOLD,   # фильтр по confidence
            iou=IOU_THRESHOLD,     # IoU для NMS
            classes=[0],           # только класс логотипа
            verbose=False,
        )[0]

        detections = self._filter_boxes(results.boxes.cpu().numpy())

        elapsed = time.time() - start
        if elapsed > TIMEOUT_SEC:
            raise TimeoutError(f"Inference exceeded {TIMEOUT_SEC} seconds")

        return detections
