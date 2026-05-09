import sys, io
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.common import cfg, patch_torch, logger
patch_torch()

from ultralytics import YOLO
from PIL import Image


@dataclass
class Detection:
    defect_type: str
    confidence: float
    severity: str
    bbox: List[float]
    area_pct: float


@dataclass
class VisionResult:
    detections: List[Detection]
    defect_found: bool
    dominant: Optional[str]
    max_conf: float
    summary: str


def _severity(conf):
    if conf >= 0.75: return "high"
    if conf >= 0.50: return "medium"
    return "low"


class VisionModule:
    def __init__(self, config=None):
        self.config = config or cfg()
        self.classes = self.config["vision"]["classes"]
        self.conf_thresh = self.config["vision"]["conf"]
        self.iou_thresh = self.config["vision"]["iou"]
        self._model = None

    @property
    def model(self):
        if self._model is None:
            wp = self.config["paths"]["yolo_weights"]
            if not Path(wp).exists():
                logger.warning(f"Weights not found at {wp}, using base yolov8n — run vision/train_yolo.py")
                wp = self.config["paths"]["yolo_base"]
            self._model = YOLO(wp)
        return self._model

    def predict(self, image) -> VisionResult:
        if isinstance(image, bytes):
            image = Image.open(io.BytesIO(image))

        res = self.model.predict(source=image, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False)
        h, w = res[0].orig_shape[:2]
        detections = []

        for box in res[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            area = ((x2 - x1) * (y2 - y1)) / (w * h) * 100
            detections.append(Detection(
                defect_type=self.classes[cls],
                confidence=round(conf, 4),
                severity=_severity(conf),
                bbox=[round(x1/w, 3), round(y1/h, 3), round(x2/w, 3), round(y2/h, 3)],
                area_pct=round(area, 2),
            ))

        detections.sort(key=lambda d: d.confidence, reverse=True)
        found = len(detections) > 0
        dominant = detections[0].defect_type if found else None
        max_conf = detections[0].confidence if found else 0.0

        if not found:
            summary = "No defects detected. Surface appears nominal."
        else:
            types = list(dict.fromkeys(d.defect_type for d in detections))
            summary = f"{len(detections)} defect(s) — dominant: {dominant} ({detections[0].severity} severity). Types: {', '.join(types)}."

        return VisionResult(detections, found, dominant, max_conf, summary)

    def predict_dict(self, image) -> dict:
        r = self.predict(image)
        return {
            "defect_found": r.defect_found,
            "dominant_defect": r.dominant,
            "max_confidence": r.max_conf,
            "summary": r.summary,
            "detections": [asdict(d) for d in r.detections],
        }


if __name__ == "__main__":
    import sys, json
    vm = VisionModule()
    out = vm.predict_dict(sys.argv[1])
    print(json.dumps(out, indent=2))
