import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.common import cfg, patch_torch, logger
patch_torch()

from ultralytics import YOLO
import shutil


def train():
    config = cfg()
    v = config["vision"]

    model = YOLO(config["paths"]["yolo_base"])
    logger.info(f"Training YOLOv8 — {v['epochs']} epochs, batch {v['batch']}, CPU")

    results = model.train(
        data="data.yaml",
        epochs=v["epochs"],
        imgsz=v["img_size"],
        batch=v["batch"],
        device="cpu",
        project="data/models",
        name="yolo_run",
        exist_ok=True,
        patience=8,
        save=True,
        plots=True,
        verbose=False,
    )

    best = Path("data/models/yolo_run/weights/best.pt")
    if best.exists():
        shutil.copy(best, config["paths"]["yolo_weights"])
        logger.info(f"Saved → {config['paths']['yolo_weights']}")
    else:
        logger.error("Training finished but best.pt not found — check data.yaml paths")

    return results


if __name__ == "__main__":
    train()
