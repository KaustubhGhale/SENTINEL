import yaml
import pickle
import sys
from pathlib import Path
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}")
logger.add("sentinel.log", rotation="5 MB", level="DEBUG", retention="7 days")


def cfg(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def mkdirs(config):
    for key in ["knowledge_docs"]:
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)
    Path("data/models").mkdir(parents=True, exist_ok=True)


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pkl(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def patch_torch():
    import torch
    try:
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.nn.modules import Conv, C2f, SPPF, Detect
        torch.serialization.add_safe_globals([DetectionModel, Conv, C2f, SPPF, Detect])
    except Exception:
        pass
