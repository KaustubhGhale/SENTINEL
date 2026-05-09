import sys, os
os.environ["MPLBACKEND"] = "Agg"  # just in case anything tries to import it

from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.common import cfg, logger, mkdirs


def run(dataset="turbofan"):
    config = cfg()
    mkdirs(config)

    logger.info("SENTINEL local setup (vision skipped — use Colab notebook for that)")

    weights = Path(config["paths"]["yolo_weights"])
    if weights.exists():
        logger.info(f"✓ YOLOv8 weights found at {weights}")
    else:
        logger.warning(f"✗ Weights not found at {weights}")
        logger.warning("  Train on Colab using SENTINEL_Colab_Training.ipynb")
        logger.warning("  Then place the downloaded best.pt in data/models/")

    logger.info(f"\n[1/2] Training Prophet on NASA {dataset} dataset...")
    from forecasting.forecaster import Forecaster
    f = Forecaster(config)
    if dataset == "milling":
        f.train_milling()
    else:
        f.train_turbofan()
    logger.info("      ✓ Prophet model saved to data/models/prophet.pkl")

    logger.info("\n[2/2] Building FAISS knowledge index...")
    from knowledge_store.rag import KnowledgeBase
    kb = KnowledgeBase(config)
    kb.build()
    logger.info("      ✓ Index saved to data/models/faiss.index")

    logger.info("\n✓ Local setup complete.")
    logger.info("  Run: streamlit run ui/app.py")
    if not weights.exists():
        logger.warning("  Vision tab will use base yolov8n.pt until you add best.pt from Colab")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["turbofan", "milling"], default="turbofan")
    args = parser.parse_args()
    run(args.dataset)
