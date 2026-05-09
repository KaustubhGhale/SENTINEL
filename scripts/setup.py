import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.common import cfg, logger, mkdirs

def run(dataset="turbofan"):
    config = cfg()
    mkdirs(config)

    logger.info("=" * 50)
    logger.info("SENTINEL — One-time setup")
    logger.info("=" * 50)

    # 1. Vision
    logger.info("\n[1/3] Training YOLOv8 on NEU Surface Defect Dataset...")
    logger.info("      This will take 2-4 hours on CPU. Get a coffee.")
    from vision.train_yolo import train
    train()

    # 2. Forecasting
    logger.info(f"\n[2/3] Training Prophet on NASA {dataset} dataset...")
    from forecasting.forecaster import Forecaster
    f = Forecaster(config)
    if dataset == "milling":
        f.train_milling()
    else:
        f.train_turbofan()
    logger.info("      Prophet model saved.")

    # 3. Knowledge Base
    logger.info("\n[3/3] Building FAISS knowledge index...")
    logger.info("      Scanning data/knowledge_docs/ for PDFs, TXTs, DOCXs...")
    from knowledge_store.rag import KnowledgeBase
    kb = KnowledgeBase(config)
    kb.build()

    logger.info("\n✓ Setup complete. Run: streamlit run ui/app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["turbofan", "milling"], default="turbofan")
    args = parser.parse_args()
    run(args.dataset)
