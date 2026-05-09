import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from dataclasses import dataclass
from typing import List
from utils.common import cfg, logger, load_pkl, save_pkl


@dataclass
class Chunk:
    content: str
    source: str
    page: int
    score: float


class KnowledgeBase:
    def __init__(self, config=None):
        self.config = config or cfg()
        self.chunk_size = self.config["knowledge"]["chunk_size"]
        self.overlap = self.config["knowledge"]["chunk_overlap"]
        self.top_k = self.config["knowledge"]["top_k"]
        self._index = None
        self._meta = []
        self._embedder = None
        self._load()

    def _load(self):
        ip = self.config["paths"]["faiss_index"]
        mp = self.config["paths"]["faiss_meta"]
        if Path(ip).exists() and Path(mp).exists():
            import faiss
            self._index = faiss.read_index(ip)
            self._meta = load_pkl(mp)
            logger.info(f"FAISS index loaded — {self._index.ntotal} chunks")

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.config["knowledge"]["embedding_model"])
        return self._embedder

    def _split(self, text: str) -> List[str]:
        step = self.chunk_size - self.overlap
        return [text[i:i+self.chunk_size] for i in range(0, len(text), step) if len(text[i:i+self.chunk_size]) > 40]

    def _parse(self, path: Path) -> List[dict]:
        ext = path.suffix.lower()
        chunks = []
        try:
            if ext == ".pdf":
                from pypdf import PdfReader
                for i, page in enumerate(PdfReader(str(path)).pages):
                    for c in self._split(page.extract_text() or ""):
                        chunks.append({"source": path.name, "page": i+1, "content": c})
            elif ext == ".docx":
                from docx import Document
                text = "\n".join(p.text for p in Document(str(path)).paragraphs)
                for c in self._split(text):
                    chunks.append({"source": path.name, "page": 1, "content": c})
            elif ext in (".txt", ".md"):
                for c in self._split(path.read_text(encoding="utf-8", errors="ignore")):
                    chunks.append({"source": path.name, "page": 1, "content": c})
        except Exception as e:
            logger.warning(f"Failed to parse {path.name}: {e}")
        return chunks

    def build(self, docs_dir=None):
        import faiss
        docs_dir = Path(docs_dir or self.config["paths"]["knowledge_docs"])
        docs_dir.mkdir(parents=True, exist_ok=True)

        files = [f for f in docs_dir.rglob("*") if f.suffix.lower() in (".pdf", ".txt", ".md", ".docx")]
        if not files:
            logger.warning("No documents found — building minimal fallback index")
            self._build_fallback()
            return

        all_chunks = []
        for f in files:
            parsed = self._parse(f)
            all_chunks.extend(parsed)
            logger.info(f"  {f.name}: {len(parsed)} chunks")

        if not all_chunks:
            self._build_fallback()
            return

        texts = [c["content"] for c in all_chunks]
        embs = self.embedder.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
        embs = np.array(embs, dtype=np.float32)

        dim = embs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embs)

        ip = self.config["paths"]["faiss_index"]
        Path(ip).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, ip)
        save_pkl(all_chunks, self.config["paths"]["faiss_meta"])

        self._index = index
        self._meta = all_chunks
        logger.info(f"Index built — {index.ntotal} chunks from {len(files)} files")

    def _build_fallback(self):
        import faiss
        fallback = [{
            "source": "default_knowledge",
            "page": 1,
            "content": (
                "Surface defects including crazing, inclusions, scratches, pitted surfaces, "
                "rolled-in scale, and patches require immediate QC inspection per ISO 9001 standards. "
                "High-severity defects mandate production halt. Predictive maintenance should be "
                "scheduled when RUL drops below 30 cycles. Sensor anomalies persisting over 3 "
                "readings indicate imminent failure risk."
            )
        }]
        emb = self.embedder.encode([fallback[0]["content"]], normalize_embeddings=True)
        emb = np.array(emb, dtype=np.float32)
        idx = faiss.IndexFlatIP(emb.shape[1])
        idx.add(emb)
        ip = self.config["paths"]["faiss_index"]
        Path(ip).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(idx, ip)
        save_pkl(fallback, self.config["paths"]["faiss_meta"])
        self._index = idx
        self._meta = fallback
        logger.info("Fallback index created")

    def retrieve(self, query: str, k=None) -> List[Chunk]:
        if self._index is None:
            self.build()
        k = k or self.top_k
        qe = self.embedder.encode([query], normalize_embeddings=True)
        qe = np.array(qe, dtype=np.float32)
        scores, idxs = self._index.search(qe, k)
        results = []
        for score, i in zip(scores[0], idxs[0]):
            if 0 <= i < len(self._meta):
                m = self._meta[i]
                results.append(Chunk(m["content"], m["source"], m["page"], round(float(score), 4)))
        return results

    def retrieve_dict(self, query: str, k=None) -> dict:
        chunks = self.retrieve(query, k)
        return {
            "query": query,
            "chunks": [{"source": c.source, "page": c.page, "score": c.score, "content": c.content[:500]} for c in chunks],
            "summary": f"{len(chunks)} chunks retrieved."
        }

    @property
    def ready(self):
        return self._index is not None and self._index.ntotal > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--query", type=str)
    args = parser.parse_args()
    kb = KnowledgeBase()
    if args.build:
        kb.build()
    if args.query:
        import json
        print(json.dumps(kb.retrieve_dict(args.query), indent=2))
