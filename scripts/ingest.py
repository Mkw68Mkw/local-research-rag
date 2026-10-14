"""Index PDFs from the configured folder into the local Chroma collection."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import configure_logging, load_settings
from app.embeddings import OllamaEmbedder, OllamaError
from app.ingestion import ingest_pdfs
from app.vectorstore import IncompatibleCollectionError, VectorStore

logger = logging.getLogger(__name__)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    settings = load_settings()
    configure_logging(settings.log_level)
    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    embedder = OllamaEmbedder(settings)
    try:
        store = VectorStore.open(settings)
        report = ingest_pdfs(settings.pdf_dir, store, embedder)
    except (OllamaError, IncompatibleCollectionError) as exc:
        logger.error("%s", exc)
        return 1
    finally:
        embedder.close()

    print(report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
