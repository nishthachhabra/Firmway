"""
ingest.py – one-time (idempotent) data ingestion script.

Usage:
    python ingest.py [--csv PATH]

1. Parses companies.csv
2. Initialises the PostgreSQL schema
3. Generates embeddings in batches
4. Bulk-upserts into the companies table
"""

import argparse
import csv
import logging
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from db import init_db, upsert_companies
from embeddings import embed_batch, build_company_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_csv(path: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(
                {
                    "name": (row.get("Name") or "").strip(),
                    "description": (row.get("Description") or "").strip(),
                    "industry": (row.get("Primary Industry") or "").strip(),
                    "size": (row.get("Size") or "").strip(),
                    "type": (row.get("Type") or "").strip(),
                    "location": (row.get("Location") or "").strip(),
                    "country": (row.get("Country") or "Germany").strip(),
                    "domain": (row.get("Domain") or "").strip(),
                    "linkedin_url": (row.get("LinkedIn URL") or "").strip(),
                    "annual_revenue": (row.get("Annual Revenue") or "").strip(),
                    "embedding": None,
                }
            )
    return [r for r in rows if r["name"]]  # drop rows without a name


def ingest(csv_path: str, batch_size: int = 100) -> None:
    logger.info("Loading %s …", csv_path)
    rows = load_csv(csv_path)
    logger.info("Loaded %d company records", len(rows))

    logger.info("Initialising database schema …")
    init_db()

    logger.info("Generating embeddings in batches of %d …", batch_size)
    texts = [build_company_text(r) for r in rows]
    embeddings = embed_batch(texts, batch_size=batch_size)

    for row, emb in zip(rows, embeddings):
        row["embedding"] = emb  # may be None → stored as NULL

    null_count = sum(1 for e in embeddings if e is None)
    if null_count:
        logger.warning(
            "%d rows have no embedding (no OPENAI_API_KEY?); "
            "keyword-search fallback will be used for them.",
            null_count,
        )

    logger.info("Upserting %d rows …", len(rows))
    t0 = time.time()
    inserted = upsert_companies(rows)
    elapsed = time.time() - t0
    logger.info(
        "Done – %d new rows inserted, %d skipped (already existed) in %.1fs",
        inserted,
        len(rows) - inserted,
        elapsed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest company CSV into Neon DB")
    parser.add_argument(
        "--csv",
        default=os.path.join(os.path.dirname(__file__), "companies.csv"),
        help="Path to the CSV file (default: companies.csv next to this script)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Embedding batch size (default: 100)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        logger.error("CSV file not found: %s", args.csv)
        sys.exit(1)

    ingest(args.csv, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
