"""Encode each stored passage; update vectors only with --all or when missing."""
import argparse
import getpass
import os
from pathlib import Path
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
root = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(root / "models"))
from sentence_transformers import SentenceTransformer
parser = argparse.ArgumentParser()
parser.add_argument("--all", action="store_true", help="Re-encode every stored passage")
args = parser.parse_args()
password = os.environ.get("AUTOBAHN_DB_PASSWORD") or getpass.getpass("PostgreSQL password: ")
with psycopg.connect(host=os.environ.get("AUTOBAHN_DB_HOST", "127.0.0.1"),
 port=int(os.environ.get("AUTOBAHN_DB_PORT", "5432")), dbname=os.environ.get("AUTOBAHN_DB_NAME", "german_car_search"),
 user=os.environ.get("AUTOBAHN_DB_USER", "postgres"), password=password) as conn:
    register_vector(conn)
    rows = conn.execute("SELECT id, embedding_text FROM cars WHERE " + ("TRUE" if args.all else "embedding IS NULL") + " ORDER BY id").fetchall()
    if rows:
        if any(not t or not t.startswith("passage: ") for _, t in rows):
            raise ValueError("Set embedding_text to a descriptive passage first")
        model = SentenceTransformer(os.environ.get("AUTOBAHN_MODEL", "intfloat/multilingual-e5-small"), device="cpu")
        vectors = model.encode([t for _, t in rows], normalize_embeddings=True, batch_size=16, show_progress_bar=True)
        with conn.cursor() as cur:
            cur.executemany("UPDATE cars SET embedding=%s WHERE id=%s", [(Vector(v), i) for (i,_),v in zip(rows,vectors)])
    print("Updated embeddings:", len(rows))
