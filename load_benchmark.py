import os
import getpass
import numpy as np
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

rng = np.random.default_rng(42)

vectors = rng.standard_normal(
    (30000, 384),
    dtype=np.float32
)

vectors /= np.linalg.norm(
    vectors, axis=1, keepdims=True
)

password = os.environ.get("AUTOBAHN_DB_PASSWORD") or getpass.getpass("PostgreSQL password: ")

with psycopg.connect(
    host=os.environ.get("AUTOBAHN_DB_HOST", "127.0.0.1"),
    port=int(os.environ.get("AUTOBAHN_DB_PORT", "5432")),
    dbname=os.environ.get("AUTOBAHN_DB_NAME", "german_car_search"),
    user=os.environ.get("AUTOBAHN_DB_USER", "postgres"),
    password=password
) as conn:

    register_vector(conn)

    count = conn.execute(
        "SELECT COUNT(*) FROM benchmark_vectors"
    ).fetchone()[0]

    if count == 0:
        with conn.cursor().copy(
            "COPY benchmark_vectors (embedding) FROM STDIN (FORMAT BINARY)"
        ) as copy:
            copy.set_types(["vector"])

            for vector in vectors:
                copy.write_row([Vector(vector)])

    count = conn.execute(
        "SELECT COUNT(*) FROM benchmark_vectors"
    ).fetchone()[0]

print(f"Total benchmark vectors: {count}")
