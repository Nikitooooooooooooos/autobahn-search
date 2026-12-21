import os
import csv
import getpass
import time
import numpy as np
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

rng = np.random.default_rng(2026)
queries = rng.standard_normal((30, 384), dtype=np.float32)
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

queries = [Vector(q) for q in queries]
records = []

sql = """
    SELECT id
    FROM benchmark_vectors
    ORDER BY embedding <=> %s
    LIMIT 10
"""

password = os.environ.get("AUTOBAHN_DB_PASSWORD") or getpass.getpass("PostgreSQL password: ")

with psycopg.connect(
    host=os.environ.get("AUTOBAHN_DB_HOST", "127.0.0.1"),
    port=int(os.environ.get("AUTOBAHN_DB_PORT", "5432")),
    dbname=os.environ.get("AUTOBAHN_DB_NAME", "german_car_search"),
    user=os.environ.get("AUTOBAHN_DB_USER", "postgres"),
    password=password,
    autocommit=True, prepare_threshold=None
) as conn:

    register_vector(conn)

    def search(query):
        start = time.perf_counter()
        rows = conn.execute(sql, (query,)).fetchall()
        elapsed = (time.perf_counter() - start) * 1000
        return [r[0] for r in rows], elapsed

    def check_plan(expected):
        plan = "\n".join(
            r[0] for r in conn.execute(
                "EXPLAIN " + sql, (queries[0],)
            )
        )
        if expected not in plan:
            raise RuntimeError(plan)

    def summarize(label, times, recalls):
        median = np.median(times)
        p95 = np.percentile(times, 95)
        recall = np.mean(recalls) * 100
        print(f"{label}: median={median:.3f} ms | "
              f"p95={p95:.3f} ms | recall={recall:.1f}%")
        return median

    conn.execute("SET enable_indexscan = off")
    conn.execute("SET enable_indexonlyscan = off")
    conn.execute("SET enable_bitmapscan = off")

    check_plan("Seq Scan on benchmark_vectors")

    for q in queries[:3]:
        search(q)

    exact_results = []
    exact_times = []

    for i, q in enumerate(queries):
        ids, ms = search(q)
        exact_results.append(set(ids))
        exact_times.append(ms)
        records.append(["exact", "", i, ms, 1.0])

    baseline = summarize("EXACT", exact_times, [1.0] * 30)

    conn.execute("SET enable_indexscan = on")
    conn.execute("SET enable_indexonlyscan = on")
    conn.execute("SET enable_bitmapscan = on")
    conn.execute("SET enable_seqscan = off")

    for ef in [10, 40, 100, 200, 400, 800, 1000]:
        conn.execute(f"SET hnsw.ef_search = {ef}")

        check_plan("benchmark_embedding_hnsw_idx")

        for q in queries[:3]:
            search(q)

        times = []
        recalls = []

        for i, q in enumerate(queries):
            ids, ms = search(q)
            recall = len(set(ids) & exact_results[i]) / 10

            times.append(ms)
            recalls.append(recall)
            records.append(["hnsw", ef, i, ms, recall])

        median = summarize(f"HNSW ef={ef}", times, recalls)
        print(f"Speedup: {baseline / median:.2f}x")

with open("benchmark_results.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["method", "ef_search", "query_id",
                     "latency_ms", "recall_at_10"])
    writer.writerows(records)

print("Results saved: benchmark_results.csv")


