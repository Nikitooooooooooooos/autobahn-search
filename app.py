import os
import time
import getpass
import threading
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent

os.environ.setdefault("HF_HOME", str(ROOT / "models"))
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "models/hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "0")

import psycopg
from psycopg.rows import dict_row
from flask import Flask, request, jsonify, render_template
from sentence_transformers import SentenceTransformer
from pgvector import Vector
from pgvector.psycopg import register_vector

app = Flask(__name__)
app.json.ensure_ascii = False

password = None
model = None
model_lock = threading.Lock()


def connect():
    return psycopg.connect(
        host=os.environ.get("AUTOBAHN_DB_HOST", "127.0.0.1"),
        port=int(os.environ.get("AUTOBAHN_DB_PORT", "5432")),
        dbname=os.environ.get("AUTOBAHN_DB_NAME", "german_car_search"),
        user=os.environ.get("AUTOBAHN_DB_USER", "postgres"),
        password=password,
        row_factory=dict_row,
        prepare_threshold=None
    )


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/options")
def options():
    result = {}

    with connect() as conn:
        result["brands"] = [
            r["name"] for r in conn.execute(
                "SELECT name FROM brands ORDER BY name"
            )
        ]

        for field in ("body_type", "fuel_type", "drivetrain"):
            result[field] = [
                r[field] for r in conn.execute(
                    f"SELECT DISTINCT {field} FROM cars ORDER BY {field}"
                )
            ]

        result["total"] = conn.execute(
            "SELECT COUNT(*) AS n FROM cars"
        ).fetchone()["n"]

    return jsonify(result)


@app.get("/api/search")
def search():
    query = request.args.get("q", "").strip()
    mode = request.args.get("mode", "auto")

    if len(query) > 500:
        return jsonify(error="Query is too long"), 400

    if mode not in ("auto", "exact", "hnsw"):
        return jsonify(error="Invalid search mode"), 400

    try:
        limit = max(1, min(200, int(
            request.args.get("limit", 12)
        )))
    except ValueError:
        return jsonify(error="Invalid limit"), 400

    semantic = bool(query)
    applied = []
    conditions = ["c.embedding IS NOT NULL"]
    filters = []

    # Explicit form filters only. The text is never parsed into SQL conditions.
    for arg, column, label in (
        ("brand", "c.brand_id", "Марка"),
        ("body", "c.body_type", "Кузов"),
        ("fuel", "c.fuel_type", "Топливо"),
        ("drive", "c.drivetrain", "Привод")
    ):
        value = request.args.get(arg, "").strip()
        if not value:
            continue
        applied.append({"label": label, "value": value, "source": "manual"})
        if arg == "brand":
            conditions.append(
                "c.brand_id = (SELECT id FROM brands WHERE name = %s)"
            )
        else:
            conditions.append(f"{column} = %s")
        filters.append(value)

    for arg, condition in (
        ("min_hp", "c.power_hp >= %s"),
        ("max_hp", "c.power_hp <= %s"),
        ("year_from", "c.year_from >= %s"),
        ("year_to", "c.year_from <= %s"),
        ("min_speed", "c.top_speed_kmh >= %s")
    ):
        value = request.args.get(arg, "")

        if value:
            try:
                filters.append(int(value))
                conditions.append(condition)
            except ValueError:
                return jsonify(error="Invalid numeric filter"), 400

    for arg, column in (("max_accel", "c.acceleration_0_100_s"), ("max_accel200", "c.acceleration_0_200_s")):
        value = request.args.get(arg, "")
        if value:
            try:
                number = float(value)
                if not math.isfinite(number) or not 0 < number <= 300:
                    raise ValueError()
                filters.append(number)
                conditions.append(column + " <= %s")
            except ValueError:
                return jsonify(error="Некорректное время разгона"), 400

    embedding_ms = 0

    if semantic:
        start = time.perf_counter()

        with model_lock:
            vector = Vector(model.encode(
                "query: " + query,
                normalize_embeddings=True
            ))

        embedding_ms = (time.perf_counter() - start) * 1000

        distance = "c.embedding <=> %s"
        order = "distance"
        params = [vector] + filters + [limit]
    else:
        distance = "NULL::double precision"
        order = "c.power_hp DESC, c.id"
        params = filters + [limit]

    sql = f"""
        WITH nearest AS MATERIALIZED (
            SELECT
                c.id, c.brand_id, c.model,
                c.generation, c.variant, c.year_from,
                c.body_type, c.fuel_type, c.drivetrain,
                c.power_hp, c.description, c.source_url, c.embedding_text,
                c.semantic_source_url,
                c.top_speed_kmh, c.acceleration_0_100_s::double precision AS acceleration_0_100_s,
                c.acceleration_0_200_s::double precision AS acceleration_0_200_s,
                c.performance_source_url, c.performance_note,
                {distance} AS distance
            FROM cars c
            WHERE {" AND ".join(conditions)}
            ORDER BY {order}
            LIMIT %s
        )
        SELECT c.*, b.name AS brand
        FROM nearest c
        JOIN brands b ON c.brand_id = b.id
        ORDER BY {order}
    """

    with connect() as conn:
        register_vector(conn)
        # Avoid JIT compilation overhead distorting small-catalog comparisons.
        conn.execute("SET LOCAL jit = off")

        if semantic:
            if mode == "exact":
                conn.execute("SET LOCAL enable_indexscan = off")
                conn.execute("SET LOCAL enable_indexonlyscan = off")
                conn.execute("SET LOCAL enable_bitmapscan = off")

            elif mode == "hnsw":
                conn.execute("SET LOCAL enable_seqscan = off")
                conn.execute("SET LOCAL enable_sort = off")
                conn.execute("SET LOCAL hnsw.ef_search = 200")
                conn.execute(
                    "SET LOCAL hnsw.iterative_scan = strict_order"
                )

        plan = "\n".join(
            row["QUERY PLAN"]
            for row in conn.execute("EXPLAIN " + sql, params)
        )

        start = time.perf_counter()
        cars = conn.execute(sql, params).fetchall()
        db_ms = (time.perf_counter() - start) * 1000

    for car in cars:
        car["similarity"] = (
            round(1 - car["distance"], 4)
            if car["distance"] is not None
            else None
        )

    return jsonify(
        cars=cars,
        count=len(cars),
        embedding_ms=round(embedding_ms, 2),
        db_ms=round(db_ms, 2),
        hnsw_used="cars_embedding_hnsw_idx" in plan,
        mode=mode,
        semantic=semantic,
        applied_filters=applied,
        plan=plan
    )



@app.get("/api/benchmark")
def benchmark_results():
    import csv
    from statistics import median, mean

    path = ROOT / "benchmark_results.csv"
    if not path.exists():
        return jsonify(error="benchmark_results.csv not found"), 404

    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for record in csv.DictReader(file):
            method = record["method"]
            ef = int(record["ef_search"]) if record["ef_search"] else None
            groups.setdefault((method, ef), []).append(record)

    def percentile95(values):
        values = sorted(values)
        pos = (len(values)-1)*0.95
        low = int(pos)
        high = min(low+1, len(values)-1)
        return values[low]+(values[high]-values[low])*(pos-low)

    baseline = median(float(r["latency_ms"]) for r in groups[("exact", None)])
    rows = []
    for (method, ef), records in sorted(groups.items(), key=lambda p: (p[0][0] != "exact", p[0][1] or 0)):
        times = [float(r["latency_ms"]) for r in records]
        mid = median(times)
        rows.append(dict(
            method=method, ef_search=ef, median_ms=mid,
            p95_ms=percentile95(times),
            recall_pct=mean(float(r["recall_at_10"]) for r in records)*100,
            speedup=baseline/mid, samples=len(records)
        ))
    return jsonify(rows=rows)


if __name__ == "__main__":
    password = os.environ.get("AUTOBAHN_DB_PASSWORD") or getpass.getpass("PostgreSQL password: ")

    print("Loading embedding model...")

    model = SentenceTransformer(
        os.environ.get("AUTOBAHN_MODEL", "intfloat/multilingual-e5-small"),
        device="cpu"
    )

    # Warm up the model before accepting requests.
    model.encode("query: автомобиль", normalize_embeddings=True)
    print("Server ready")

    app.run(
        host=os.environ.get("AUTOBAHN_DB_HOST", "127.0.0.1"),
        port=5000,
        debug=False,
        threaded=True
    )

