"""
SQLite persistent storage for agricultural commodity prices, weather, and sync logs.
Maintains persistence across container restarts and syncs with CSV mirrors.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
import pandas as pd

from agr_forecast.config import DATA_RAW, PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "agri_store.db"


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Initialize database tables with indexes."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS commodity_history (
                date TEXT NOT NULL,
                commodity TEXT NOT NULL,
                price REAL NOT NULL,
                temp_c REAL,
                rainfall_mm REAL,
                humidity_pct REAL,
                source TEXT DEFAULT 'yfinance/open-meteo',
                PRIMARY KEY (date, commodity)
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_commodity_date
            ON commodity_history(commodity, date);
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sync_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                status TEXT NOT NULL,
                rows_synced INTEGER DEFAULT 0,
                message TEXT
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS forecast_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                commodity TEXT NOT NULL,
                horizon INTEGER NOT NULL,
                model TEXT NOT NULL,
                prediction_mean REAL NOT NULL
            );
            """
        )


def sync_csv_to_db(csv_path: Path | str = DATA_RAW, db_path: Path | str = DB_PATH) -> int:
    """Populate database from existing CSV if DB is empty or new rows exist."""
    init_db(db_path)
    csv_file = Path(csv_path)
    if not csv_file.exists():
        return 0

    df = pd.read_csv(csv_file)
    if df.empty or "date" not in df.columns or "commodity" not in df.columns:
        return 0

    # Clean & format
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["commodity"] = df["commodity"].astype(str).str.strip().str.lower()
    for col in ("price", "temp_c", "rainfall_mm", "humidity_pct"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    records = df[["date", "commodity", "price", "temp_c", "rainfall_mm", "humidity_pct"]].dropna(subset=["date", "commodity", "price"]).values.tolist()

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.executemany(
            """
            INSERT INTO commodity_history (date, commodity, price, temp_c, rainfall_mm, humidity_pct)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(date, commodity) DO UPDATE SET
                price=excluded.price,
                temp_c=excluded.temp_c,
                rainfall_mm=excluded.rainfall_mm,
                humidity_pct=excluded.humidity_pct;
            """,
            records,
        )
        conn.commit()
        return len(records)


def get_history_dataframe(
    commodity: str | None = None,
    db_path: Path | str = DB_PATH,
) -> pd.DataFrame:
    """Read commodity history into a DataFrame sorted by date."""
    init_db(db_path)
    query = "SELECT date, commodity, price, temp_c, rainfall_mm, humidity_pct FROM commodity_history"
    params: list[Any] = []
    if commodity:
        query += " WHERE commodity = ?"
        params.append(commodity.strip().lower())
    query += " ORDER BY commodity, date ASC"

    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)

    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def upsert_dataframe(df: pd.DataFrame, db_path: Path | str = DB_PATH) -> int:
    """Upsert a DataFrame into SQLite."""
    init_db(db_path)
    if df.empty:
        return 0

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
    work["commodity"] = work["commodity"].astype(str).str.strip().str.lower()

    records = work[["date", "commodity", "price", "temp_c", "rainfall_mm", "humidity_pct"]].dropna(subset=["date", "commodity", "price"]).values.tolist()

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.executemany(
            """
            INSERT INTO commodity_history (date, commodity, price, temp_c, rainfall_mm, humidity_pct)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(date, commodity) DO UPDATE SET
                price=excluded.price,
                temp_c=excluded.temp_c,
                rainfall_mm=excluded.rainfall_mm,
                humidity_pct=excluded.humidity_pct;
            """,
            records,
        )
        conn.commit()
    return len(records)


def export_db_to_csv(csv_path: Path | str = DATA_RAW, db_path: Path | str = DB_PATH) -> Path:
    """Export the database contents to CSV for complete backward-compatibility."""
    df = get_history_dataframe(db_path=db_path)
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not df.empty:
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        df.to_csv(target, index=False)
    return target


def log_sync(status: str, rows_synced: int, message: str, db_path: Path | str = DB_PATH) -> None:
    """Log an automated or manual sync run."""
    init_db(db_path)
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO sync_logs (timestamp, status, rows_synced, message) VALUES (?, ?, ?, ?)",
            (now, status, rows_synced, message),
        )
        conn.commit()


def get_db_stats(db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Return summary statistics of stored data."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*), MIN(date), MAX(date) FROM commodity_history")
        total_rows, min_date, max_date = cursor.fetchone()

        cursor.execute("SELECT commodity, COUNT(*), MIN(date), MAX(date) FROM commodity_history GROUP BY commodity")
        per_commodity = {
            c: {"count": cnt, "min_date": mn, "max_date": mx}
            for c, cnt, mn, mx in cursor.fetchall()
        }

        cursor.execute("SELECT timestamp, status, rows_synced, message FROM sync_logs ORDER BY id DESC LIMIT 5")
        recent_syncs = [
            {"timestamp": t, "status": s, "rows": r, "message": m}
            for t, s, r, m in cursor.fetchall()
        ]

    return {
        "total_records": total_rows or 0,
        "earliest_date": min_date,
        "latest_date": max_date,
        "commodities": per_commodity,
        "recent_syncs": recent_syncs,
    }
