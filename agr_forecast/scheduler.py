"""
Automated background sync worker and scheduler:
Periodically downloads fresh real-world commodity prices and weather,
upserts records into persistent SQLite database, updates CSV mirror,
and handles auto-retraining.
"""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Any

from agr_forecast.config import DATA_RAW
from agr_forecast.database import export_db_to_csv, log_sync, upsert_dataframe
from agr_forecast.live_fetch import DEFAULT_TICKERS, assemble_training_frame
from agr_forecast.train_pipeline import train_all

logger = logging.getLogger("agr_forecast.scheduler")

_scheduler_thread: threading.Thread | None = None
_stop_event = threading.Event()
_is_running = False


def sync_live_pipeline(
    lat: float = 28.6139,
    lon: float = 77.2090,
    history_days: int = 730,
    retrain: bool = False,
    tickers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Execute full sync:
    1. Download fresh panel from Yahoo Finance + Open-Meteo
    2. Upsert into SQLite
    3. Export to CSV mirror
    4. Optional model retraining
    """
    tickers = tickers or dict(DEFAULT_TICKERS)
    start_ts = datetime.now(timezone.utc).isoformat()
    try:
        logger.info("Starting live market + weather ingestion...")
        frame = assemble_training_frame(
            lat=lat,
            lon=lon,
            tickers=tickers,
            history_days=history_days,
        )
        if frame.empty:
            raise RuntimeError("Assembled live panel is empty.")

        # Persist to SQLite
        rows_upserted = upsert_dataframe(frame)

        # Mirror to CSV
        export_db_to_csv(DATA_RAW)

        msg = f"Successfully synced {rows_upserted} records across commodities."
        if retrain:
            logger.info("Retraining forecasting models with fresh data...")
            train_all(DATA_RAW)
            msg += " Models retrained."

        log_sync("SUCCESS", rows_upserted, msg)
        logger.info(msg)
        return {
            "status": "success",
            "timestamp": start_ts,
            "rows_synced": rows_upserted,
            "retrained": retrain,
            "message": msg,
        }
    except Exception as e:
        err_msg = str(e)
        logger.error(f"Sync failed: {err_msg}")
        log_sync("ERROR", 0, err_msg)
        return {
            "status": "error",
            "timestamp": start_ts,
            "rows_synced": 0,
            "retrained": False,
            "message": err_msg,
        }


def _worker_loop(interval_seconds: int, retrain_on_sync: bool) -> None:
    global _is_running
    _is_running = True
    logger.info(f"Background sync worker started. Interval: {interval_seconds}s")
    while not _stop_event.is_set():
        try:
            sync_live_pipeline(retrain=retrain_on_sync)
        except Exception as e:
            logger.exception(f"Unexpected error in background sync: {e}")
        # Sleep in chunks to allow responsive shutdown
        for _ in range(max(1, interval_seconds // 5)):
            if _stop_event.is_set():
                break
            time.sleep(5)
    _is_running = False
    logger.info("Background sync worker stopped.")


def start_scheduler(
    interval_hours: float = 24.0,
    retrain_on_sync: bool = False,
) -> bool:
    """Start the periodic background synchronization thread."""
    global _scheduler_thread, _stop_event
    if _scheduler_thread and _scheduler_thread.is_alive():
        logger.info("Scheduler thread is already active.")
        return False

    _stop_event.clear()
    interval_seconds = int(interval_hours * 3600)
    _scheduler_thread = threading.Thread(
        target=_worker_loop,
        args=(interval_seconds, retrain_on_sync),
        daemon=True,
        name="AgrForecastSyncWorker",
    )
    _scheduler_thread.start()
    return True


def stop_scheduler() -> None:
    """Signal background scheduler to stop."""
    global _stop_event
    _stop_event.set()


def is_scheduler_running() -> bool:
    global _scheduler_thread
    return bool(_scheduler_thread and _scheduler_thread.is_alive())
