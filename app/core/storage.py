"""Lightweight SQLite persistence for telemetry history, incidents, and learned zone baselines."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import threading
import time
from .models import Alert, Risk


@dataclass
class ZoneBaselineRecord:
    zone: str
    source: str
    samples: int = 0
    pop_ema: float = 0.0
    pop_var: float = 0.0
    speed_ema: float = 0.0
    hourly_peaks: dict[str, float] | None = None
    updated_ts: float = 0.0


class CrowdDatabase:
    """Thread-safe SQLite store (WAL mode) for real telemetry, incidents, and learned baselines."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    source TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    count REAL NOT NULL,
                    density_sqm REAL,
                    relative_conc REAL NOT NULL,
                    speed REAL NOT NULL,
                    risk TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_tel_ts ON telemetry_samples(ts);"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY,
                    kind TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    message TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    ts REAL NOT NULL,
                    count REAL,
                    density_sqm REAL,
                    reason TEXT NOT NULL,
                    supporting_json TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS zone_baselines (
                    zone TEXT NOT NULL,
                    source TEXT NOT NULL,
                    samples INTEGER NOT NULL,
                    pop_ema REAL NOT NULL,
                    pop_var REAL NOT NULL,
                    speed_ema REAL NOT NULL,
                    hourly_peaks_json TEXT NOT NULL,
                    updated_ts REAL NOT NULL,
                    PRIMARY KEY (zone, source)
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def insert_telemetry_batch(self, rows: list[tuple[float, str, str, float, float | None, float, float, str]]) -> None:
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO telemetry_samples (ts, source, zone, count, density_sqm, relative_conc, speed, risk)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def query_telemetry(self, since_ts: float = 0.0, limit: int = 1200) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT ts, source, zone, count, density_sqm, relative_conc, speed, risk
                FROM telemetry_samples
                WHERE ts >= ?
                ORDER BY ts DESC
                LIMIT ?
                """,
                (float(since_ts), int(limit)),
            )
            rows = [dict(r) for r in cur.fetchall()]
        rows.reverse()
        return rows

    def upsert_incident(self, alert: Alert) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO incidents (id, kind, zone, message, severity, status, ts, count, density_sqm, reason, supporting_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    severity = excluded.severity,
                    message = excluded.message
                """,
                (
                    int(alert.id),
                    alert.kind,
                    alert.zone,
                    alert.message,
                    alert.risk.value,
                    alert.status,
                    float(alert.ts),
                    alert.count,
                    alert.density_sqm,
                    alert.reason,
                    json.dumps(alert.supporting_metrics or {}),
                ),
            )
            self._conn.commit()

    def update_incident_status(self, alert_id: int, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE incidents SET status = ? WHERE id = ?",
                (status, int(alert_id)),
            )
            self._conn.commit()

    def load_incidents(self, limit: int = 200) -> list[Alert]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT id, kind, zone, message, severity, status, ts, count, density_sqm, reason, supporting_json
                FROM incidents
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            )
            rows = list(cur.fetchall())
        rows.reverse()
        out: list[Alert] = []
        for r in rows:
            sev_str = str(r["severity"] or "moderate").lower()
            if sev_str == "low" or sev_str == "medium":
                sev_str = "moderate"
            try:
                risk = Risk(sev_str)
            except ValueError:
                risk = Risk.MODERATE
            try:
                sup = json.loads(r["supporting_json"] or "{}")
            except Exception:
                sup = {}
            out.append(
                Alert(
                    id=int(r["id"]),
                    kind=str(r["kind"]),
                    zone=str(r["zone"]),
                    message=str(r["message"]),
                    risk=risk,
                    status=str(r["status"]),
                    ts=float(r["ts"]),
                    count=r["count"],
                    density_sqm=r["density_sqm"],
                    reason=str(r["reason"] or ""),
                    supporting_metrics=sup,
                )
            )
        return out

    def load_baselines(self, source: str) -> dict[str, ZoneBaselineRecord]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT zone, source, samples, pop_ema, pop_var, speed_ema, hourly_peaks_json, updated_ts
                FROM zone_baselines
                WHERE source = ?
                """,
                (source,),
            )
            out: dict[str, ZoneBaselineRecord] = {}
            for r in cur.fetchall():
                try:
                    peaks = json.loads(r["hourly_peaks_json"] or "{}")
                except Exception:
                    peaks = {}
                out[str(r["zone"])] = ZoneBaselineRecord(
                    zone=str(r["zone"]),
                    source=str(r["source"]),
                    samples=int(r["samples"]),
                    pop_ema=float(r["pop_ema"]),
                    pop_var=float(r["pop_var"]),
                    speed_ema=float(r["speed_ema"]),
                    hourly_peaks=peaks,
                    updated_ts=float(r["updated_ts"]),
                )
            return out

    def save_baseline(self, rec: ZoneBaselineRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO zone_baselines (zone, source, samples, pop_ema, pop_var, speed_ema, hourly_peaks_json, updated_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(zone, source) DO UPDATE SET
                    samples = excluded.samples,
                    pop_ema = excluded.pop_ema,
                    pop_var = excluded.pop_var,
                    speed_ema = excluded.speed_ema,
                    hourly_peaks_json = excluded.hourly_peaks_json,
                    updated_ts = excluded.updated_ts
                """,
                (
                    rec.zone,
                    rec.source,
                    int(rec.samples),
                    float(rec.pop_ema),
                    float(rec.pop_var),
                    float(rec.speed_ema),
                    json.dumps(rec.hourly_peaks or {}),
                    float(rec.updated_ts or time.time()),
                ),
            )
            self._conn.commit()
