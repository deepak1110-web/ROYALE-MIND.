"""SQLite persistence for ROYALE-MIND battle history and analytics."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Dict, List, Optional


class BattleDatabase:
    """Thread-safe SQLite store for match history and aggregated analytics."""

    def __init__(self, db_path: str | Path = "datasets/royale_mind.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS battle_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    opponent_label TEXT NOT NULL,
                    winner INTEGER,
                    end_reason TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    player_crowns INTEGER NOT NULL,
                    opponent_crowns INTEGER NOT NULL,
                    player_tower_dmg REAL NOT NULL,
                    opponent_tower_dmg REAL NOT NULL,
                    player_elixir_spent REAL NOT NULL,
                    opponent_elixir_spent REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record_match(
        self,
        mode: str,
        opponent_label: str,
        winner: Optional[int],
        end_reason: str,
        duration_sec: float,
        player_crowns: int,
        opponent_crowns: int,
        player_tower_dmg: float,
        opponent_tower_dmg: float,
        player_elixir_spent: float,
        opponent_elixir_spent: float,
        metadata: Optional[dict] = None,
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO battle_history (
                    created_at_utc, mode, opponent_label, winner, end_reason,
                    duration_sec, player_crowns, opponent_crowns,
                    player_tower_dmg, opponent_tower_dmg,
                    player_elixir_spent, opponent_elixir_spent, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    mode,
                    opponent_label,
                    winner,
                    end_reason,
                    round(duration_sec, 2),
                    int(player_crowns),
                    int(opponent_crowns),
                    round(player_tower_dmg, 1),
                    round(opponent_tower_dmg, 1),
                    round(player_elixir_spent, 1),
                    round(opponent_elixir_spent, 1),
                    json.dumps(metadata or {}),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_history(self, limit: int = 50) -> List[Dict[str, object]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM battle_history ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_analytics(self) -> Dict[str, object]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_matches,
                    SUM(CASE WHEN winner = 0 THEN 1 ELSE 0 END) AS player_wins,
                    SUM(CASE WHEN winner = 1 THEN 1 ELSE 0 END) AS opponent_wins,
                    SUM(CASE WHEN winner IS NULL THEN 1 ELSE 0 END) AS draws,
                    AVG(duration_sec) AS avg_duration_sec,
                    AVG(player_tower_dmg) AS avg_player_tower_dmg,
                    AVG(opponent_tower_dmg) AS avg_opponent_tower_dmg
                FROM battle_history
                """
            ).fetchone()
            total = int(row["total_matches"] or 0)
            return {
                "total_matches": total,
                "player_wins": int(row["player_wins"] or 0),
                "opponent_wins": int(row["opponent_wins"] or 0),
                "draws": int(row["draws"] or 0),
                "avg_duration_sec": round(float(row["avg_duration_sec"] or 0.0), 2),
                "avg_player_tower_dmg": round(float(row["avg_player_tower_dmg"] or 0.0), 1),
                "avg_opponent_tower_dmg": round(float(row["avg_opponent_tower_dmg"] or 0.0), 1),
            }
