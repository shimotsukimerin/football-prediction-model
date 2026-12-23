import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DB_PATH, STAT_KEY_MAP

STAT_COLS = list(dict.fromkeys(STAT_KEY_MAP.values()))


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    stat_sql_cols = ",\n".join(
        f"    home_{col} REAL,\n    away_{col} REAL" for col in STAT_COLS
    )
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS matches (
                match_id TEXT PRIMARY KEY,
                league_id INTEGER NOT NULL,
                league_name TEXT NOT NULL,
                season TEXT NOT NULL,
                round TEXT,
                utc_time TEXT NOT NULL,
                home_team_id TEXT NOT NULL,
                home_team_name TEXT NOT NULL,
                away_team_id TEXT NOT NULL,
                away_team_name TEXT NOT NULL,
                home_goals INTEGER,
                away_goals INTEGER,
                finished INTEGER NOT NULL DEFAULT 0,
                cancelled INTEGER NOT NULL DEFAULT 0,
                awarded INTEGER NOT NULL DEFAULT 0,
                page_url TEXT,
                stats_fetched INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS match_stats (
                match_id TEXT PRIMARY KEY,
                home_clean_sheet INTEGER,
                away_clean_sheet INTEGER,
{stat_sql_cols},
                fetched_at TEXT NOT NULL,
                FOREIGN KEY (match_id) REFERENCES matches(match_id)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matches_time ON matches(utc_time)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matches_season ON matches(league_id, season)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matches_teams ON matches(home_team_id, away_team_id)"
        )
        conn.commit()


def upsert_match_fixtures(rows: list[dict[str, Any]], db_path: Path = DB_PATH) -> int:
    if not rows:
        return 0
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO matches (
                match_id, league_id, league_name, season, round, utc_time,
                home_team_id, home_team_name, away_team_id, away_team_name,
                home_goals, away_goals, finished, cancelled, awarded,
                page_url, stats_fetched, updated_at
            )
            VALUES (
                :match_id, :league_id, :league_name, :season, :round, :utc_time,
                :home_team_id, :home_team_name, :away_team_id, :away_team_name,
                :home_goals, :away_goals, :finished, :cancelled, :awarded,
                :page_url, 0, :updated_at
            )
            ON CONFLICT(match_id) DO UPDATE SET
                round = excluded.round,
                utc_time = excluded.utc_time,
                home_goals = excluded.home_goals,
                away_goals = excluded.away_goals,
                finished = excluded.finished,
                cancelled = excluded.cancelled,
                awarded = excluded.awarded,
                page_url = COALESCE(excluded.page_url, matches.page_url),
                updated_at = excluded.updated_at
            """,
            [{**r, "updated_at": now} for r in rows],
        )
        conn.commit()
    return len(rows)


def get_matches_needing_stats(
    limit: int | None = None,
    seasons: list[str] | None = None,
    league_ids: list[int] | None = None,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    clauses = ["finished = 1", "cancelled = 0", "stats_fetched = 0", "page_url IS NOT NULL"]
    params: list[Any] = []
    if seasons:
        placeholders = ",".join("?" for _ in seasons)
        clauses.append(f"season IN ({placeholders})")
        params.extend(seasons)
    if league_ids:
        placeholders = ",".join("?" for _ in league_ids)
        clauses.append(f"league_id IN ({placeholders})")
        params.extend(league_ids)

    sql = f"""
        SELECT match_id, league_id, season, utc_time, home_team_name, away_team_name, page_url, home_goals, away_goals
        FROM matches
        WHERE {' AND '.join(clauses)}
        ORDER BY utc_time DESC
    """
    if limit:
        sql += f" LIMIT {int(limit)}"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def save_match_stats(
    match_id: str,
    stats: dict[str, Any],
    home_goals: int | None = None,
    away_goals: int | None = None,
    db_path: Path = DB_PATH,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    cols = ["match_id", "home_clean_sheet", "away_clean_sheet"]
    vals: list[Any] = [
        match_id,
        1 if away_goals == 0 else (0 if away_goals is not None else None),
        1 if home_goals == 0 else (0 if home_goals is not None else None),
    ]
    for col in STAT_COLS:
        cols.append(f"home_{col}")
        cols.append(f"away_{col}")
        vals.append(stats.get(f"home_{col}"))
        vals.append(stats.get(f"away_{col}"))
    cols.append("fetched_at")
    vals.append(now)

    placeholders = ",".join("?" for _ in cols)
    updates = ", ".join(f"{c} = excluded.{c}" for c in cols if c != "match_id")

    with get_connection(db_path) as conn:
        conn.execute(
            f"""
            INSERT INTO match_stats ({', '.join(cols)})
            VALUES ({placeholders})
            ON CONFLICT(match_id) DO UPDATE SET {updates}
            """,
            vals,
        )
        conn.execute(
            "UPDATE matches SET stats_fetched = 1, updated_at = ? WHERE match_id = ?",
            (now, match_id),
        )
        conn.commit()


def mark_stats_attempted_failed(match_id: str, db_path: Path = DB_PATH) -> None:
    # Leave stats_fetched = 0 so a later update retries it; only bump updated_at
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE matches SET updated_at = ? WHERE match_id = ?",
            (now, match_id),
        )
        conn.commit()


def get_db_summary(db_path: Path = DB_PATH) -> dict[str, Any]:
    with get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        finished = conn.execute("SELECT COUNT(*) FROM matches WHERE finished = 1 AND cancelled = 0").fetchone()[0]
        with_stats = conn.execute("SELECT COUNT(*) FROM matches WHERE stats_fetched = 1").fetchone()[0]
        upcoming = conn.execute("SELECT COUNT(*) FROM matches WHERE finished = 0 AND cancelled = 0").fetchone()[0]
        by_season = conn.execute(
            """
            SELECT season,
                   COUNT(*) AS total,
                   SUM(CASE WHEN finished = 1 AND cancelled = 0 THEN 1 ELSE 0 END) AS finished,
                   SUM(stats_fetched) AS with_stats
            FROM matches
            GROUP BY season
            ORDER BY season
            """
        ).fetchall()
    return {
        "total": total,
        "finished": finished,
        "with_stats": with_stats,
        "upcoming": upcoming,
        "by_season": [dict(r) for r in by_season],
    }
