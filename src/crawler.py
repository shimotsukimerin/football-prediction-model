import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from config import HTTP_HEADERS, LEAGUES, SEASONS, STAT_KEY_MAP
from src.db import (
    get_db_summary,
    get_matches_needing_stats,
    init_db,
    mark_stats_attempted_failed,
    save_match_stats,
    upsert_match_fixtures,
)

BASE_URL = "https://www.fotmob.com"
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?")


def _parse_stat_value(raw: Any) -> float | None:
    """Parse FotMob stat values like 19, '1.40', '513 (91%)', None -> float."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if not s:
        return None
    m = _NUM_RE.match(s)
    if m:
        try:
            return float(m.group(0))
        except ValueError:
            return None
    return None


def _parse_score(score_str: str | None) -> tuple[int | None, int | None]:
    if not score_str or "-" not in score_str:
        return None, None
    parts = score_str.split("-", 1)
    try:
        return int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        return None, None


def _fetch_next_data(url: str, session: requests.Session, max_retries: int = 3) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, headers=HTTP_HEADERS, timeout=25)
            if resp.status_code == 429:
                wait = (2 ** attempt) * 2.5 + random.uniform(0.5, 1.5)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            tag = soup.find("script", id="__NEXT_DATA__")
            if not tag or not tag.string:
                raise ValueError(f"Missing __NEXT_DATA__ on {url}")
            return json.loads(tag.string)["props"]["pageProps"]
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep((2 ** attempt) * 1.0 + random.uniform(0.2, 0.8))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_league_fixtures(
    league_id: int,
    season: str,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    league_info = LEAGUES[league_id]
    season_param = season.replace("/", "-")
    url = f"{BASE_URL}/leagues/{league_id}/matches/{league_info['slug']}?season={season_param}"
    own_session = session is None
    sess = session or requests.Session()
    try:
        pp = _fetch_next_data(url, sess)
    finally:
        if own_session:
            sess.close()

    all_matches = pp.get("fixtures", {}).get("allMatches", []) or []
    rows: list[dict[str, Any]] = []
    for m in all_matches:
        match_id = str(m.get("id", "")).strip()
        home = m.get("home") or {}
        away = m.get("away") or {}
        status = m.get("status") or {}
        if not match_id or not home.get("id") or not away.get("id"):
            continue
        utc_time = status.get("utcTime")
        if not utc_time:
            continue

        finished = bool(status.get("finished"))
        cancelled = bool(status.get("cancelled"))
        awarded = bool(status.get("awarded"))
        home_goals, away_goals = _parse_score(status.get("scoreStr")) if finished else (None, None)

        page_url = m.get("pageUrl")
        if page_url:
            page_url = page_url.split("#")[0]

        rows.append(
            {
                "match_id": match_id,
                "league_id": league_id,
                "league_name": league_info["name"],
                "season": season,
                "round": str(m.get("round") or ""),
                "utc_time": utc_time,
                "home_team_id": str(home["id"]),
                "home_team_name": str(home.get("name") or home.get("shortName") or ""),
                "away_team_id": str(away["id"]),
                "away_team_name": str(away.get("name") or away.get("shortName") or ""),
                "home_goals": home_goals,
                "away_goals": away_goals,
                "finished": 1 if finished else 0,
                "cancelled": 1 if cancelled else 0,
                "awarded": 1 if awarded else 0,
                "page_url": page_url,
            }
        )
    return rows


def sync_all_fixtures(
    seasons: list[str] | None = None,
    league_ids: list[int] | None = None,
) -> int:
    init_db()
    target_seasons = seasons or SEASONS
    target_leagues = league_ids or list(LEAGUES.keys())

    total_upserted = 0
    with requests.Session() as sess:
        for season in target_seasons:
            for lid in target_leagues:
                name = LEAGUES[lid]["name"]
                try:
                    rows = fetch_league_fixtures(lid, season, session=sess)
                    n = upsert_match_fixtures(rows)
                    total_upserted += n
                    finished = sum(1 for r in rows if r["finished"] and not r["cancelled"])
                    print(f"  [Fixtures] {name:18s} {season}: {n:3d} matches ({finished} finished)")
                except Exception as exc:
                    print(f"  [ERROR]    {name:18s} {season}: {exc}")
                time.sleep(random.uniform(0.3, 0.7))
    return total_upserted


def _extract_match_stats(page_props: dict[str, Any]) -> dict[str, float | None]:
    content = page_props.get("content") or {}
    stats_root = content.get("stats") or {}
    periods = stats_root.get("Periods") or {}
    all_period = periods.get("All") or {}
    groups = all_period.get("stats") or []

    extracted: dict[str, float | None] = {}
    for grp in groups:
        for item in grp.get("stats") or []:
            key = item.get("key")
            vals = item.get("stats")
            if key not in STAT_KEY_MAP or not isinstance(vals, list) or len(vals) < 2:
                continue
            # Skip group header rows like [None, None]
            if vals[0] is None and vals[1] is None:
                continue
            col = STAT_KEY_MAP[key]
            home_key = f"home_{col}"
            away_key = f"away_{col}"
            # Keep first non-None value if key appears in multiple groups
            if extracted.get(home_key) is None:
                extracted[home_key] = _parse_stat_value(vals[0])
            if extracted.get(away_key) is None:
                extracted[away_key] = _parse_stat_value(vals[1])

    # Fallback: read red/yellow card counts from header/status if missing
    return extracted


def _fetch_single_match_stats(match_row: dict[str, Any], delay: float) -> tuple[str, dict[str, float | None] | None, str | None]:
    expected_id = str(match_row["match_id"])
    url = f"{BASE_URL}/match/{expected_id}"
    if delay > 0:
        time.sleep(random.uniform(delay * 0.5, delay * 1.2))
    try:
        with requests.Session() as sess:
            pp = _fetch_next_data(url, sess, max_retries=3)
        returned_id = str((pp.get("general") or {}).get("matchId", ""))
        if returned_id != expected_id:
            return expected_id, None, f"match_id_mismatch (got {returned_id})"
        stats = _extract_match_stats(pp)
        if not stats:
            return expected_id, None, "empty_stats"
        return expected_id, stats, None
    except Exception as exc:
        return expected_id, None, str(exc)


def fetch_missing_stats(
    seasons: list[str] | None = None,
    league_ids: list[int] | None = None,
    limit: int | None = None,
    workers: int = 4,
    delay: float = 0.25,
) -> tuple[int, int]:
    init_db()
    pending = get_matches_needing_stats(limit=limit, seasons=seasons, league_ids=league_ids)
    if not pending:
        print("  [Stats] All finished matches already have stats cached.")
        return 0, 0

    print(f"  [Stats] Fetching detailed stats for {len(pending)} matches (workers={workers})...")
    ok = 0
    failed = 0
    row_by_id = {r["match_id"]: r for r in pending}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fetch_single_match_stats, row, delay) for row in pending]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Crawling match stats"):
            match_id, stats, err = fut.result()
            row = row_by_id[match_id]
            if stats is not None:
                save_match_stats(
                    match_id=match_id,
                    stats=stats,
                    home_goals=row.get("home_goals"),
                    away_goals=row.get("away_goals"),
                )
                ok += 1
            else:
                mark_stats_attempted_failed(match_id)
                failed += 1
                if failed <= 5:
                    print(f"\n  [WARN] {row['home_team_name']} vs {row['away_team_name']} ({match_id}): {err}")

    print(f"  [Stats] Done: {ok} saved, {failed} failed/empty.")
    return ok, failed


def print_status() -> None:
    init_db()
    summary = get_db_summary()
    print(f"\n=== Database Status ({summary['total']} total matches) ===")
    print(f"  Finished: {summary['finished']} | With stats: {summary['with_stats']} | Upcoming: {summary['upcoming']}")
    for row in summary["by_season"]:
        print(
            f"  - {row['season']}: {row['total']:4d} total | "
            f"{row['finished']:4d} finished | {row['with_stats']:4d} with stats"
        )
