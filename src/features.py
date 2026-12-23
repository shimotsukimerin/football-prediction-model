import math
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DB_PATH,
    ELO_HOME_ADV,
    ELO_INITIAL,
    ELO_K_DOMESTIC,
    ELO_K_UCL,
    ELO_SEASON_REGRESSION,
    LEAGUES,
)
from src.db import get_connection

# Core feature sets for ablation experiments (v1 core vs v2 extended)
CORE_FEATURE_COLS = [
    "is_ucl",
    "home_elo",
    "away_elo",
    "elo_diff",
    "home_dom_ppg",
    "away_dom_ppg",
    "home_rest_days",
    "away_rest_days",
    "home_matches_14d",
    "away_matches_14d",
    # Form 5 & 10 (goals, xG, npxG, points)
    "home_l5_gf", "home_l5_ga", "home_l5_xg", "home_l5_xga", "home_l5_npxg", "home_l5_npxga", "home_l5_ppg",
    "away_l5_gf", "away_l5_ga", "away_l5_xg", "away_l5_xga", "away_l5_npxg", "away_l5_npxga", "away_l5_ppg",
    "home_l10_gf", "home_l10_ga", "home_l10_xg", "home_l10_xga", "home_l10_npxg", "home_l10_npxga", "home_l10_ppg",
    "away_l10_gf", "away_l10_ga", "away_l10_xg", "away_l10_xga", "away_l10_npxg", "away_l10_npxga", "away_l10_ppg",
    # Venue-specific form (last 5 home for home team, last 5 away for away team)
    "home_venue_l5_gf", "home_venue_l5_ga", "home_venue_l5_xg", "home_venue_l5_xga",
    "away_venue_l5_gf", "away_venue_l5_ga", "away_venue_l5_xg", "away_venue_l5_xga",
    # Opponent-adjusted form (last 10)
    "home_adj_l10_xg", "home_adj_l10_xga",
    "away_adj_l10_xg", "away_adj_l10_xga",
    # Head-to-head (smoothed)
    "h2h_count", "h2h_home_gf_shrunk", "h2h_away_gf_shrunk", "h2h_home_win_rate_shrunk",
    # Matchup interaction features
    "attack_vs_def_home_xg", "attack_vs_def_away_xg",
    "attack_vs_def_home_gf", "attack_vs_def_away_gf",
]

EXTENDED_EXTRA_COLS = [
    # xG quality, big chances, shots, box touches, keeper, possession, corners, discipline
    "home_l5_xg_open_play", "home_l5_xg_set_play", "home_l5_xgot", "home_l5_xgota",
    "away_l5_xg_open_play", "away_l5_xg_set_play", "away_l5_xgot", "away_l5_xgota",
    "home_l10_big_chances", "home_l10_big_chances_conceded",
    "away_l10_big_chances", "away_l10_big_chances_conceded",
    "home_l10_shots", "home_l10_shots_conceded",
    "away_l10_shots", "away_l10_shots_conceded",
    "home_l10_shots_on_target", "home_l10_shots_on_target_conceded",
    "away_l10_shots_on_target", "away_l10_shots_on_target_conceded",
    "home_l10_touches_opp_box", "away_l10_touches_opp_box",
    "home_l10_corners", "away_l10_corners",
    "home_l10_possession", "away_l10_possession",
    "home_l10_keeper_saves", "away_l10_keeper_saves",
    "home_l10_clean_sheet", "away_l10_clean_sheet",
    "home_l10_red_cards", "away_l10_red_cards",
    # Finishing & goalkeeping over/under-performance vs xG (short 10 & longer 20)
    "home_l10_finishing_diff", "away_l10_finishing_diff",
    "home_l10_def_diff", "away_l10_def_diff",
    "home_l20_finishing_diff", "away_l20_finishing_diff",
    "home_l20_def_diff", "away_l20_def_diff",
    "home_l10_gf_net", "away_l10_gf_net",
    "home_l10_xg_net", "away_l10_xg_net",
    # Domestic league strength (cross-league calibration for UCL & domestic matchups)
    "home_league_avg_elo", "away_league_avg_elo", "league_elo_diff",
    "home_dom_ppg_adj", "away_dom_ppg_adj",
]

ALL_FEATURE_COLS = CORE_FEATURE_COLS + EXTENDED_EXTRA_COLS


def _parse_utc(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _safe_mean(vals: list[float | None], default: float = np.nan) -> float:
    clean = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not clean:
        return default
    return float(sum(clean) / len(clean))


def _weighted_mean(vals: list[float | None], weights: list[float], default: float = np.nan) -> float:
    num = 0.0
    den = 0.0
    for v, w in zip(vals, weights):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        num += v * w
        den += w
    if den <= 0:
        return default
    return float(num / den)


def load_matches_with_stats(db_path=DB_PATH) -> pd.DataFrame:
    sql = """
        SELECT
            m.match_id, m.league_id, m.league_name, m.season, m.round, m.utc_time,
            m.home_team_id, m.home_team_name, m.away_team_id, m.away_team_name,
            m.home_goals, m.away_goals, m.finished, m.cancelled, m.stats_fetched,
            s.home_clean_sheet, s.away_clean_sheet,
            s.home_possession, s.away_possession,
            s.home_xg, s.away_xg,
            s.home_xg_open_play, s.away_xg_open_play,
            s.home_xg_set_play, s.away_xg_set_play,
            s.home_npxg, s.away_npxg,
            s.home_xgot, s.away_xgot,
            s.home_shots, s.away_shots,
            s.home_shots_on_target, s.away_shots_on_target,
            s.home_shots_inside_box, s.away_shots_inside_box,
            s.home_shots_outside_box, s.away_shots_outside_box,
            s.home_blocked_shots, s.away_blocked_shots,
            s.home_big_chances, s.away_big_chances,
            s.home_big_chances_missed, s.away_big_chances_missed,
            s.home_touches_opp_box, s.away_touches_opp_box,
            s.home_corners, s.away_corners,
            s.home_passes, s.away_passes,
            s.home_accurate_passes, s.away_accurate_passes,
            s.home_keeper_saves, s.away_keeper_saves,
            s.home_fouls, s.away_fouls,
            s.home_yellow_cards, s.away_yellow_cards,
            s.home_red_cards, s.away_red_cards
        FROM matches m
        LEFT JOIN match_stats s ON m.match_id = s.match_id
        WHERE m.cancelled = 0 AND m.finished = 1
          AND m.home_goals IS NOT NULL AND m.away_goals IS NOT NULL
        ORDER BY m.utc_time ASC
    """
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(sql, conn)
    return df


class _StateTracker:
    """Strictly chronological state tracker to prevent any data leakage."""

    def __init__(self) -> None:
        self.elo: dict[str, float] = defaultdict(lambda: ELO_INITIAL)
        self.team_history: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=25))
        self.team_home_hist: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=15))
        self.team_away_hist: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=15))
        # Domestic league points per season: (season, league_id, team_id) -> [points, games]
        self.dom_table: dict[tuple[str, int, str], list[int]] = defaultdict(lambda: [0, 0])
        # Latest known domestic PPG & domestic league membership for each team
        self.latest_dom_ppg: dict[str, float] = {}
        self.team_dom_league: dict[str, int] = {}
        self.league_teams: dict[int, set[str]] = defaultdict(set)
        # Pairwise H2H history: tuple(sorted([id1, id2])) -> list of dicts
        self.h2h: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.last_season_seen: str | None = None
        self.team_names: dict[str, str] = {}

    def maybe_roll_season(self, season: str) -> None:
        if self.last_season_seen is not None and season != self.last_season_seen:
            # Regress Elo partially toward mean to handle transfers/manager changes
            for tid in list(self.elo.keys()):
                self.elo[tid] = ELO_INITIAL + (1.0 - ELO_SEASON_REGRESSION) * (self.elo[tid] - ELO_INITIAL)
            self.league_teams.clear()
        self.last_season_seen = season

    def _league_avg_elo(self, team_id: str) -> float:
        dlid = self.team_dom_league.get(team_id)
        if dlid and self.league_teams[dlid]:
            return float(np.mean([self.elo[t] for t in self.league_teams[dlid]]))
        return ELO_INITIAL

    def _elo_expected(self, r_home: float, r_away: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((r_away - (r_home + ELO_HOME_ADV)) / 400.0))

    def _team_rolling_features(self, team_id: str, dt: datetime, prefix: str) -> dict[str, Any]:
        hist = list(self.team_history[team_id])
        out: dict[str, Any] = {}

        # Rest days & congestion
        if hist:
            last_dt = hist[-1]["dt"]
            rest = (dt - last_dt).total_seconds() / 86400.0
            out[f"{prefix}_rest_days"] = float(np.clip(rest, 1.0, 21.0))
            cutoff = dt - timedelta(days=14)
            out[f"{prefix}_matches_14d"] = sum(1 for h in hist if h["dt"] >= cutoff)
        else:
            out[f"{prefix}_rest_days"] = 7.0
            out[f"{prefix}_matches_14d"] = 1

        out[f"{prefix}_elo"] = self.elo[team_id]
        out[f"{prefix}_dom_ppg"] = self.latest_dom_ppg.get(team_id, 1.35)

        # Rolling windows (5 & 10) with mild recency decay
        for w_size in (5, 10):
            recent = hist[-w_size:]
            if recent:
                weights = [0.90 ** (len(recent) - 1 - i) for i in range(len(recent))]
            else:
                weights = []
            tag = f"{prefix}_l{w_size}"
            out[f"{tag}_gf"] = _weighted_mean([r["gf"] for r in recent], weights)
            out[f"{tag}_ga"] = _weighted_mean([r["ga"] for r in recent], weights)
            out[f"{tag}_xg"] = _weighted_mean([r["xg"] for r in recent], weights)
            out[f"{tag}_xga"] = _weighted_mean([r["xga"] for r in recent], weights)
            out[f"{tag}_npxg"] = _weighted_mean([r["npxg"] for r in recent], weights)
            out[f"{tag}_npxga"] = _weighted_mean([r["npxga"] for r in recent], weights)
            out[f"{tag}_ppg"] = _weighted_mean([r["pts"] for r in recent], weights)

            if w_size == 5:
                out[f"{tag}_xg_open_play"] = _weighted_mean([r["xg_open_play"] for r in recent], weights)
                out[f"{tag}_xg_set_play"] = _weighted_mean([r["xg_set_play"] for r in recent], weights)
                out[f"{tag}_xgot"] = _weighted_mean([r["xgot"] for r in recent], weights)
                out[f"{tag}_xgota"] = _weighted_mean([r["xgota"] for r in recent], weights)

            if w_size == 10:
                out[f"{tag}_big_chances"] = _weighted_mean([r["big_chances"] for r in recent], weights)
                out[f"{tag}_big_chances_conceded"] = _weighted_mean([r["big_chances_conceded"] for r in recent], weights)
                out[f"{tag}_shots"] = _weighted_mean([r["shots"] for r in recent], weights)
                out[f"{tag}_shots_conceded"] = _weighted_mean([r["shots_conceded"] for r in recent], weights)
                out[f"{tag}_shots_on_target"] = _weighted_mean([r["shots_on_target"] for r in recent], weights)
                out[f"{tag}_shots_on_target_conceded"] = _weighted_mean([r["shots_on_target_conceded"] for r in recent], weights)
                out[f"{tag}_touches_opp_box"] = _weighted_mean([r["touches_opp_box"] for r in recent], weights)
                out[f"{tag}_corners"] = _weighted_mean([r["corners"] for r in recent], weights)
                out[f"{tag}_possession"] = _weighted_mean([r["possession"] for r in recent], weights)
                out[f"{tag}_keeper_saves"] = _weighted_mean([r["keeper_saves"] for r in recent], weights)
                out[f"{tag}_clean_sheet"] = _weighted_mean([r["clean_sheet"] for r in recent], weights)
                out[f"{tag}_red_cards"] = _weighted_mean([r["red_cards"] for r in recent], weights)

                # Opponent-adjusted xG / xGA (scaled by opponent Elo ratio)
                adj_xg_vals = []
                adj_xga_vals = []
                for r in recent:
                    if r["xg"] is not None:
                        opp_factor = 1.0 + (r["opp_elo"] - ELO_INITIAL) / 1000.0
                        adj_xg_vals.append(r["xg"] * max(0.75, min(1.30, opp_factor)))
                    else:
                        adj_xg_vals.append(None)
                    if r["xga"] is not None:
                        opp_factor = 1.0 - (r["opp_elo"] - ELO_INITIAL) / 1000.0
                        adj_xga_vals.append(r["xga"] * max(0.75, min(1.30, opp_factor)))
                    else:
                        adj_xga_vals.append(None)
                out[f"{prefix}_adj_l10_xg"] = _weighted_mean(adj_xg_vals, weights)
                out[f"{prefix}_adj_l10_xga"] = _weighted_mean(adj_xga_vals, weights)

                # Finishing & defensive efficiency vs xG (10-match)
                l10_gf, l10_ga = out[f"{tag}_gf"], out[f"{tag}_ga"]
                l10_xg, l10_xga = out[f"{tag}_xg"], out[f"{tag}_xga"]
                out[f"{tag}_finishing_diff"] = (l10_gf - l10_xg) if (_is_valid(l10_gf) and _is_valid(l10_xg)) else np.nan
                out[f"{tag}_def_diff"] = (l10_ga - l10_xga) if (_is_valid(l10_ga) and _is_valid(l10_xga)) else np.nan
                out[f"{tag}_gf_net"] = (l10_gf - l10_ga) if (_is_valid(l10_gf) and _is_valid(l10_ga)) else np.nan
                out[f"{tag}_xg_net"] = (l10_xg - l10_xga) if (_is_valid(l10_xg) and _is_valid(l10_xga)) else np.nan

        # Longer 20-match finishing / defensive efficiency (separates real skill from short-term luck)
        recent20 = hist[-20:]
        if recent20:
            w20 = [0.95 ** (len(recent20) - 1 - i) for i in range(len(recent20))]
            r20_gf = _weighted_mean([r["gf"] for r in recent20], w20)
            r20_ga = _weighted_mean([r["ga"] for r in recent20], w20)
            r20_xg = _weighted_mean([r["xg"] for r in recent20], w20)
            r20_xga = _weighted_mean([r["xga"] for r in recent20], w20)
            out[f"{prefix}_l20_finishing_diff"] = (r20_gf - r20_xg) if (_is_valid(r20_gf) and _is_valid(r20_xg)) else np.nan
            out[f"{prefix}_l20_def_diff"] = (r20_ga - r20_xga) if (_is_valid(r20_ga) and _is_valid(r20_xga)) else np.nan
        else:
            out[f"{prefix}_l20_finishing_diff"] = np.nan
            out[f"{prefix}_l20_def_diff"] = np.nan

        # Venue-specific last 5 matches
        venue_hist = list(self.team_home_hist[team_id] if prefix == "home" else self.team_away_hist[team_id])[-5:]
        out[f"{prefix}_venue_l5_gf"] = _safe_mean([r["gf"] for r in venue_hist])
        out[f"{prefix}_venue_l5_ga"] = _safe_mean([r["ga"] for r in venue_hist])
        out[f"{prefix}_venue_l5_xg"] = _safe_mean([r["xg"] for r in venue_hist])
        out[f"{prefix}_venue_l5_xga"] = _safe_mean([r["xga"] for r in venue_hist])
        return out

    def _h2h_features(self, home_id: str, away_id: str) -> dict[str, Any]:
        key = tuple(sorted([home_id, away_id]))
        meetings = self.h2h.get(key, [])
        n = len(meetings)
        prior_strength = 3.0  # Bayesian shrinkage toward league average
        prior_home_gf = 1.50
        prior_away_gf = 1.25
        prior_home_win = 0.45

        if n == 0:
            return {
                "h2h_count": 0,
                "h2h_home_gf_shrunk": prior_home_gf,
                "h2h_away_gf_shrunk": prior_away_gf,
                "h2h_home_win_rate_shrunk": prior_home_win,
            }

        home_gf_sum = 0.0
        away_gf_sum = 0.0
        home_wins = 0.0
        for m in meetings:
            if m["home_id"] == home_id:
                hg, ag = m["home_goals"], m["away_goals"]
            else:
                hg, ag = m["away_goals"], m["home_goals"]
            home_gf_sum += hg
            away_gf_sum += ag
            if hg > ag:
                home_wins += 1.0
            elif hg == ag:
                home_wins += 0.5

        return {
            "h2h_count": n,
            "h2h_home_gf_shrunk": (home_gf_sum + prior_strength * prior_home_gf) / (n + prior_strength),
            "h2h_away_gf_shrunk": (away_gf_sum + prior_strength * prior_away_gf) / (n + prior_strength),
            "h2h_home_win_rate_shrunk": (home_wins + prior_strength * prior_home_win) / (n + prior_strength),
        }

    def compute_pre_match_features(
        self,
        home_id: str,
        away_id: str,
        league_id: int,
        season: str,
        dt: datetime,
    ) -> dict[str, Any]:
        feats: dict[str, Any] = {
            "is_ucl": 1 if not LEAGUES.get(league_id, {}).get("is_domestic", True) else 0,
        }
        h_feats = self._team_rolling_features(home_id, dt, "home")
        a_feats = self._team_rolling_features(away_id, dt, "away")
        feats.update(h_feats)
        feats.update(a_feats)

        feats["elo_diff"] = feats["home_elo"] - feats["away_elo"]
        h_lg_elo = self._league_avg_elo(home_id)
        a_lg_elo = self._league_avg_elo(away_id)
        feats["home_league_avg_elo"] = h_lg_elo
        feats["away_league_avg_elo"] = a_lg_elo
        feats["league_elo_diff"] = h_lg_elo - a_lg_elo
        feats["home_dom_ppg_adj"] = feats["home_dom_ppg"] * (h_lg_elo / ELO_INITIAL)
        feats["away_dom_ppg_adj"] = feats["away_dom_ppg"] * (a_lg_elo / ELO_INITIAL)
        feats.update(self._h2h_features(home_id, away_id))

        # Interaction features (attack vs opponent defense)
        h_xg = feats.get("home_l10_xg")
        a_xga = feats.get("away_l10_xga")
        a_xg = feats.get("away_l10_xg")
        h_xga = feats.get("home_l10_xga")
        feats["attack_vs_def_home_xg"] = (
            (h_xg + a_xga) / 2.0 if _is_valid(h_xg) and _is_valid(a_xga) else np.nan
        )
        feats["attack_vs_def_away_xg"] = (
            (a_xg + h_xga) / 2.0 if _is_valid(a_xg) and _is_valid(h_xga) else np.nan
        )

        h_gf = feats.get("home_l10_gf")
        a_ga = feats.get("away_l10_ga")
        a_gf = feats.get("away_l10_gf")
        h_ga = feats.get("home_l10_ga")
        feats["attack_vs_def_home_gf"] = (
            (h_gf + a_ga) / 2.0 if _is_valid(h_gf) and _is_valid(a_ga) else np.nan
        )
        feats["attack_vs_def_away_gf"] = (
            (a_gf + h_ga) / 2.0 if _is_valid(a_gf) and _is_valid(h_ga) else np.nan
        )
        return feats

    def update_after_match(self, row: dict[str, Any], dt: datetime) -> None:
        h_id = str(row["home_team_id"])
        a_id = str(row["away_team_id"])
        self.team_names[h_id] = str(row["home_team_name"])
        self.team_names[a_id] = str(row["away_team_name"])

        hg = float(row["home_goals"])
        ag = float(row["away_goals"])
        league_id = int(row["league_id"])
        season = str(row["season"])
        is_domestic = LEAGUES.get(league_id, {}).get("is_domestic", True)

        h_elo_pre = self.elo[h_id]
        a_elo_pre = self.elo[a_id]

        # Points
        if hg > ag:
            h_pts, a_pts = 3.0, 0.0
            actual_h = 1.0
        elif hg == ag:
            h_pts, a_pts = 1.0, 1.0
            actual_h = 0.5
        else:
            h_pts, a_pts = 0.0, 3.0
            actual_h = 0.0

        # Helper to safely convert pandas NaN/None to float | None
        def _val(col: str) -> float | None:
            v = row.get(col)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return None
            return float(v)

        h_rec = {
            "dt": dt,
            "match_id": row["match_id"],
            "league_id": league_id,
            "season": season,
            "venue": "H",
            "opp_id": a_id,
            "opp_name": row["away_team_name"],
            "opp_elo": a_elo_pre,
            "gf": hg,
            "ga": ag,
            "pts": h_pts,
            "xg": _val("home_xg"),
            "xga": _val("away_xg"),
            "npxg": _val("home_npxg"),
            "npxga": _val("away_npxg"),
            "xg_open_play": _val("home_xg_open_play"),
            "xg_set_play": _val("home_xg_set_play"),
            "xgot": _val("home_xgot"),
            "xgota": _val("away_xgot"),
            "big_chances": _val("home_big_chances"),
            "big_chances_conceded": _val("away_big_chances"),
            "shots": _val("home_shots"),
            "shots_conceded": _val("away_shots"),
            "shots_on_target": _val("home_shots_on_target"),
            "shots_on_target_conceded": _val("away_shots_on_target"),
            "touches_opp_box": _val("home_touches_opp_box"),
            "corners": _val("home_corners"),
            "possession": _val("home_possession"),
            "keeper_saves": _val("home_keeper_saves"),
            "clean_sheet": 1.0 if ag == 0 else 0.0,
            "red_cards": _val("home_red_cards"),
        }
        a_rec = {
            "dt": dt,
            "match_id": row["match_id"],
            "league_id": league_id,
            "season": season,
            "venue": "A",
            "opp_id": h_id,
            "opp_name": row["home_team_name"],
            "opp_elo": h_elo_pre,
            "gf": ag,
            "ga": hg,
            "pts": a_pts,
            "xg": _val("away_xg"),
            "xga": _val("home_xg"),
            "npxg": _val("away_npxg"),
            "npxga": _val("home_npxg"),
            "xg_open_play": _val("away_xg_open_play"),
            "xg_set_play": _val("away_xg_set_play"),
            "xgot": _val("away_xgot"),
            "xgota": _val("home_xgot"),
            "big_chances": _val("away_big_chances"),
            "big_chances_conceded": _val("home_big_chances"),
            "shots": _val("away_shots"),
            "shots_conceded": _val("home_shots"),
            "shots_on_target": _val("away_shots_on_target"),
            "shots_on_target_conceded": _val("home_shots_on_target"),
            "touches_opp_box": _val("away_touches_opp_box"),
            "corners": _val("away_corners"),
            "possession": _val("away_possession"),
            "keeper_saves": _val("away_keeper_saves"),
            "clean_sheet": 1.0 if hg == 0 else 0.0,
            "red_cards": _val("away_red_cards"),
        }

        self.team_history[h_id].append(h_rec)
        self.team_history[a_id].append(a_rec)
        self.team_home_hist[h_id].append(h_rec)
        self.team_away_hist[a_id].append(a_rec)

        # Update H2H
        pair_key = tuple(sorted([h_id, a_id]))
        self.h2h[pair_key].append(
            {
                "dt": dt,
                "date": row["utc_time"][:10],
                "league_name": row.get("league_name", ""),
                "home_id": h_id,
                "away_id": a_id,
                "home_name": row["home_team_name"],
                "away_name": row["away_team_name"],
                "home_goals": int(hg),
                "away_goals": int(ag),
            }
        )

        # Update Domestic PPG table & league membership
        if is_domestic:
            self.team_dom_league[h_id] = league_id
            self.team_dom_league[a_id] = league_id
            self.league_teams[league_id].add(h_id)
            self.league_teams[league_id].add(a_id)

            h_entry = self.dom_table[(season, league_id, h_id)]
            h_entry[0] += int(h_pts)
            h_entry[1] += 1
            self.latest_dom_ppg[h_id] = h_entry[0] / h_entry[1]

            a_entry = self.dom_table[(season, league_id, a_id)]
            a_entry[0] += int(a_pts)
            a_entry[1] += 1
            self.latest_dom_ppg[a_id] = a_entry[0] / a_entry[1]

        # Update Elo with margin-of-victory multiplier
        exp_h = self._elo_expected(h_elo_pre, a_elo_pre)
        k = ELO_K_DOMESTIC if is_domestic else ELO_K_UCL
        gd = abs(hg - ag)
        mov_mult = 1.0 if gd <= 1 else (1.5 if gd == 2 else (1.75 + (gd - 3) / 8.0))
        delta = k * mov_mult * (actual_h - exp_h)
        self.elo[h_id] = h_elo_pre + delta
        self.elo[a_id] = a_elo_pre - delta


def _is_valid(v: Any) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def build_feature_dataset(db_path=DB_PATH) -> pd.DataFrame:
    df_raw = load_matches_with_stats(db_path)
    if df_raw.empty:
        raise RuntimeError("No finished matches found in database. Run update_data.py first.")

    tracker = _StateTracker()
    records: list[dict[str, Any]] = []

    for row in df_raw.to_dict(orient="records"):
        dt = _parse_utc(row["utc_time"])
        season = str(row["season"])
        tracker.maybe_roll_season(season)

        feats = tracker.compute_pre_match_features(
            home_id=str(row["home_team_id"]),
            away_id=str(row["away_team_id"]),
            league_id=int(row["league_id"]),
            season=season,
            dt=dt,
        )
        feats.update(
            {
                "match_id": row["match_id"],
                "league_id": int(row["league_id"]),
                "league_name": row["league_name"],
                "season": season,
                "round": row["round"],
                "utc_time": row["utc_time"],
                "home_team_id": str(row["home_team_id"]),
                "home_team_name": row["home_team_name"],
                "away_team_id": str(row["away_team_id"]),
                "away_team_name": row["away_team_name"],
                "home_goals": int(row["home_goals"]),
                "away_goals": int(row["away_goals"]),
                "home_history_len": len(tracker.team_history[str(row["home_team_id"])]),
                "away_history_len": len(tracker.team_history[str(row["away_team_id"])]),
                "stats_fetched": int(row.get("stats_fetched") or 0),
            }
        )
        records.append(feats)
        tracker.update_after_match(row, dt)

    return pd.DataFrame(records)


def build_live_state_and_context(
    home_team_id: str,
    away_team_id: str,
    league_id: int = 47,
    match_utc: datetime | None = None,
    db_path=DB_PATH,
) -> dict[str, Any]:
    """Replay all historical matches strictly up to match_utc and return live features + readable form/H2H."""
    df_raw = load_matches_with_stats(db_path)
    tracker = _StateTracker()
    target_dt = match_utc or datetime.now(timezone.utc)

    for row in df_raw.to_dict(orient="records"):
        dt = _parse_utc(row["utc_time"])
        if dt >= target_dt:
            break
        tracker.maybe_roll_season(str(row["season"]))
        tracker.update_after_match(row, dt)

    latest_season = tracker.last_season_seen or "2026/2027"
    feats = tracker.compute_pre_match_features(
        home_id=home_team_id,
        away_id=away_team_id,
        league_id=league_id,
        season=latest_season,
        dt=target_dt,
    )

    def _summarize_form(team_id: str, n: int = 5) -> dict[str, Any]:
        hist = list(tracker.team_history[team_id])
        recent = hist[-n:]
        recent10 = hist[-10:]
        wdl = "".join("W" if r["pts"] == 3 else ("D" if r["pts"] == 1 else "L") for r in recent)
        return {
            "elo": round(tracker.elo[team_id], 1),
            "dom_ppg": round(tracker.latest_dom_ppg.get(team_id, 1.35), 2),
            "wdl_last5": wdl,
            "matches_played": len(hist),
            "last5_gf": round(_safe_mean([r["gf"] for r in recent], 0.0), 2),
            "last5_ga": round(_safe_mean([r["ga"] for r in recent], 0.0), 2),
            "last5_xg": round(_safe_mean([r["xg"] for r in recent], 0.0), 2),
            "last5_xga": round(_safe_mean([r["xga"] for r in recent], 0.0), 2),
            "last10_gf": round(_safe_mean([r["gf"] for r in recent10], 0.0), 2),
            "last10_ga": round(_safe_mean([r["ga"] for r in recent10], 0.0), 2),
            "last10_xg": round(_safe_mean([r["xg"] for r in recent10], 0.0), 2),
            "last10_xga": round(_safe_mean([r["xga"] for r in recent10], 0.0), 2),
            "recent_matches": [
                {
                    "date": r["dt"].strftime("%Y-%m-%d"),
                    "venue": r["venue"],
                    "opp": r["opp_name"],
                    "score": f"{int(r['gf'])}-{int(r['ga'])}",
                    "xg": r["xg"],
                    "xga": r["xga"],
                }
                for r in reversed(recent)
            ],
        }

    pair_key = tuple(sorted([home_team_id, away_team_id]))
    meetings = list(reversed(tracker.h2h.get(pair_key, [])))
    h_wins = d_cnt = a_wins = 0
    h_goals = a_goals = 0
    for m in meetings:
        if m["home_id"] == home_team_id:
            hg, ag = m["home_goals"], m["away_goals"]
        else:
            hg, ag = m["away_goals"], m["home_goals"]
        h_goals += hg
        a_goals += ag
        if hg > ag:
            h_wins += 1
        elif hg == ag:
            d_cnt += 1
        else:
            a_wins += 1

    return {
        "features": feats,
        "home_name": tracker.team_names.get(home_team_id, home_team_id),
        "away_name": tracker.team_names.get(away_team_id, away_team_id),
        "home_form": _summarize_form(home_team_id, 5),
        "away_form": _summarize_form(away_team_id, 5),
        "h2h": {
            "count": len(meetings),
            "home_wins": h_wins,
            "draws": d_cnt,
            "away_wins": a_wins,
            "home_goals_avg": round(h_goals / len(meetings), 2) if meetings else None,
            "away_goals_avg": round(a_goals / len(meetings), 2) if meetings else None,
            "recent_meetings": meetings[:5],
        },
    }
