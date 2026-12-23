import argparse
import difflib
import json
from datetime import datetime, timezone

import joblib
import pandas as pd

from config import DB_PATH, LEAGUES, MODELS_DIR
from src.crawler import fetch_missing_stats, sync_all_fixtures
from src.db import get_connection
from src.features import build_live_state_and_context
from src.models import derive_match_probabilities


def list_all_teams() -> dict[str, tuple[str, int]]:
    """Return {team_name: (team_id, primary_domestic_league_id)}."""
    with get_connection(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT home_team_id AS tid, home_team_name AS name, league_id
            FROM matches
            UNION
            SELECT away_team_id AS tid, away_team_name AS name, league_id
            FROM matches
            """
        ).fetchall()

    team_leagues: dict[str, list[int]] = {}
    name_to_id: dict[str, str] = {}
    for r in rows:
        name = str(r["name"])
        tid = str(r["tid"])
        lid = int(r["league_id"])
        name_to_id[name] = tid
        team_leagues.setdefault(tid, []).append(lid)

    result: dict[str, tuple[str, int]] = {}
    for name, tid in name_to_id.items():
        dom_leagues = [lid for lid in team_leagues[tid] if LEAGUES.get(lid, {}).get("is_domestic", False)]
        primary_lid = max(set(dom_leagues), key=dom_leagues.count) if dom_leagues else 42
        result[name] = (tid, primary_lid)
    return result


def resolve_team(query: str, teams: dict[str, tuple[str, int]]) -> tuple[str, str, int]:
    q = query.strip().lower()
    # Exact or substring match first
    exact = [name for name in teams if name.lower() == q]
    if exact:
        n = exact[0]
        return n, teams[n][0], teams[n][1]

    aliases = {
        "real": "Real Madrid",
        "rm": "Real Madrid",
        "madrid": "Real Madrid",
        "man united": "Manchester United",
        "man utd": "Manchester United",
        "mu": "Manchester United",
        "man city": "Manchester City",
        "mc": "Manchester City",
        "spurs": "Tottenham Hotspur",
        "tottenham": "Tottenham Hotspur",
        "barca": "Barcelona",
        "fcb": "Barcelona",
        "psg": "Paris Saint-Germain",
        "bayern": "Bayern München",
        "munich": "Bayern München",
        "inter": "Inter",
        "ac milan": "Milan",
        "atletico": "Atlético Madrid",
        "dortmund": "Borussia Dortmund",
        "bvb": "Borussia Dortmund",
        "newcastle": "Newcastle United",
        "psv": "PSV Eindhoven",
        "sporting": "Sporting CP",
        "porto": "FC Porto",
        "brugge": "Club Brugge",
    }
    if q in aliases and aliases[q] in teams:
        n = aliases[q]
        return n, teams[n][0], teams[n][1]

    contains = [name for name in teams if q in name.lower()]
    if contains:
        contains.sort(key=len)
        n = contains[0]
        return n, teams[n][0], teams[n][1]

    matches = difflib.get_close_matches(query, list(teams.keys()), n=3, cutoff=0.45)
    if matches:
        n = matches[0]
        return n, teams[n][0], teams[n][1]

    raise ValueError(f"Could not find team matching '{query}'. Try --list-teams to see valid names.")


def print_form_block(label: str, name: str, form: dict) -> None:
    print(f"\n[{label}] {name} | Elo: {form['elo']} | Domestic PPG: {form['dom_ppg']}")
    print(
        f"  Last 5 : {form['wdl_last5'] or '-'} | "
        f"GF {form['last5_gf']:.2f} - GA {form['last5_ga']:.2f} | "
        f"xG {form['last5_xg']:.2f} - xGA {form['last5_xga']:.2f}"
    )
    print(
        f"  Last 10: GF {form['last10_gf']:.2f} - GA {form['last10_ga']:.2f} | "
        f"xG {form['last10_xg']:.2f} - xGA {form['last10_xga']:.2f}"
    )
    if form["recent_matches"]:
        print("  Recent matches:")
        for m in form["recent_matches"]:
            xg_str = f" (xG {m['xg']:.2f}-{m['xga']:.2f})" if m["xg"] is not None and m["xga"] is not None else ""
            print(f"    {m['date']} ({m['venue']}) vs {m['opp']:22s} {m['score']}{xg_str}")


def load_metrics_meta() -> dict:
    meta_path = MODELS_DIR / "metrics.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def list_available_models() -> list[str]:
    names = [
        p.stem for p in sorted(MODELS_DIR.glob("*.joblib"))
        if p.stem != "best_model"
    ]
    return names


def resolve_model_path(model_arg: str):
    if model_arg == "best":
        return MODELS_DIR / "best_model.joblib"
    target = model_arg.strip().lower()
    path = MODELS_DIR / f"{target}.joblib"
    if path.exists():
        return path
    available = list_available_models()
    raise FileNotFoundError(
        f"Model '{model_arg}' not found. Available: {available} (or use 'best' / 'all')."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict football match scoreline using trained ML model.")
    parser.add_argument("--home", type=str, help="Home team name (e.g. 'Arsenal')")
    parser.add_argument("--away", type=str, help="Away team name (e.g. 'Manchester United')")
    parser.add_argument("--ucl", action="store_true", help="Mark fixture as UEFA Champions League.")
    parser.add_argument("--uel", action="store_true", help="Mark fixture as UEFA Europa League.")
    parser.add_argument(
        "--model",
        type=str,
        default="best",
        help="Model to use: 'best' (default), 'poisson', 'gbdt', exact name, or 'all' to compare all models.",
    )
    parser.add_argument("--list-models", action="store_true", help="List available trained models and test metrics.")
    parser.add_argument("--update", action="store_true", help="Run a quick current-season update before predicting.")
    parser.add_argument("--list-teams", action="store_true", help="List available team names in database.")
    args = parser.parse_args()

    if args.list_models:
        meta = load_metrics_meta()
        best_name = meta.get("best_model", "")
        print("\n=== Available Trained Models ===")
        print(f"{'Model':24s} | {'RPS':>6s} | {'LogLoss':>7s} | {'W/D/L%':>6s} | {'Exact%':>6s}")
        print("-" * 62)
        for r in meta.get("metrics", []):
            if r["model"] == "baseline_mean":
                continue
            tag = " *" if r["model"] == best_name else ""
            print(
                f"{r['model'] + tag:24s} | {r['rps_outcome']:6.4f} | "
                f"{r['log_loss_outcome']:7.4f} | {r['acc_outcome']*100:5.1f}% | {r['acc_exact_score']*100:5.1f}%"
            )
        if best_name:
            print(f"\n  (* = default best model: {best_name})")
        return

    if args.update:
        print("=== Running quick real-time update (2026/2027) ===")
        sync_all_fixtures(seasons=["2026/2027"])
        fetch_missing_stats(seasons=["2026/2027"], workers=4)

    teams = list_all_teams()
    if args.list_teams:
        for name in sorted(teams.keys()):
            print(f"  - {name}")
        return

    if not args.home or not args.away:
        parser.error("Please provide both --home and --away (or use --list-teams / --list-models).")

    home_name, home_id, home_lid = resolve_team(args.home, teams)
    away_name, away_id, away_lid = resolve_team(args.away, teams)

    if args.uel:
        league_id = 73
    elif args.ucl or (home_lid != away_lid):
        league_id = 42
    else:
        league_id = home_lid
    comp_label = LEAGUES.get(league_id, {}).get("name", "Football")

    ctx = build_live_state_and_context(
        home_team_id=home_id,
        away_team_id=away_id,
        league_id=league_id,
        match_utc=datetime.now(timezone.utc),
    )

    X = pd.DataFrame([ctx["features"]])

    if args.model.strip().lower() == "all":
        model_names = list_available_models()
        if not model_names:
            raise FileNotFoundError(f"No trained models found in {MODELS_DIR}. Run `python train.py` first.")
        meta = load_metrics_meta()
        best_name = meta.get("best_model", "")

        print("=" * 72)
        print(f"  MATCH PREVIEW: {home_name} (Home) vs {away_name} (Away)")
        print(f"  Competition  : {comp_label} | Mode: compare all models")
        print("=" * 72)
        print_form_block("HOME FORM", home_name, ctx["home_form"])
        print_form_block("AWAY FORM", away_name, ctx["away_form"])

        h2h = ctx["h2h"]
        print(f"\n[HEAD-TO-HEAD] Last {h2h['count']} meetings (since 2024/25)")
        if h2h["count"] == 0:
            print("  No recorded meetings between these two teams in the database.")
        else:
            print(
                f"  Record: {home_name} {h2h['home_wins']}W - {h2h['draws']}D - {h2h['away_wins']}W {away_name} | "
                f"Avg Goals: {h2h['home_goals_avg']:.2f} - {h2h['away_goals_avg']:.2f}"
            )

        print("\n" + "=" * 72)
        print("  ALL MODELS COMPARISON")
        print("=" * 72)
        print(f"  {'Model':24s} | {'λ H-A':>11s} | {'H Win':>6s} | {'Draw':>6s} | {'A Win':>6s} | {'Top1':>5s}")
        print("  " + "-" * 68)
        for mname in model_names:
            m = joblib.load(MODELS_DIR / f"{mname}.joblib")
            lh_a, la_a = m.predict(X)
            res = derive_match_probabilities(float(lh_a[0]), float(la_a[0]), top_k=1)
            star = "*" if mname == best_name else " "
            top1 = res["top_scores"][0]["score"]
            print(
                f"  {mname + star:24s} | {res['lambda_home']:4.2f} - {res['lambda_away']:4.2f} | "
                f"{res['p_home']*100:5.1f}% | {res['p_draw']*100:5.1f}% | {res['p_away']*100:5.1f}% | {top1:>5s}"
            )
        print("=" * 72)
        return

    model_path = resolve_model_path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run `python train.py` first.")

    model = joblib.load(model_path)
    lam_h_arr, lam_a_arr = model.predict(X)
    res = derive_match_probabilities(float(lam_h_arr[0]), float(lam_a_arr[0]), top_k=5)

    print("=" * 68)
    print(f"  MATCH PREVIEW: {home_name} (Home) vs {away_name} (Away)")
    print(f"  Competition  : {comp_label} | Model: {model.name}")
    print("=" * 68)

    # 1. Current Form
    print_form_block("HOME FORM", home_name, ctx["home_form"])
    print_form_block("AWAY FORM", away_name, ctx["away_form"])

    # 2. Head-to-Head
    h2h = ctx["h2h"]
    print(f"\n[HEAD-TO-HEAD] Last {h2h['count']} meetings (since 2024/25)")
    if h2h["count"] == 0:
        print("  No recorded meetings between these two teams in the database.")
    else:
        print(
            f"  Record: {home_name} {h2h['home_wins']}W - {h2h['draws']}D - {h2h['away_wins']}W {away_name} | "
            f"Avg Goals: {h2h['home_goals_avg']:.2f} - {h2h['away_goals_avg']:.2f}"
        )
        for m in h2h["recent_meetings"]:
            print(f"    {m['date']} ({m['league_name']}): {m['home_name']} {m['home_goals']}-{m['away_goals']} {m['away_name']}")

    # 3. Prediction
    print("\n" + "=" * 68)
    print("  MODEL PREDICTION")
    print("=" * 68)
    print(f"  Expected Goals (λ): {home_name} {res['lambda_home']:.2f}  -  {res['lambda_away']:.2f} {away_name}")
    print(
        f"  Win / Draw / Loss : "
        f"{home_name} {res['p_home']*100:.1f}% | Draw {res['p_draw']*100:.1f}% | {away_name} {res['p_away']*100:.1f}%"
    )
    print("\n  Top 5 Most Likely Scorelines:")
    for idx, sc in enumerate(res["top_scores"], start=1):
        bar = "█" * int(round(sc["prob"] * 100))
        print(f"    {idx}. {sc['score']:>3s}  ({sc['prob']*100:5.1f}%)  {bar}")
    print("=" * 68)


if __name__ == "__main__":
    main()
