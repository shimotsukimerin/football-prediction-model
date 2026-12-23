from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "football.db"
FEATURES_PATH = DATA_DIR / "features.parquet"
FEATURES_CSV_PATH = DATA_DIR / "features.csv"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# FotMob competition IDs and URL slugs
LEAGUES = {
    47: {"name": "Premier League", "slug": "premier-league", "is_domestic": True},
    87: {"name": "La Liga", "slug": "laliga", "is_domestic": True},
    55: {"name": "Serie A", "slug": "serie-a", "is_domestic": True},
    54: {"name": "Bundesliga", "slug": "bundesliga", "is_domestic": True},
    53: {"name": "Ligue 1", "slug": "ligue-1", "is_domestic": True},
    57: {"name": "Eredivisie", "slug": "eredivisie", "is_domestic": True},
    61: {"name": "Liga Portugal", "slug": "liga-portugal", "is_domestic": True},
    40: {"name": "Belgian Pro League", "slug": "first-division", "is_domestic": True},
    42: {"name": "Champions League", "slug": "champions-league", "is_domestic": False},
    73: {"name": "Europa League", "slug": "europa-league", "is_domestic": False},
}

# Seasons to collect (chronological order)
SEASONS = ["2024/2025", "2025/2026", "2026/2027"]

# FotMob HTTP headers
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Stat keys to extract from FotMob matchDetails __NEXT_DATA__
# Maps FotMob stat key -> normalized column base name (stored as home_<name> & away_<name>)
STAT_KEY_MAP = {
    "BallPossesion": "possession",
    "expected_goals": "xg",
    "expected_goals_open_play": "xg_open_play",
    "expected_goals_set_play": "xg_set_play",
    "expected_goals_non_penalty": "npxg",
    "expected_goals_on_target": "xgot",
    "total_shots": "shots",
    "ShotsOnTarget": "shots_on_target",
    "shots_inside_box": "shots_inside_box",
    "shots_outside_box": "shots_outside_box",
    "blocked_shots": "blocked_shots",
    "big_chance": "big_chances",
    "big_chance_missed_title": "big_chances_missed",
    "touches_opp_box": "touches_opp_box",
    "corners": "corners",
    "passes": "passes",
    "accurate_passes": "accurate_passes",
    "long_balls_accurate": "long_balls_accurate",
    "accurate_crosses": "accurate_crosses",
    "keeper_saves": "keeper_saves",
    "matchstats.headers.tackles": "tackles",
    "interceptions": "interceptions",
    "clearances": "clearances",
    "duel_won": "duels_won",
    "fouls": "fouls",
    "yellow_cards": "yellow_cards",
    "red_cards": "red_cards",
    "Offsides": "offsides",
}

# Feature engineering parameters
ELO_INITIAL = 1500.0
ELO_K_DOMESTIC = 24.0
ELO_K_UCL = 30.0
ELO_HOME_ADV = 65.0
ELO_SEASON_REGRESSION = 0.20  # pull 20% toward mean at the start of a new season

# Maximum goals in score matrix (0..MAX_GOALS)
MAX_GOALS = 9
