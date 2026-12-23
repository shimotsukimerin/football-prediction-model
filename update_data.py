import argparse

from config import LEAGUES, SEASONS
from src.crawler import fetch_missing_stats, print_status, sync_all_fixtures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Incrementally crawl and update FotMob data (Top 5 leagues + UCL)."
    )
    parser.add_argument(
        "--current-only",
        action="store_true",
        help=f"Fast real-time update: only sync the latest season ({SEASONS[-1]}).",
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=None,
        help="Specific seasons to sync, e.g. 2024/2025 2025/2026 2026/2027",
    )
    parser.add_argument(
        "--leagues",
        nargs="+",
        type=int,
        default=None,
        help=f"Specific FotMob league IDs (default: all {list(LEAGUES.keys())})",
    )
    parser.add_argument(
        "--fixtures-only",
        action="store_true",
        help="Only refresh fixtures & scores without crawling per-match stats.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of new match stats to fetch in this run.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent threads for match stats crawling (default: 4).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.25,
        help="Per-request polite delay in seconds (default: 0.25).",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Only show local database summary.",
    )
    args = parser.parse_args()

    if args.status:
        print_status()
        return

    seasons = [SEASONS[-1]] if args.current_only else (args.seasons or SEASONS)
    print(f"=== Syncing fixtures for seasons: {seasons} ===")
    sync_all_fixtures(seasons=seasons, league_ids=args.leagues)

    if not args.fixtures_only:
        print("\n=== Fetching missing match stats ===")
        fetch_missing_stats(
            seasons=seasons,
            league_ids=args.leagues,
            limit=args.limit,
            workers=args.workers,
            delay=args.delay,
        )

    print_status()


if __name__ == "__main__":
    main()
