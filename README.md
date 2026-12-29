# Football Match Score & Outcome Prediction Model

A lightweight ML pipeline for predicting **football match scorelines** and **Win / Draw / Loss (W/D/L) probabilities** across the **Top 8 European domestic leagues** (Premier League, La Liga, Serie A, Bundesliga, Ligue 1, Eredivisie, Liga Portugal, Belgian Pro League) and **UEFA club competitions** (Champions League & Europa League).

> Full methodology, mathematical formulation, feature engineering (107 features), ablation studies, and per-competition chronological backtests are documented in **[REPORT.md](./REPORT.md)**.

---

## Disclaimer

**This project is non-commercial.** Credits to FotMob for the data.

This project is built strictly for personal interest, educational, and research purposes. I do not encourage or promote betting in any form, especially as it is prohibited under the laws of the **Socialist Republic of Vietnam**. As we say, *cờ bạc là bác thằng bần*.

Raw match data is not stored or redistributed in this repository; users fetch data directly via the included incremental crawler.

---

## Quick Results Snapshot

Strict chronological out-of-sample backtest across **1,348 matches** (`2026-05-16` → `2026-12-22`, trained on `5,388` prior matches from `2024/25` – `2026/27` with 100% FotMob stats coverage):

| Model | MAE | RMSE | LogLoss | RPS ↓ | W/D/L% | Exact Score% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`poisson` \*** *(default)* | **0.9754** | **1.2499** | **0.9741** | **0.2004** | 52.4% | 11.1% |
| **`gbdt`** *(best on UCL/UEL)* | 0.9803 | 1.2587 | 0.9798 | 0.2025 | **52.7%** | **11.3%** |
| `baseline_mean` | 1.0720 | 1.3631 | 1.0690 | 0.2337 | 43.5% | 9.6% |

- **UEFA Competitions (UCL + UEL, `N = 156`):** `gbdt` achieves **`55.8%` W/D/L** (`RPS 0.2107`), `poisson` achieves **`55.1%` W/D/L** vs `43.6%` baseline.
- See the full 10-competition breakdown, ablation study, and pros/cons in **[REPORT.md](./REPORT.md)**.

---

## Project Structure

```text
football-prediction-model/
├── config.py          # Leagues, seasons, Elo parameters, FotMob stat mapping
├── update_data.py     # CLI: incremental FotMob crawler (fixtures + match stats)
├── train.py           # CLI: build features, train/evaluate poisson & gbdt, save artifacts
├── predict.py         # CLI: match preview (form, H2H, λ, W/D/L, Top-5 scores)
├── requirements.txt
├── REPORT.md          # Detailed methodology, ablation study, per-league backtest, pros/cons
└── src/
    ├── db.py          # SQLite schema & incremental CRUD
    ├── crawler.py     # FotMob __NEXT_DATA__ scraper with exact match_id verification
    ├── features.py    # Chronological Elo, PPG, rolling 5/10/20 stats, xG eff., H2H
    └── models.py      # Poisson & tuned HistGradientBoosting pipelines + score matrix
```

---

## How to Run

### Install Dependencies
```powershell
pip install -r requirements.txt
```

### 1. Crawl / Update Data from FotMob
First run (all 3 seasons; safe to stop with `Ctrl+C` and resume anytime, estimated ~1hr to crawl data):
```powershell
python update_data.py --workers 6 --delay 0.1
```
Real-time update (current season `2026/2027` only):
```powershell
python update_data.py --current-only --workers 6 --delay 0.1
```
Check local database status:
```powershell
python update_data.py --status
```
*Note: `--workers` controls the number of concurrent HTTP threads pulling data from FotMob. Keep it around `4–6` (or lower it / increase `--delay`) to avoid rate-limiting (`429` errors). Setting it too high won't make things faster.*

### 2. Train Models
Builds `data/features.csv`, evaluates `poisson`, `gbdt`, and `baseline_mean` on the latest 20% of matches, and saves both models + `best_model.joblib` under `data/models/`:
```powershell
python train.py
```
Optional flag to make the model prioritize recent form more aggressively (default: `365`):
```powershell
python train.py --half-life 180
```

### 3. Predict a Match
Default (uses best model, currently `poisson`):
```powershell
python predict.py --home "Real Madrid" --away "Barcelona"
```
Choose a specific model or compare both side by side:
```powershell
python predict.py --home "Real Madrid" --away "Barcelona" --model gbdt
python predict.py --home "Real Madrid" --away "Barcelona" --model all
```
Useful flags:
```powershell
python predict.py --home "Real Madrid" --away "Manchester City" --ucl      # Force UCL context
python predict.py --home "Manchester United" --away "Cao Su Đồng Tháp" --uel  # Force UEL context
python predict.py --home "Arsenal" --away "Chelsea" --update               # Sync latest matches first
python predict.py --list-models                                            # Show saved models & test metrics
python predict.py --list-teams                                             # List available team names
```

---

## Q&A

- **Q:** Where is Brazilian League/Serie C/Belarusian League/Championship/LaLiga 2/Saudi Pro League/etc.?
- **A:** What the fuck, you really watch those leagues? Either you place a bet on them or you don't have any better hobbies, go fucking touch some grass. If you need them that badly you can ask Gehihi to add the leagues.

- **Q:** Only ~53% W/D/L accuracy? That's basically a coin flip!
- **A:** A coin flip with 3 sides is 33.3%, smartass. Even public models with massive budgets hover around 52–55% because football is a beautiful game. A match has too many variables that affect the game.

- **Q:** Why didn't you use Deep Learning / Transformers / an LLM?
- **A:** Because at the time I made this, I only had 7496 matches to work with. Crawling matches from 2024/25 season till today. Imo football changes quickly, and getting more matches from further back will even make things more unreliable and make unnecessary complexity. See where Man United stand last season and now? Also, a depth=1 decision tree literally beat depth=4 here - throwing a GPU at this would just make a very expensive random number generator.

- **Q:** Football? Why is there Real Madrid and Barcelona in the code? They are soccer teams.
- **A:** GET THE FUCK OUT OF MY SIGHT ITS FOOTBALL NOT SOCCER

- **Q:** Does it account for injuries, suspensions, or a new manager bounce?
- **A:** No. It doesn't even take players' information into account. That would make the model way too complex.

- **Q:** The crawler stopped working/returned empty stats?
- **A:** FotMob probably changed something on their frontend. Check src/crawler.py, fix the parser, or ask Gehihi.

- **Q:** Can I get rich using this model?
- **A:** Get a job. Be a good person. Love people more. Love yourself more.
