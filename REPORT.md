# Technical Report: Football Match Score & Outcome Prediction

← Back to [README.md](./README.md)

This report documents the mathematical formulation, feature engineering, model selection, ablation experiments, and out-of-sample chronological backtest results across **10 European competitions** (`2024/2025` – `2026/2027`).

---

## 1. Problem Formulation

Predicting exact football scores directly as a multi-class classification problem fails quickly because the label space (`0-0`, `1-0`, `2-1`, `4-3`, ...) is large, sparse, and severely imbalanced.

Instead, this project models **home and away goal counts** separately as conditional expectations ($`\hat{\lambda}_{\text{home}}, \hat{\lambda}_{\text{away}}`$) under a Poisson process:

```math
P(H = i, A = j) = \frac{\lambda_H^i e^{-\lambda_H}}{i!} \cdot \frac{\lambda_A^j e^{-\lambda_A}}{j!}, \quad i, j \in \{0, 1, \dots, 9\}
```

From this normalized score probability matrix ($`10 \times 10`$ grid), both outputs are derived simultaneously:
- **Most likely exact scorelines:** Top-5 pairs $`(i, j)`$ with the highest probability.
- **Match outcome probabilities (W/D/L):**
  - Home Win: $`\sum_{i > j} P(H=i, A=j)`$
  - Draw: $`\sum_{i = j} P(H=i, A=j)`$
  - Away Win: $`\sum_{i < j} P(H=i, A=j)`$

### Scope & Anti-Leakage Design
- **Competitions:** Premier League (`47`), La Liga (`87`), Serie A (`55`), Bundesliga (`54`), Ligue 1 (`53`), Eredivisie (`57`), Liga Portugal (`61`), Belgian Pro League (`40`), Champions League (`42`), Europa League (`73`).
- **Seasons:** `2024/2025`, `2025/2026`, `2026/2027` — intentionally limited to recent seasons so tactical styles, rules, and squad eras stay relevant.
- **Why national teams are excluded:** National teams play sparsely (8–12 matches/year), never play clubs (creating a disconnected Elo island), often play at neutral venues, and have drastically different squad rotation/motivation between friendlies and major tournaments.
- **Current snapshot:** `9,074` total fixtures (`7,496` finished with **100% FotMob stat coverage**, `1,578` upcoming).
- **Strict chronological evaluation (zero data leakage):**
  - Every pre-match feature is computed *strictly before kick-off*.
  - Train/test split is strictly time-ordered: `6,736` usable matches after a 5-match warm-up → **Train:** `5,388` (`2024-08-31` to `2026-05-16`), **Test:** `1,348` (`2026-05-16` to `2026-12-22`).

---

## 2. Features & Weighting Scheme (107 Features)

Raw per-match statistics are collected incrementally from FotMob's embedded `__NEXT_DATA__` payload using exact `match_id` lookups (`/match/{match_id}`), verified with a strict `returned_id == expected_id` check.

### Feature Groups
1. **Cross-League Elo Rating & Match Context**
   - `elo` (home, away, `elo_diff`): Initial `1500`, `K=24` (domestic) / `K=30` (UEFA competitions), home advantage `+65`, margin-of-victory multiplier, and **20% mean regression** at the start of each new season to account for transfers and managerial changes.
   - `dom_ppg` & **domestic league strength** (`league_avg_elo`, `league_elo_diff`, `dom_ppg_adj`): Computed chronologically from each league's average Elo — calibrating cross-league strength in UCL and UEL matchups.
   - `is_ucl`, `rest_days`, `matches_14d` (fixture congestion, capturing Thursday-to-Sunday fatigue across UCL/UEL and domestic play).
2. **Recency-Weighted Rolling Form (Last 5 & Last 10 Matches)**
   - Exponential recency decay inside each rolling window (`0.90` per match back).
   - Attacking & defensive metrics: `GF`, `GA`, `xG`, `xGA`, `npxG`, `npxGA`, `PPG`.
   - Venue-specific last 5 matches (home team's last 5 at home; away team's last 5 away).
   - Opponent-adjusted `xG` / `xGA` (weighted by opponent Elo relative to `1500`).
3. **Extended Performance & Discipline Stats**
   - `xG Open Play`, `xG Set Play`, `xGOT`, `xGOTA`, `Big Chances` (for/against), `Shots`, `Shots on Target`, `Touches in Opposition Box`, `Corners`, `Possession %`, `Keeper Saves`, `Clean Sheets`, `Red Cards`.
4. **Finishing & Goalkeeping Efficiency vs. xG**
   - Captures persistent over/under-performance (e.g., teams with elite finishers consistently outscoring `xG`, or struggling teams consistently underperforming `xG`):
   - `l10_finishing_diff = GF - xG`, `l10_def_diff = GA - xGA` (10-match & 20-match rolling windows).
   - `l10_gf_net = GF - GA`, `l10_xg_net = xG - xGA`.
5. **Head-to-Head (H2H) with Bayesian Smoothing**
   - Computed strictly from prior meetings in the database (`h2h_count`, shrunk home/away goals average, shrunk home win rate). A prior strength of `3.0` prevents small-sample overreaction (e.g., 1 freak result or 0 prior meetings in UEFA competitions).
6. **Training Sample Weighting**
   - Matches are weighted by exponential time decay during training (`half_life = 365` days by default), so a match from 2 seasons ago carries roughly **¼** the weight of a current match.

---

## 3. Algorithms

The repository keeps **two complementary core model families** (plus an internal `baseline_mean` benchmark for evaluation):

| Model | Algorithm | Key Hyperparameters | Why It Fits |
| :--- | :--- | :--- | :--- |
| **`poisson`** *(default best)* | `SimpleImputer` → `StandardScaler` → `PoissonRegressor` (GLM) | `alpha=0.2`, `max_iter=1000` | Directly models non-negative goal counts with strong statistical stability on ~5,400 noisy matches. |
| **`gbdt`** | `HistGradientBoostingRegressor` (`loss='poisson'`) | `max_depth=1`, `max_iter=400`, `learning_rate=0.03`, `min_samples_leaf=60`, `l2_regularization=20.0`, `max_features=0.5`, native `NaN` handling | Shallow additive boosted trees (stumps) capture gentle non-linear thresholds without memorizing noise; naturally caps extreme goal inflation in elite UCL/UEL clashes. |
| `baseline_mean` | Constant training averages | None | Sanity-check floor ignoring all match features. |

---

## 4. Results & Per-Competition Backtest

Evaluated strictly out-of-sample on the **1,348 most recent matches** (`2026-05-16` → `2026-12-22`), using only pre-match data available prior to each fixture:

### Overall Core Models (`N = 1,348`)
| Model | MAE | RMSE | LogLoss | RPS ↓ | W/D/L% | Exact Score% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`poisson` \*** | **0.9754** | **1.2499** | **0.9741** | **0.2004** | 52.4% | 11.1% |
| **`gbdt`** | 0.9803 | 1.2587 | 0.9798 | 0.2025 | **52.7%** | **11.3%** |
| `baseline_mean` | 1.0720 | 1.3631 | 1.0690 | 0.2337 | 43.5% | 9.6% |

### Per-Competition Chronological Breakdown
| Competition | Test N | `poisson` W/D/L | `poisson` RPS | `poisson` Exact | `gbdt` W/D/L | `gbdt` RPS | Baseline W/D/L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏴󠁧󠁢󠁥󠁮󠁧󠁿 **Premier League** | 170 | 44.7% | 0.2062 | **14.7%** | 47.1% | 0.2078 | 43.5% |
| 🇪🇸 **La Liga** | 178 | 54.5% | 0.1931 | 14.6% | 53.9% | 0.1962 | 43.3% |
| 🇮🇹 **Serie A** | 175 | 56.0% | 0.1974 | 12.0% | **56.6%** | 0.1998 | 45.1% |
| 🇩🇪 **Bundesliga** | 114 | **56.1%** | 0.2024 | 8.8% | 55.3% | 0.2003 | 50.0% |
| 🇫🇷 **Ligue 1** | 125 | 53.6% | 0.2142 | 11.2% | 49.6% | 0.2178 | 44.8% |
| 🇳🇱 **Eredivisie** | 153 | 51.6% | 0.2027 | 8.5% | 51.6% | 0.2060 | 35.9% |
| 🇵🇹 **Liga Portugal** | 134 | 50.7% | **0.1815** | 12.7% | 53.7% | 0.1878 | 41.8% |
| 🇧🇪 **Belgian Pro League** | 143 | 49.6% | 0.1922 | 7.0% | 51.0% | 0.1968 | 45.5% |
| 🇪🇺 **Champions League** | 91 | 53.8% | 0.2119 | 9.9% | **54.9%** | **0.2091** | 46.2% |
| 🇪🇺 **Europa League** | 65 | **56.9%** | 0.2182 | 7.7% | **56.9%** | **0.2129** | 40.0% |
| **ENG + ESP + ITA + GER + FRA** | *762* | *52.8%* | *0.2019* | *12.6%* | *52.5%* | *0.2038* | *45.0%* |
| **NED + POR + BEL** | *430* | *50.7%* | *0.1926* | *9.3%* | *52.1%* | *0.1973* | *40.9%* |
| 🇪🇺 **European Competitions** | *156* | *55.1%* | *0.2146* | *9.0%* | ***55.8%*** | ***0.2107*** | *43.6%* |

### Key Ablation Findings
*(Conducted during iterative feature and model design on the Top-5 + UCL 850-match test split prior to expanding to 10 competitions.)*
1. **Rich FotMob Stats Matter:** Adding full underlying stats (`xG`, `npxG`, `Big Chances`, `Box Touches`, `Saves`, etc.) improved `poisson` RPS from `0.2075` → `0.2049`.
2. **Finishing Efficiency vs. xG (`GF - xG`, `GA - xGA`):** Adding 10- & 20-match over/under-performance features and tuning `alpha=0.2` lowered RPS (`0.2049` → `0.2036`) and raised Exact Score accuracy (`11.9%` → `13.3%`).
3. **Cross-League Strength for European Cups (`league_avg_elo`, `dom_ppg_adj`):** Adding 5 league-strength features improved both `poisson` and `gbdt` across overall and UCL-only slices (`poisson`: overall RPS `0.2036` → `0.2034`, UCL W/D/L `55.6%` → `56.8%`; `gbdt`: UCL RPS `0.2034` → `0.2029`). Adding 12 sparse UCL-only rolling columns slightly hurt domestic RPS (`0.2033` → `0.2038`) and was excluded.
4. **Why Goal Regression Beats Direct W/D/L Classification:** On the same test split, direct 3-class classifiers underperformed Poisson goal modeling:
   - `poisson` (goals → W/D/L): **RPS `0.2034`**, W/D/L **`53.5%`**
   - `LogisticRegression`: RPS `0.2054`, W/D/L `51.8%`
   - `RandomForestClassifier`: RPS `0.2065`, W/D/L `52.9%`
   - `HistGradientBoostingClassifier`: RPS `0.2101`, W/D/L `50.7%`
   - *Reason:* Direct W/D/L classification discards margin-of-victory information (`4-0` and `1-0` collapse into the same class).
5. **Why Shallow Trees Win on Football Data:** Reducing `HistGradientBoostingRegressor` depth from `4 → 3 → 2 → 1` monotonically improved RPS (`0.2081 → 0.2050 → 0.2047 → 0.2045`) and W/D/L (`52.1% → 53.2%`). With noisy match-level targets, the true predictive signal is predominantly **additive**; deeper trees memorize match variance.
6. **Expanding to Top 8 + UEL:** Adding Eredivisie, Liga Portugal, Belgian Pro League, and Europa League increased training volume and cross-league Elo calibration, pushing overall RPS down to **`0.2004`** (`LogLoss 0.9741`) and UEFA cup accuracy to **`55.1%–55.8%`**.

---

## 5. Interpretation of Learned Weights & Practical Notes

Inspecting the largest standardized coefficients of `poisson` shows football-consistent drivers:
- **Attacking drivers:** `touches_opp_box`, `possession`, `elo_diff`, `elo`, `dom_ppg`, `shots_on_target`, `corners`, `attack_vs_def_xg`.
- **Defensive vulnerability drivers:** opponent `shots_conceded`, opponent `adj_l10_xga` (opponent-adjusted xGA), opponent `keeper_saves`.
- **Built-in home advantage:** Learned intercepts are `0.426` (~`1.53` goals) for home vs. `0.235` (~`1.26` goals) for away — roughly **+0.27 expected goals** (~65 Elo points) at home.
- **Choosing between `poisson` and `gbdt` in practice:**
  - `poisson` achieves the best overall calibration (`RPS 0.2004`) across domestic leagues, though its log-linear link (`exp(...)`) can slightly inflate $`\lambda`$ when a home giant stacks extreme `xG`, `GF`, and league-strength edges.
  - `gbdt` naturally saturates extreme values via tree splits and consistently outperforms `poisson` on **UEFA Champions League & Europa League** fixtures (`55.8%` vs `55.1%`, `RPS 0.2107` vs `0.2146`). Running `--model all` is recommended for big European matchups.

*Reference benchmark context:* Across Top 5 European leagues, public statistical models (e.g., FiveThirtyEight's archived SPI) typically land around **52–53% W/D/L accuracy** and **~0.20–0.21 RPS**. Reaching `52.4%–52.7%` W/D/L (`55.8%` in UEFA cups) and `0.2004` RPS using only free FotMob match stats on a CPU laptop places this pipeline squarely in that range.

---

## 6. Strengths & Limitations

### Pros
- **Clean, reproducible pipeline:** Incremental SQLite caching, exact `match_id` verification, zero data leakage, chronological validation.
- **Fast on any CPU:** Training both models takes ~10 seconds; predicting a single match takes ~1–2 seconds. Even my ThinkPad X230 with 8GB of RAM and i5-3320M runs it (barely).
- **Well-calibrated probabilities:** Symmetrical home/away behavior (e.g., strong teams narrowly edge tough away fixtures while dominating at home) and realistic uncertainty across exact scorelines.
- **Always up to date:** Single command syncs newly finished matches and stats without re-crawling history.

### Cons
- **No player-level / injury / lineup data:** The model cannot know if a star striker is injured, suspended, punished by Dictator Mbappé or rotated out an hour before kick-off.
- **No tactical / psychological context:** Managerial bounces, derby intensity, must-win relegation pressure, and late-stage tournament motivation are unobserved.
- **Independent Poisson assumption:** Standard Poisson treats home and away goals as conditionally independent given $`\lambda_H, \lambda_A`$ (a Dixon-Coles low-score correlation adjustment is not yet included).
- **Underlying stats bias on extreme finishers/underperformers:** Teams that create high `xG` and hold possession while persistently losing matches (e.g., poor finishing or individual defensive errors) can still look slightly better on paper than their league table position.
- **Single-source dependency:** Because the crawler parses FotMob's `__NEXT_DATA__` HTML structure, upstream layout changes on FotMob could require minor parser updates in `src/crawler.py`.
- **Inherent randomness of football:** Even a well-calibrated model only hits ~52–55% W/D/L and ~11–13% exact score — individual upsets are unavoidable.
