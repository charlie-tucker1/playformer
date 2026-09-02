# FF — the fantasy-football winning system (design contract)

Goal: maximize the probability of winning a season-long fantasy football league.
Everything downstream of the data layer is driven by **one league config**
(`ff/config.py: LeagueConfig`) and **one projection table schema**
(`ff/schemas.py: PROJ_COLS`). Engines (draft / lineup / waivers / trades /
season simulation) consume projection tables; they never touch raw data.

Season context at build time: today is 2026-09-01. The 2026 NFL season kicks
off 2026-09-09 (week 1). nflverse has complete data through the 2025 season
(`stats_player_week_1999..2025`), 2026 rosters/depth charts/schedules (with
Vegas lines) exist, and 2026 weekly stats will appear as weeks are played.

```
raw feeds ──► ff.data.* loaders (cached parquet/json in data/ff/raw)
                 │
                 ▼
        ff.features.build  ──► player-week modeling matrix (data/ff/processed)
                 │
                 ▼
        ff.models.weekly / ff.models.season ──► ProjectionTable (+ distributions)
                 │
                 ▼
   ff.engine.{values,draft,lineup,simulate,waivers,trades}
                 │                       ▲
                 ▼                       │  LeagueSnapshot (rosters, matchups, FA)
        ff.cli / ff.report        ff.platforms.{sleeper,espn}
```

## 1. Directory / ownership map

| Path | Purpose |
| --- | --- |
| `ff/config.py` | `LeagueConfig` (scoring, roster, league size, draft, playoffs, platform ids), YAML load/save, scoring presets, Sleeper/ESPN settings converters. |
| `ff/paths.py` | All on-disk locations. `data/ff/{raw,processed,models,cache}` (gitignored), `ff_outputs/` (committed deliverables). |
| `ff/schemas.py` | Column-name constants + validators for the shared DataFrame contracts below. |
| `ff/scoring.py` | Vectorized fantasy-point computation from stat lines for any `LeagueConfig` (offense, K, DST). |
| `ff/data/cache.py` | Idempotent atomic downloader + parquet/json/csv cache helpers with retries. |
| `ff/data/nflverse.py` | nflverse loaders: weekly player stats, team stats, pbp (column-pruned), snap counts, injuries, depth charts, weekly rosters, schedules, players, FTN, NGS, PFR adv stats, draft picks. |
| `ff/data/ffopportunity.py` | ffverse expected-points (`ep_weekly_2016..2025`). |
| `ff/data/ids.py` | `PlayerIdMap` crosswalk (gsis ⇄ espn ⇄ sleeper ⇄ fantasypros ⇄ pfr ⇄ yahoo ⇄ mfl) + fuzzy name matching. |
| `ff/data/market.py` | Market signals: FFC ADP (2015–2026), ESPN season/week projections + ownership/ADP, FantasyPros ECR (draft/weekly/ROS scraped JSON), DynastyProcess values. |
| `ff/data/sleeper_api.py` | Sleeper public API client. |
| `ff/data/espn_api.py` | ESPN fantasy API client (league views + `kona_player_info`). |
| `ff/features/player_week.py` | Long player-game table (stats + expected stats + snaps + context), one row per (player_id, season, week). |
| `ff/features/pbp_usage.py` | Per player-game usage from play-by-play: red-zone / goal-line / end-zone usage, aDOT, deep targets; per team-game pace, pass rate, PROE, EPA. |
| `ff/features/rolling.py` | Leak-free rolling / EWMA / expanding features (strictly prior games). |
| `ff/features/team_context.py` | Team & opponent context per game: Vegas implied totals, spread, home, rest, roof, opponent FP allowed by position (prior games only). |
| `ff/features/availability.py` | Injury report, practice status, depth chart rank, roster status → availability features + labels. |
| `ff/features/market_features.py` | Season-start market priors (ADP, ECR, ESPN projection) aligned to (season, player). |
| `ff/features/build.py` | Assembles the modeling matrix for weekly + season models. |
| `ff/models/weekly.py` | Per-position gradient-boosted weekly projectors: mean + quantiles + play-probability. |
| `ff/models/season.py` | Season-long (next-season) projector for the draft: FP/G + games played. |
| `ff/models/calibration.py` | Turn (mean, quantiles, p_play) into samplable per-player distributions; residual correlation estimates. |
| `ff/models/backtest.py` | Walk-forward evaluation vs baselines + report writer. |
| `ff/engine/values.py` | Replacement levels, VORP/VOLS, auction $ from a ProjectionTable + LeagueConfig. |
| `ff/engine/draft.py` | Draft board, live draft assistant with Monte Carlo opponent modeling (ADP-based), roster-need awareness. |
| `ff/engine/simulate.py` | Correlated Monte Carlo weekly scoring, matchup win probability, season/playoff simulation. |
| `ff/engine/lineup.py` | Win-probability-maximizing lineup optimizer (expected-points seed + local search under common random numbers). |
| `ff/engine/waivers.py` | Free-agent ranking (ROS value over replacement), add/drop, FAAB bid sizing, streaming (K/DST/QB). |
| `ff/engine/trades.py` | Trade evaluation (title-odds delta + value) and target finder. |
| `ff/platforms/base.py` | `LeagueSnapshot` dataclass (settings, teams, rosters, matchups, schedule, free agents, transactions). |
| `ff/platforms/sleeper.py`, `ff/platforms/espn.py` | Build `LeagueSnapshot` + `LeagueConfig` from a live league. |
| `ff/cli.py` | `python -m ff <command>`; see §7. |
| `ff/report.py` | Markdown weekly report (projections, lineup, waivers, trade ideas, odds). |
| `tests/ff/` | pytest; engines must be testable on synthetic projection tables with no network. |

## 2. Shared DataFrame contracts (`ff/schemas.py`)

### 2.1 Player identity
* Canonical `player_id` = nflverse **gsis_id** (`00-00xxxxx`). Team defenses use
  `DST_<TEAM>` (e.g. `DST_KC`). Kickers use their gsis id.
* `position` ∈ {QB, RB, WR, TE, K, DST}. Fullbacks map to RB. Anything else is dropped.
* Team abbreviations follow nflverse current codes (LA, LAC, LV, WAS, ...).
  `ff.data.nflverse.normalize_team` maps historical/ESPN/Sleeper/FP variants
  (STL→LA, SD→LAC, OAK→LV, JAC→JAX, WSH→WAS, LAR→LA, etc.).

### 2.2 Player-week table (`features/player_week.py`) — one row per player-game
Keys: `player_id, season, week`. Required columns:
`name, position, team, opponent, game_id, home (0/1), season_type (REG/POST), gameday`,
raw stats from `stats_player_week` (completions … fantasy_points_ppr),
expected stats from ffopportunity (`*_exp`, `total_fantasy_points_exp`; NaN before 2016),
`offense_snaps, offense_pct` (snap counts; NaN before 2012),
pbp usage (`rz_targets, rz_carries, gl_carries, ez_targets, adot, deep_targets,
team_plays, team_dropbacks, team_rush_att, team_pass_oe`),
`fp` = fantasy points under the active `LeagueConfig` (computed by `ff.scoring`).
Only REG season rows are used for training/eval; POST rows are kept for information.

### 2.3 Modeling matrix (`features/build.py`)
`build_weekly_matrix(cfg) -> DataFrame` with the keys above plus every feature
column prefixed by family (`r_` rolling usage, `x_` expected-points based,
`t_` team context, `o_` opponent, `a_` availability, `m_` market, `d_` demographics)
and targets `y_fp` (fantasy points), `y_played` (1 if ≥1 snap or touch).
`build_season_matrix(cfg)` gives one row per (player_id, season) with prior-season
aggregates, demographics, market priors (`m_adp`, `m_ecr`), and targets
`y_fppg` (next-season FP per game played), `y_games` (games played).

**Leakage rules (hard):** every feature for row (player, season, week) uses only
information available before that game kicked off: rolling stats are `shift(1)`
within player ordered by (season, week); market priors dated before the season/week;
Vegas lines are pre-kickoff; injuries/practice are the game-week report; depth
charts use the latest `dt` strictly before `gameday`; opponent-allowed stats use
prior games only. Never use current-week stats, `*_exp` of the current week,
or anything derived from the game result.

### 2.4 ProjectionTable (`schemas.PROJ_COLS`)
One row per (player_id, season, week). `week = 0` means season-long.
```
player_id, name, position, team, season, week, opponent (weekly),
p_play          probability the player is active
mean            E[fp] unconditional (already multiplied by p_play)
mean_if_play    E[fp | plays]
sd              standard deviation (unconditional)
q10 q25 q50 q75 q90   quantiles of fp | plays
games           (season rows) expected games played
fppg            (season rows) expected FP per game played
source          "model", "market", "blend"
```
`ff.models.calibration.Distribution.from_row(row)` gives `.sample(n, rng)`
(mixture: with prob 1-p_play → 0, else monotone quantile interpolation w/ tails).

### 2.5 LeagueSnapshot (`platforms/base.py`)
```
LeagueSnapshot(
  config: LeagueConfig,
  season: int, week: int,                   # current NFL week per platform
  teams: DataFrame[team_id, team_name, owner, wins, losses, ties, points_for, points_against, faab_left, waiver_priority],
  rosters: DataFrame[team_id, player_id, slot (starter slot name or BN/IR), acquired],
  schedule: DataFrame[week, home_team_id, away_team_id, home_score, away_score, playoff (bool)],
  free_agents: DataFrame[player_id],          # everyone rostered nowhere
  transactions: DataFrame[week, team_id, type, player_id, faab_bid]  (may be empty),
  my_team_id: str,
  draft_picks: DataFrame[pick_no, round, team_id, player_id] (may be empty),
)
```
Every platform id is mapped to canonical `player_id` through `PlayerIdMap`.

## 3. LeagueConfig (`ff/config.py`)
YAML file (`configs/league.yaml`), see `configs/league.example.yaml`.
Scoring keys follow Sleeper's naming (`pass_yd, pass_td, pass_int, pass_2pt,
rush_yd, rush_td, rush_2pt, rec, rec_yd, rec_td, rec_2pt, bonus_rec_te, fum_lost,
fum, pass_cmp, pass_att, rush_att, bonus_pass_yd_300, bonus_rush_yd_100,
bonus_rec_yd_100, fgm_0_19 … fgm_50p, fgmiss, xpm, xpmiss, def_td, sack, int,
ff, fum_rec, safe, blk_kick, pts_allow_0, pts_allow_1_6, …, pts_allow_35p`).
Presets: `ppr`, `half_ppr`, `standard` (+ `te_premium` modifier). Roster slots:
`QB RB WR TE FLEX SUPER_FLEX K DEF BN IR` with flex eligibility.
`LeagueConfig.scoring_hash()` keys cached models/features to the scoring rules.

## 4. Models
* **Weekly** (`models/weekly.py`): per position (QB/RB/WR/TE; K and DST simpler
  models) LightGBM mean regressor + quantile regressors (0.10/0.25/0.50/0.75/0.90)
  + LightGBM classifier for `y_played` given availability features, XGBoost mean
  regressor blended 50/50 with LightGBM mean. Train rows: REG season, seasons ≥
  2012 (2016+ get the expected-points features; earlier rows have NaN), players
  with `y_played == 1` for the regressors. Time-decay sample weights (half-life
  ≈ 4 seasons). Early stopping on the most recent training season. Save under
  `data/ff/models/weekly/<scoring_hash>/<position>_<kind>.txt`.
* **Season** (`models/season.py`): one model per position on `build_season_matrix`
  rows 2010→2025 predicting `y_fppg`; a games-played model predicting `y_games`
  (0–17) from age, injury history, position, prior games. Season total =
  fppg × games. Market priors (ADP, ECR) are features when available (2015+), so
  the model learns how much to trust the market. Final draft projection = blend
  fitted out-of-fold (`ff.models.backtest.fit_blend`).
* **Calibration** (`models/calibration.py`): quantile crossing fix, tail
  extrapolation, `Distribution`, and `estimate_residual_correlations` from
  historical residuals for (same-team QB↔WR/TE, QB↔RB, RB↔RB, WR↔WR, player↔opposing DST).
* **Backtest** (`models/backtest.py`): walk-forward by season (test 2021–2025 for
  weekly, 2019–2025 for season). Metrics: MAE, RMSE, Spearman, top-12/24 precision,
  pinball loss, coverage of q10–q90. Baselines: last-4 avg, season-to-date avg,
  prior-season avg, ffopportunity trailing avg, ADP/ECR-implied. Writes
  `ff_outputs/backtest_<kind>.md` + JSON.

## 5. Engines (all pure functions of ProjectionTable + LeagueConfig [+ LeagueSnapshot])
* `values.py`: replacement level per position from league starters/flex/bench;
  `vorp`, `vols`, `auction_value` (budget-proportional over positive VORP).
* `draft.py`: `DraftBoard` (season projections + VORP + tiers via 1-D clustering of
  VORP + ADP + auction $), `DraftAssistant.recommend(state)` using Monte Carlo
  opponent picks (pick probability from ADP with log-normal noise, need-aware),
  maximizing expected total starting-lineup VORP after the draft (lookahead to
  my next pick), roster constraints, bye-week and K/DST timing rules,
  handcuff/stacking bonuses. Snake + auction + linear support.
* `simulate.py`: `simulate_week(proj, rosters, cfg, n, rng)` Gaussian-copula
  correlated sampling; `matchup_win_prob`; `SeasonSimulator` for playoff/title odds
  using the platform schedule and per-team best lineups.
* `lineup.py`: `optimize_lineup(my_proj, opp_proj, cfg, mode="win_prob"|"mean")`.
* `waivers.py`: `rank_free_agents`, `recommend_moves` (add/drop pairs with title-odds
  delta), `faab_bid` (value gap × market heat × budget), `streaming_targets`.
* `trades.py`: `evaluate_trade`, `find_trade_targets`.

## 6. Conventions
* Python ≥3.11, pandas 3 / numpy 2 / lightgbm 4 / xgboost 3 / scikit-learn 1.9 / scipy.
  No network inside engines or tests. Loaders accept `seasons` and use the cache.
* Random seeds explicit (`rng: np.random.Generator`).
* Log with `ff.utils.get_logger(__name__)`.
* Type hints + docstrings on public functions. Keep modules importable without
  heavy work at import time.
* Tests live in `tests/ff/`; run `python -m pytest tests/ff -q`.

## 7. CLI (`python -m ff ...`)
```
update-data [--seasons 1999-2026]     refresh every raw feed (idempotent)
build-features [--league cfg]         build + cache the modeling matrices
train [--league cfg]                  train weekly + season models for the scoring config
backtest [--league cfg]               walk-forward evaluation, writes ff_outputs/backtest_*.md
project --season 2026 [--week N]      write ff_outputs/projections_<season>_w<N>.csv
draft-board [--league cfg]            ff_outputs/draft_board_<season>.csv/.md (tiers, VORP, auction $)
draft --live                          interactive draft assistant (type picks as they happen)
sync [--league cfg]                   pull LeagueSnapshot (Sleeper/ESPN) to data/ff/cache
lineup [--week N]                     optimal lineup vs this week's opponent
waivers [--week N]                    ranked adds/drops + FAAB bids
trade --give ids --get ids            evaluate a trade; `trade --find` suggests targets
sim                                   playoff/title odds for every team
report [--week N]                     full markdown weekly report
```
