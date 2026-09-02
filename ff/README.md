# FF — the fantasy football system: user guide

`ff` is a machine-learning fantasy football assistant built into this repository. It projects every
NFL player's fantasy points (weekly and season-long, with full distributions), values players for
*your* league's scoring and roster rules, runs your draft, sets your lineup, ranks the waiver wire,
sizes FAAB bids, evaluates trades and simulates the rest of the season for playoff and title odds.
The architecture contract is in [`DESIGN.md`](DESIGN.md).

Everything is driven from one league YAML and the command line:

```
python -m ff <command> [--league configs/league.yaml] [--season 2026] [--week N] [--seed 0] [--n-sims N] [--out DIR]
```

Global options may be given before or after the command. Every command prints its tables and also
writes CSV / markdown into `ff_outputs/` (or `--out DIR`). `--offline` forbids network access
(cached feeds only), `--refresh` rebuilds cached projections / league snapshots, `-q` quietens the log.

## 1. Install

```
pip install -r requirements.txt          # pandas 3, numpy 2, lightgbm, xgboost, scikit-learn, scipy, pyyaml, requests
python -m pytest tests/ff -q             # ~3 min, no network
```

Data lives under `data/ff/` (gitignored): `raw/` cached feeds, `processed/` feature matrices,
`models/` trained models, `cache/` API snapshots and projection tables. Deliverables go to `ff_outputs/`.

## 2. Configure your league

Copy `configs/league.example.yaml` to `configs/league.yaml` and edit it. The file holds scoring
(Sleeper key names, e.g. `rec: 1.0`, `pass_td: 4`, `bonus_rec_te: 0.5`), roster slots and flex
eligibility, league size, draft settings (type / rounds / your pick / auction budget / keepers),
playoff format, FAAB budget and the platform link.

**Sleeper** (public API, no credentials):

```yaml
platform:
  platform: sleeper
  league_id: "1372713082211569664"
  sleeper_username: your_username      # finds your roster; or set my_team_id (roster_id)
```

`python -m ff sync` then pulls the league settings, rosters, matchups, standings, free agents,
transactions and draft picks. Scoring and roster rules are imported from the league, so the YAML
scoring block only needs overrides. To discover your leagues:
`python -c "from ff.platforms.sleeper import discover_leagues; print(discover_leagues('your_username'))"`.

**ESPN**:

```yaml
platform:
  platform: espn
  league_id: "123456"
  my_team_name: "My Team"              # or my_team_id (ESPN teamId)
```

Private leagues need the `ESPN_S2` and `ESPN_SWID` environment variables (cookie values from a
logged-in browser session). The ESPN adapter follows the documented v3 API shapes but could not be
verified against a live private league; report any `KeyError` with the payload.

**Manual** (any platform, no API): put every roster into a CSV — see `configs/rosters.example.csv`
(`team_id,team_name,player,position,team,slot`; slots optional, Yahoo/ESPN labels such as `W/R/T`
and `D/ST` accepted, defenses as `Denver Broncos` / `DEF`). Optional `schedule.csv`
(`week,home_team_id,away_team_id[,home_score,away_score,playoff]`; a round robin is generated
otherwise) and `standings.csv` (`team_id[,wins,losses,ties,points_for,points_against,faab_left,waiver_priority]`).

```yaml
platform:
  platform: manual
  rosters_csv: configs/rosters.csv     # default configs/rosters.csv (schedule.csv / standings.csv likewise)
  my_team_id: "1"
```

Player names are resolved to nflverse ids by a fuzzy crosswalk; unresolved names are reported by
`sync` (they stay on the roster as placeholders without projections). Yahoo has an OAuth client
stub only (`ff/platforms/yahoo.py`) and is not supported end to end.

## 3. One-time setup: data, features, models, backtests

```
python -m ff update-data            # refresh every feed (13 s when cached; the in-progress season re-fetches after 12h)
python -m ff build-features         # weekly matrix 2012-2025 (137k rows x 1,497 features) + season matrix 2006-2025; ~2.5 min, 6 GB RAM
python -m ff train                  # LightGBM/XGBoost weekly + season models for your scoring rules; ~8 min
python -m ff backtest               # walk-forward evaluation -> ff_outputs/backtest_*.md; ~20 min (skipped when present; --force)
```

Models and feature matrices are keyed by a hash of the scoring rules, so a half-PPR or TE-premium
league gets its own models: run `build-features` + `train` once per distinct scoring config.

## 4. Draft day

```
python -m ff draft-board            # ff_outputs/draft_board_2026.csv / .md: tiers, VORP, auction $, ADP, ECR, ESPN
python -m ff draft --sim            # simulate full drafts: assistant vs an ADP-following drafter (sanity check of the strategy)
python -m ff draft --live           # interactive assistant: type picks as they happen
```

The board ranks players by **VORP** (projected season points above the replacement level implied
by your league's starters, flex slots and bench depth), groups them into tiers (natural breaks), and
shows an auction value that distributes the league's total budget over positive VORP. `value_vs_adp`
> 0 means the market drafts the player later than the model would.

In the live loop, type a player name to record the pick for the team on the clock (`me <name>` for
your pick, `undo`, `board rb 10`, `roster`, `status`, `rec`, `quit`). When it is your pick the
assistant prints its recommendations: `score` is the expected gain of your final roster from taking
the player now (value now + Monte Carlo lookahead of what will still be available at your next
picks, given ADP-driven opponents with need-aware positional behaviour), `p_available_next` tells you
whether you can wait, `reach` compares with the market. Kickers and defenses are only considered in
the last rounds unless a starting slot must be filled.

## 5. Every week during the season

```
python -m ff update-data            # Tuesday: new stats, injuries, depth charts, Vegas lines, ADP/ECR/ESPN feeds
python -m ff build-features         # refresh the matrices with the newly played week
python -m ff train                  # retrain (~8 min) so the models see the latest season; optional but recommended weekly
python -m ff sync                   # pull the league (rosters / matchups / standings / free agents)
python -m ff project                # ff_outputs/projections_<season>_w<week>.csv (--ros for the rest-of-season table)
python -m ff lineup                 # win-probability optimal lineup vs this week's opponent (+ changes vs the set lineup)
python -m ff waivers                # ranked adds/drops with FAAB bids, streaming plans (DST/K)
python -m ff trade --find           # trade targets that help you and look fair to the other side
python -m ff trade --give "Player A" --get "Player B" --with-team 4     # evaluate a specific offer
python -m ff sim                    # playoff / title odds for every team
python -m ff report                 # everything above in one markdown: ff_outputs/report_<season>_w<week>.md
```

nflverse publishes a week's player stats, snap counts and play-by-play the day after the games, the
injury report during the week, and the schedule file carries the Vegas lines as soon as they are
posted. `update-data` re-fetches in-progress-season files after 12 hours and market feeds
(ESPN projections / ownership, FantasyPros ECR, FFC ADP, Sleeper trending) after 6-12 hours.
The current NFL week is taken from Sleeper's state feed (`data/ff/raw/sleeper_state.json`) or the
schedule; override it with `--week`.

Weekly projections are cached per `(scoring, season, week)` under `data/ff/cache/projections/`; the
current week is rebuilt after 12 hours or after `train`, future weeks when the models change or with
`--refresh`. The rest-of-season table used by the waiver and trade engines is the sum of the weekly
tables from the current week through the championship week (players contribute nothing in their bye
week), and the season simulator samples every remaining week from those tables.

## 6. What the numbers mean

**ProjectionTable** (every CSV): one row per player and week (`week = 0` = season-long).

| column | meaning |
|---|---|
| `p_play` | probability the player is active (play-probability classifier, capped by the injury report / ESPN status: Out 0, Doubtful <= 0.15, Questionable <= 0.97) |
| `mean` | expected fantasy points under your scoring, **including** the chance of not playing (`= p_play x mean_if_play`) |
| `mean_if_play` | expected points given he plays |
| `sd` | standard deviation of the unconditional outcome |
| `q10 .. q90` | quantiles of points given he plays (LightGBM quantile regressors, monotone, floored per position) |
| `games`, `fppg` | season rows: expected games played and points per game (`mean = fppg x games`) |
| `source` | `model`, `blend` (season rows blended with ADP / ECR / ESPN implied totals) |

Weekly CSVs also carry `adp` (FFC), `ecr_pos_rank` / `ecr_ave` (FantasyPros weekly consensus),
`espn_proj` (ESPN's weekly projection re-scored under your rules) and `espn_status` for comparison.

**Lineup**: `win_prob` mode seeds the exact expected-points lineup, then searches single swaps that
raise P(win) against the opponent's best lineup under a correlated Monte Carlo (same-team QB/WR/TE,
RB/RB, player vs opposing DST correlations). Underdogs are steered toward high-variance starters.

**Waivers**: free agents are scored in rest-of-season points over what they would displace from
*your* lineup, plus bench value, this week's lineup gain, positional need and market heat (Sleeper
trending adds). Recommended moves report the roster-value change (VORP units), this week's points,
the change in title odds (common-random-number simulation) and a FAAB bid range. Streaming plans
show the week-by-week DST/K path over the next three weeks.

**Trades**: both rosters are valued before and after (open spots pre-filled with the best free
agents so the delta isolates the trade; 2-for-1 packages account for the freed spot), plus weekly
lineup points, an optional market view (FantasyPros redraft consensus ranks) and simulated title / playoff odds
for both teams. `fairness` runs from -1 (they win) to +1 (you win); `counter` suggests the cheapest
add-on that makes an offer acceptable.

**Season simulation**: every remaining week is sampled jointly (Gaussian copula) for every rostered
player; teams start their best projected lineup; standings, seeds, byes and the bracket follow the
league's playoff settings. `exp_wins`, `playoff_odds`, `bye_odds`, `finals_odds`, `title_odds` are
Monte Carlo means (about 0.01 noise at 2,000 simulations).

## 7. How projections and backtests work

* **Data** (`ff/data`): nflverse weekly stats 1999+, team stats, play-by-play 2016+, ffopportunity
  expected points, snap counts, injuries, depth charts, rosters, schedules with Vegas lines, FTN /
  NGS / PFR advanced stats; market feeds (FFC ADP 2015+, ESPN projections + ownership, FantasyPros
  ECR, DynastyProcess values, Sleeper trending). A player-id crosswalk (`ff/data/ids.py`) maps every
  vendor id to the nflverse `gsis_id`; defenses are `DST_<TEAM>`.
* **Features** (`ff/features`): one row per player-game with strictly prior-game information —
  rolling usage / production (means, EWMs, career, season-to-date, target / carry / red-zone shares,
  prior seasons), expected points, own-team tendencies (pace, pass rate, PROE, implied total, spread,
  home / rest / roof), opponent points allowed by position and defensive EPA, availability (injury
  report, practice, roster status, depth chart, snap history), season-start market priors and
  demographics. 1,497 features; a test proves no leakage by truncating history.
* **Models** (`ff/models`): per position, LightGBM mean + five quantile regressors, an XGBoost mean
  blended with a holdout-tuned weight, and a play-probability classifier, with time-decayed sample
  weights; a season model (points per game x games, quantiles of the total) blended with market
  signals using weights fitted out of fold. Quantiles are calibrated and turned into samplable
  distributions (`ff/models/calibration.py`).
* **Backtests** (`ff_outputs/backtest_weekly.md`, `backtest_season.md`): walk-forward by season
  (weekly 2021-2025, season 2019-2025) against last-4 / season-to-date / previous-season /
  expected-points / market baselines. For PPR the weekly model beats every baseline on every position
  (e.g. RB MAE 3.87 vs 4.13 for the best baseline, WR Spearman 0.70 vs 0.64); the season blend
  beats ADP on Spearman of season totals (0.58 vs 0.57 overall, better in the top 150).

## 8. Limitations

* 2026 has no played weeks yet: week-1 availability features rely on ESPN injury status and the
  roster / depth-chart feeds (nflverse publishes the injury report during the week). Re-run
  `update-data` + `project --refresh` on game day.
* Season projections for starting QBs lean on the market blend (the pure model is weaker than ADP
  for QBs); rookies and players who changed teams have thinner histories.
* Weights in the waiver score, FAAB curve and trade fairness are documented heuristics
  (`WaiverSettings`, `TradeSettings`), not fitted to real waiver outcomes.
* The season simulator does not model median-win / all-play weeks, divisions, head-to-head
  tie-breakers or future roster moves; correlations use literature defaults.
* The ESPN adapter is untested against a live league, Yahoo is a stub, IDP leagues are not supported.
* Everything was built and validated for the 2026 season with data through 2025; other seasons
  need `update-data --seasons` and a rebuild.
