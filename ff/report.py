"""Markdown weekly report (DESIGN.md §1): lineup, matchups, waivers, streaming, trades, odds, injuries, outlook.

:func:`weekly_report` is a pure function of a :class:`ff.config.LeagueConfig`, a
:class:`ff.platforms.base.LeagueSnapshot` and weekly ProjectionTables (``{week: table}``), so it runs
on the synthetic league in the tests. The CLI (``python -m ff report``) feeds it the cached model
projections and writes ``ff_outputs/report_<season>_w<week>.md``.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ff.config import LeagueConfig
from ff.utils import get_logger

log = get_logger(__name__)

__all__ = ["weekly_report", "injury_watch", "next_week_outlook", "INJURY_P_PLAY"]

#: rostered players whose play probability is below this are listed in the injury watch
INJURY_P_PLAY: float = 0.8


def _week_rows(table: pd.DataFrame, week: int) -> pd.DataFrame:
    df = table
    if "week" in df.columns and df["week"].nunique() > 1:
        df = df[df["week"].astype(int) == int(week)]
    df = df.copy()
    df["player_id"] = df["player_id"].astype(str)
    return df.drop_duplicates("player_id")


def _team_names(snapshot: Any) -> dict[str, str]:
    t = snapshot.teams
    return dict(zip(t["team_id"].astype(str), t["team_name"].astype(str)))


def _my_roster(snapshot: Any, team_id: str | None = None) -> pd.DataFrame:
    tid = str(team_id or snapshot.my_team_id)
    ro = snapshot.rosters
    return ro[ro["team_id"].astype(str) == tid].copy()


def injury_watch(snapshot: Any, proj_week: pd.DataFrame, week: int, bye_weeks: Mapping[str, int] | None = None,
                 threshold: float = INJURY_P_PLAY, team_id: str | None = None) -> pd.DataFrame:
    """My rostered players at risk this week: ``p_play < threshold`` or no projection row (bye / inactive / IR).

    Columns: ``player_id, name, position, team, slot, p_play, mean, status, reason``.
    """
    ro = _my_roster(snapshot, team_id)
    pw = _week_rows(proj_week, week).set_index("player_id")
    bye_weeks = bye_weeks or {}
    recs = []
    for r in ro.itertuples(index=False):
        pid = str(r.player_id)
        name = getattr(r, "name", None) or pid
        pos = getattr(r, "position", None)
        slot = str(r.slot)
        if pid in pw.index:
            row = pw.loc[pid]
            name = row.get("name", name) if isinstance(row.get("name"), str) else name
            pos = row.get("position", pos)
            p = float(row["p_play"]) if not pd.isna(row["p_play"]) else 1.0
            status = row.get("espn_status") if "espn_status" in pw.columns else None
            if p < threshold:
                reason = "doubtful/out" if p < 0.4 else ("questionable" if p < 0.9 else "minor risk")
                recs.append({"player_id": pid, "name": name, "position": pos, "team": row.get("team"), "slot": slot, "p_play": p,
                             "mean": float(row["mean"]), "status": status if isinstance(status, str) else "", "reason": reason})
        else:
            team = getattr(r, "nfl_team", None)
            if isinstance(team, str) and bye_weeks.get(team) == int(week):
                reason = "bye week"
            elif slot in ("IR", "TAXI"):
                reason = f"on {slot}"
            elif pid.startswith(("manual_", "sleeper_", "espn_", "yahoo_")):
                reason = "unmapped player (no projection)"
            else:
                reason = "no projection (not on an active roster / IR / not playing)"
            recs.append({"player_id": pid, "name": name, "position": pos, "team": team, "slot": slot, "p_play": 0.0,
                         "mean": 0.0, "status": "", "reason": reason})
    cols = ["player_id", "name", "position", "team", "slot", "p_play", "mean", "status", "reason"]
    df = pd.DataFrame(recs, columns=cols)
    return df.sort_values(["p_play", "mean"], ascending=[True, False]).reset_index(drop=True)


def next_week_outlook(cfg: LeagueConfig, snapshot: Any, tables: Mapping[int, pd.DataFrame], week: int,
                      bye_weeks: Mapping[str, int] | None = None, team_id: str | None = None) -> dict[str, Any]:
    """Next week's opponent, my mean-optimal expected points, the opponent's, and my players on bye.

    Returns ``{'week', 'opponent', 'opponent_name', 'my_points', 'opp_points', 'byes': DataFrame, 'lineup': DataFrame}``
    (``my_points`` NaN when no projection exists for next week).
    """
    from ff.engine.lineup import optimize_lineup
    nxt = int(week) + 1
    tid = str(team_id or snapshot.my_team_id)
    names = _team_names(snapshot)
    opp = snapshot.opponent_of(tid, week=nxt)
    out: dict[str, Any] = {"week": nxt, "opponent": opp, "opponent_name": names.get(str(opp), opp) if opp else None,
                           "my_points": np.nan, "opp_points": np.nan, "byes": pd.DataFrame(), "lineup": pd.DataFrame()}
    ro = _my_roster(snapshot, tid)
    bye_weeks = bye_weeks or {}
    if "nfl_team" in ro.columns:
        on_bye = ro[ro["nfl_team"].map(lambda t: bye_weeks.get(t) == nxt if isinstance(t, str) else False)]
        out["byes"] = on_bye[[c for c in ("name", "position", "nfl_team", "slot") if c in on_bye.columns]]
    if nxt not in tables:
        return out
    pw = _week_rows(tables[nxt], nxt)
    if "nfl_team" not in ro.columns or out["byes"].empty:
        mine_ids = set(ro["player_id"].astype(str))
        teams_playing = set(pw["team"].dropna().astype(str))
        rostered = pw[pw["player_id"].isin(mine_ids)]
        # players rostered but without a row next week whose team is not in the table are on bye / inactive
        absent = ro[~ro["player_id"].astype(str).isin(set(rostered["player_id"]))]
        if "nfl_team" in absent.columns:
            absent = absent[~absent["nfl_team"].astype(str).isin(teams_playing)]
            out["byes"] = absent[[c for c in ("name", "position", "nfl_team", "slot") if c in absent.columns]]
    mine = pw[pw["player_id"].isin(set(ro["player_id"].astype(str)))]
    if len(mine):
        res = optimize_lineup(mine, cfg, mode="mean")
        out["my_points"] = float(res.expected_points)
        out["lineup"] = res.slots
    if opp:
        oro = _my_roster(snapshot, opp)
        theirs = pw[pw["player_id"].isin(set(oro["player_id"].astype(str)))]
        if len(theirs):
            out["opp_points"] = float(optimize_lineup(theirs, cfg, mode="mean").expected_points)
    return out


def weekly_report(cfg: LeagueConfig, snapshot: Any, tables: Mapping[int, pd.DataFrame] | pd.DataFrame,
                  proj_ros: pd.DataFrame | None = None, week: int | None = None, n_sims: int = 2000,
                  rng: np.random.Generator | None = None, trending: pd.DataFrame | None = None,
                  market_values: Any = None, simulate: bool = True, out_path: str | Path | None = None,
                  bye_weeks: Mapping[str, int] | None = None, n_trades: int = 3, top_fa: int = 10,
                  max_moves: int = 5) -> str:
    """Full markdown weekly report for my team.

    Sections: lineup recommendation with win probability, league matchup table, top waiver adds with FAAB
    bids, streaming plans (DST / K), best trade targets, playoff / title odds, injury watch (``p_play`` <
    :data:`INJURY_P_PLAY` on my roster) and next-week outlook. ``tables`` are weekly ProjectionTables
    (``{week: table}`` or one multi-week frame); ``proj_ros`` defaults to their rest-of-season aggregate.
    Saved to ``out_path`` when given.
    """
    from ff.cli import md_table, run_lineup, run_sim, run_trade_find, run_waivers
    from ff.engine.simulate import weekly_matchup_table
    from ff.engine.waivers import ros_from_weekly

    rng = rng or np.random.default_rng(0)
    if isinstance(tables, pd.DataFrame):
        tables = {int(w): g for w, g in tables.groupby(tables["week"].astype(int))}
    tables = {int(w): t for w, t in tables.items() if t is not None and len(t)}
    week = int(week if week is not None else snapshot.week)
    if week not in tables:
        raise ValueError(f"no projection table for week {week}")
    proj_week = tables[week]
    if proj_ros is None:
        proj_ros = ros_from_weekly(tables, start_week=week)
    if bye_weeks is None:
        try:
            from ff.projections import nfl_bye_weeks
            bye_weeks = nfl_bye_weeks(int(snapshot.season))
        except Exception:  # pragma: no cover
            bye_weeks = {}
    names = _team_names(snapshot)
    me = str(snapshot.my_team_id)
    my_name = names.get(me, me)
    teams = snapshot.teams.copy()
    teams["team_id"] = teams["team_id"].astype(str)
    mine = teams[teams["team_id"] == me]
    record = ""
    if len(mine):
        r = mine.iloc[0]
        record = f"record {int(r['wins'])}-{int(r['losses'])}" + (f"-{int(r['ties'])}" if int(r.get("ties", 0)) else "") + \
                 f", {float(r['points_for']):.1f} PF"
        if str(cfg.waiver_type).lower() == "faab" and "faab_left" in mine.columns:
            record += f", FAAB ${float(r['faab_left']):.0f}"
    today = _dt.date.today().isoformat()
    lines = [f"# {cfg.name} — week {week} report for {my_name}", "",
             f"_{today}; {cfg.teams} teams, {cfg.scoring_preset} scoring, platform {cfg.platform.platform}; {record}_", ""]

    # 1. lineup ---------------------------------------------------------------
    lines += ["## 1. Lineup", ""]
    try:
        lu = run_lineup(cfg, snapshot, proj_week, mode="win_prob", n_sims=min(int(n_sims) * 2, 10000), rng=rng)
        res = lu["result"]
        opp = lu["opponent"]
        head = f"Expected points **{res.expected_points:.1f}**"
        if res.win_prob is not None:
            head += f", win probability **{res.win_prob:.0%}**"
        if opp and lu["opp_result"] is not None:
            head += f" vs **{names.get(opp, opp)}** ({lu['opp_result'].expected_points:.1f} expected)"
        if res.mean_lineup_win_prob is not None and res.win_prob is not None and res.win_prob > res.mean_lineup_win_prob + 1e-9:
            head += f"; the max-points lineup would win {res.mean_lineup_win_prob:.0%}"
        lines += [head + ".", "", md_table(res.slots, ["slot", "name", "position", "team", "opponent", "mean", "p_play", "q10", "q90"]), ""]
        if len(lu["delta"]):
            lines += ["Changes vs the lineup currently set:", "", md_table(lu["delta"], ["action", "name", "position", "from_slot", "to_slot", "mean"]), ""]
        else:
            lines += ["The lineup currently set is already optimal.", ""]
        for n in res.notes:
            lines.append(f"- {n}")
        if res.notes:
            lines.append("")
    except Exception as exc:
        log.warning("lineup section failed: %s", exc)
        lines += [f"_lineup unavailable: {exc}_", ""]

    # 2. matchups -------------------------------------------------------------
    lines += ["## 2. Matchups this week", ""]
    try:
        mt = weekly_matchup_table(snapshot, proj_week, cfg, n=min(int(n_sims) * 2, 10000), rng=rng, week=week)
        if len(mt):
            mt = mt.copy()
            mt["home_win_prob"] = (mt["home_win_prob"] * 100).round(0)
            mt["away_win_prob"] = (mt["away_win_prob"] * 100).round(0)
            mt = mt.rename(columns={"home_team_name": "home", "away_team_name": "away", "home_exp": "home pts", "away_exp": "away pts",
                                    "home_win_prob": "home win %", "away_win_prob": "away win %"})
            lines += [md_table(mt, ["home", "home pts", "home win %", "away", "away pts", "away win %"], 1), ""]
        else:
            lines += ["_no matchups scheduled this week_", ""]
    except Exception as exc:
        log.warning("matchup section failed: %s", exc)
        lines += [f"_matchups unavailable: {exc}_", ""]

    # 3-4. waivers + streaming ------------------------------------------------
    lines += ["## 3. Waiver wire", ""]
    try:
        wv = run_waivers(cfg, snapshot, proj_week, proj_ros, tables=tables, trending=trending, max_moves=max_moves,
                         n_sims=max(200, int(n_sims) // 3), rng=rng, simulate=simulate, top=top_fa)
        moves, ranked = wv["moves"], wv["ranked"]
        if len(moves):
            m = moves.copy()
            if "delta_title_odds" in m.columns:
                m["delta_title_odds"] = m["delta_title_odds"] * 100
            m = m.rename(columns={"add_name": "add", "add_pos": "pos", "drop_name": "drop", "delta_ros_value": "ROS value +",
                                  "delta_week_points": "this week +", "delta_title_odds": "title odds + (pp)", "faab_bid": "FAAB bid",
                                  "faab_low": "low", "faab_high": "high"})
            lines += [md_table(m, ["priority", "add", "pos", "drop", "drop_pos", "ROS value +", "this week +", "title odds + (pp)", "FAAB bid", "low", "high"], 1), ""]
            for r in moves.itertuples(index=False):
                lines.append(f"{int(r.priority)}. {r.rationale}")
            lines.append("")
        else:
            lines += ["_No add improves the roster right now._", ""]
        if len(ranked):
            lines += [f"Top {top_fa} free agents by score:", "",
                      md_table(ranked.head(top_fa), ["tier", "name", "position", "team", "week_mean", "ros_mean", "ros_fppg", "vorp",
                                                     "value_over_mine", "market_heat", "score"], 1), ""]
        lines += ["## 4. Streaming plan", ""]
        streams = wv.get("streams") or {}
        if streams:
            for pos, s in streams.items():
                plan = s.attrs.get("plan") if hasattr(s, "attrs") else None
                if plan:
                    lines.append(f"- **{pos}**: {plan}")
                if len(s):
                    lines += ["", md_table(s.head(5), ["name", "team", "owned", "this_week", "next_avg", "horizon_total", "score"], 1), ""]
        else:
            lines += ["_no streaming candidates_", ""]
    except Exception as exc:
        log.warning("waiver section failed: %s", exc)
        lines += [f"_waivers unavailable: {exc}_", "", "## 4. Streaming plan", "", "_unavailable_", ""]

    # 5. trades ---------------------------------------------------------------
    lines += ["## 5. Trade targets", ""]
    try:
        props = run_trade_find(cfg, snapshot, proj_ros, tables=tables if simulate else None, market_values=market_values,
                               max_results=n_trades, n_sims=max(200, int(n_sims) // 4), rng=rng)
        if len(props):
            p = props.copy()
            if "my_delta_title" in p.columns:
                p["my_delta_title"] = p["my_delta_title"] * 100
            p = p.rename(columns={"other_team_name": "with", "give_names": "give", "get_names": "get", "my_delta": "my value +",
                                  "their_delta": "their value +", "their_market_delta": "their market +", "my_lineup_delta": "my ppg +",
                                  "my_delta_title": "title odds + (pp)"})
            lines += [md_table(p, ["with", "package", "give", "get", "my value +", "their value +", "their market +", "fairness", "my ppg +", "title odds + (pp)"], 1), ""]
            for r in props.itertuples(index=False):
                lines.append(f"- {r.give_names} for {r.get_names} ({r.other_team_name}): {r.rationale}")
            lines.append("")
        else:
            lines += ["_No trade both improves my roster and looks fair to the other side._", ""]
    except Exception as exc:
        log.warning("trade section failed: %s", exc)
        lines += [f"_trade search unavailable: {exc}_", ""]

    # 6. odds -----------------------------------------------------------------
    lines += ["## 6. Playoff and title odds", ""]
    if simulate:
        try:
            res = run_sim(cfg, snapshot, tables, n=int(n_sims), rng=rng)
            pt = res.per_team.copy()
            for c in ("playoff_odds", "bye_odds", "finals_odds", "title_odds"):
                pt[c] = pt[c] * 100
            pt = pt.rename(columns={"playoff_odds": "playoff %", "bye_odds": "bye %", "finals_odds": "final %", "title_odds": "title %"})
            pt["team_name"] = pt["team_name"].map(lambda n: f"**{n}**" if str(n) == my_name else n)
            lines += [f"{int(n_sims)} simulated seasons from week {snapshot.week}; every team starts its best projected lineup.", "",
                      md_table(pt, ["team_name", "exp_wins", "exp_losses", "exp_points", "avg_seed", "playoff %", "bye %", "final %", "title %"], 1), ""]
        except Exception as exc:
            log.warning("simulation section failed: %s", exc)
            lines += [f"_simulation unavailable: {exc}_", ""]
    else:
        lines += ["_season simulation skipped (--no-sim)_", ""]

    # 7. injuries -------------------------------------------------------------
    lines += ["## 7. Injury watch (my roster)", ""]
    try:
        iw = injury_watch(snapshot, proj_week, week, bye_weeks=bye_weeks)
        if len(iw):
            lines += [md_table(iw, ["name", "position", "team", "slot", "p_play", "mean", "status", "reason"]), ""]
        else:
            lines += [f"_Everyone on the roster projects to play (p_play >= {INJURY_P_PLAY:.0%})._", ""]
    except Exception as exc:
        log.warning("injury section failed: %s", exc)
        lines += [f"_injury watch unavailable: {exc}_", ""]

    # 8. outlook --------------------------------------------------------------
    lines += [f"## 8. Next week outlook (week {week + 1})", ""]
    try:
        ol = next_week_outlook(cfg, snapshot, tables, week, bye_weeks=bye_weeks)
        if ol["opponent"]:
            s = f"Opponent: **{ol['opponent_name']}**"
            if not np.isnan(ol["my_points"]):
                s += f"; projected {ol['my_points']:.1f} vs {ol['opp_points']:.1f}" if not np.isnan(ol["opp_points"]) else f"; projected {ol['my_points']:.1f}"
            lines.append(s + ".")
        elif week + 1 > cfg.regular_season_weeks:
            lines.append("No regular-season matchup next week (playoffs / season over).")
        else:
            lines.append("No opponent found on the schedule for next week.")
        if len(ol["byes"]):
            b = ol["byes"]
            lines.append("On bye next week: " + ", ".join(f"{n} ({p})" for n, p in zip(b.get("name", b.iloc[:, 0]), b.get("position", [""] * len(b)))) + ".")
        else:
            lines.append("No bye-week players next week.")
        lines.append("")
    except Exception as exc:
        log.warning("outlook section failed: %s", exc)
        lines += [f"_outlook unavailable: {exc}_", ""]

    md = "\n".join(lines)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md)
        log.info("wrote %s", p)
    return md
