# Weekly model feature importance (scoring f45df7205b)

LightGBM gain of the refit mean regressor per position; `gain_share` is the share of the total gain of the selected feature set.

## QB  (300 selected features, 132 rounds, blend_w(lgb)=1.00)

| rank | feature | gain share | splits |
|---:|---|---:|---:|
| 1 | `a_depth_rank` | 14.63% | 30 |
| 2 | `a_depth_starter` | 12.86% | 13 |
| 3 | `r_attempts_l1` | 10.57% | 24 |
| 4 | `t_implied_total` | 8.71% | 125 |
| 5 | `r_completions_l1` | 7.04% | 16 |
| 6 | `r_passing_yards_l1` | 4.50% | 19 |
| 7 | `r_fp_l3` | 2.32% | 14 |
| 8 | `r_passing_yards_l3` | 1.59% | 2 |
| 9 | `r_fp_l1` | 1.30% | 16 |
| 10 | `m_adp_low` | 1.29% | 15 |
| 11 | `t_total_line` | 1.29% | 51 |
| 12 | `r_fp_ewm5` | 1.17% | 13 |
| 13 | `r_fp_ewm5_pos_rank` | 1.08% | 11 |
| 14 | `t_fp_QB_ewm6` | 0.83% | 14 |
| 15 | `m_adp_sd` | 0.81% | 15 |
| 16 | `m_adp_high` | 0.73% | 14 |
| 17 | `r_fp_ytd` | 0.70% | 12 |
| 18 | `r_fp_car` | 0.65% | 17 |
| 19 | `m_adp_pct` | 0.51% | 18 |
| 20 | `m_adp_filled` | 0.51% | 6 |
| 21 | `t_wind` | 0.49% | 27 |
| 22 | `t_fp_QB_l8` | 0.46% | 13 |
| 23 | `r_offense_snaps_l1` | 0.45% | 4 |
| 24 | `r_rushing_first_downs_car` | 0.43% | 15 |
| 25 | `r_carry_share_l10` | 0.42% | 12 |
| 26 | `r_fp_l10` | 0.42% | 9 |
| 27 | `x_total_fantasy_points_exp_l3` | 0.40% | 15 |
| 28 | `x_exp_share_ytd` | 0.38% | 11 |
| 29 | `d_draft_pick` | 0.38% | 20 |
| 30 | `r_fp_sd10` | 0.38% | 18 |

## RB  (350 selected features, 211 rounds, blend_w(lgb)=0.90)

| rank | feature | gain share | splits |
|---:|---|---:|---:|
| 1 | `r_yards_scrimmage_ewm2` | 27.32% | 142 |
| 2 | `r_opportunities_ewm2` | 14.49% | 75 |
| 3 | `r_fp_ewm5` | 13.67% | 84 |
| 4 | `r_fp_ewm5_pos_rank` | 3.69% | 87 |
| 5 | `r_fp_ewm2` | 3.46% | 51 |
| 6 | `r_offense_pct_l1` | 1.79% | 225 |
| 7 | `r_yards_scrimmage_ewm5` | 1.72% | 39 |
| 8 | `r_touches_ewm2` | 0.91% | 41 |
| 9 | `m_adp_pos_rank` | 0.81% | 77 |
| 10 | `t_implied_total` | 0.61% | 112 |
| 11 | `m_adp_sd` | 0.59% | 115 |
| 12 | `r_offense_snaps_l1` | 0.55% | 97 |
| 13 | `a_prev_snap_pct` | 0.50% | 77 |
| 14 | `m_adp_low` | 0.45% | 62 |
| 15 | `m_adp_high` | 0.45% | 64 |
| 16 | `m_adp_filled` | 0.44% | 96 |
| 17 | `r_opp_share_l3` | 0.33% | 48 |
| 18 | `m_adp_pct` | 0.31% | 56 |
| 19 | `a_depth_rank` | 0.31% | 71 |
| 20 | `t_total_line` | 0.30% | 54 |
| 21 | `r_yards_share_ytd` | 0.30% | 53 |
| 22 | `d_draft_pick` | 0.25% | 72 |
| 23 | `r_yards_scrimmage_l5` | 0.23% | 37 |
| 24 | `m_adp_rank` | 0.22% | 54 |
| 25 | `r_opportunities_l3` | 0.21% | 27 |
| 26 | `r_fp_ytd` | 0.20% | 45 |
| 27 | `o_fp_allowed_RB_l4` | 0.20% | 65 |
| 28 | `o_turnovers_ewm6` | 0.20% | 55 |
| 29 | `a_play_streak` | 0.20% | 56 |
| 30 | `r_yards_scrimmage_ytd` | 0.20% | 35 |

## WR  (350 selected features, 191 rounds, blend_w(lgb)=0.60)

| rank | feature | gain share | splits |
|---:|---|---:|---:|
| 1 | `r_fp_ewm5` | 32.47% | 60 |
| 2 | `r_yards_scrimmage_ewm5` | 8.08% | 15 |
| 3 | `r_opportunities_ewm2` | 7.70% | 17 |
| 4 | `r_target_share_ewm2` | 5.14% | 12 |
| 5 | `r_fp_ewm5_pos_rank` | 3.83% | 10 |
| 6 | `r_receiving_first_downs_ewm5` | 3.20% | 16 |
| 7 | `r_opportunities_ewm5` | 2.94% | 16 |
| 8 | `r_offense_pct_l1` | 2.52% | 93 |
| 9 | `r_touches_ewm5` | 2.32% | 18 |
| 10 | `r_receptions_ewm5` | 1.78% | 22 |
| 11 | `r_target_share_ewm5` | 1.20% | 21 |
| 12 | `r_offense_snaps_l1` | 1.19% | 41 |
| 13 | `r_wopr_ewm2` | 0.95% | 7 |
| 14 | `r_wopr_ewm5` | 0.87% | 3 |
| 15 | `r_fp_ewm2` | 0.84% | 9 |
| 16 | `m_adp_pos_rank` | 0.81% | 39 |
| 17 | `r_targets_ewm2` | 0.81% | 4 |
| 18 | `r_receiving_yards_after_catch_ewm5` | 0.77% | 18 |
| 19 | `r_touches_ewm2` | 0.73% | 15 |
| 20 | `r_targets_ewm5` | 0.69% | 3 |
| 21 | `m_adp_filled` | 0.68% | 31 |
| 22 | `m_adp_low` | 0.66% | 26 |
| 23 | `m_adp_sd` | 0.65% | 32 |
| 24 | `r_receptions_ewm2` | 0.62% | 11 |
| 25 | `t_implied_total` | 0.56% | 52 |
| 26 | `r_fp_l5` | 0.50% | 6 |
| 27 | `r_receiving_first_downs_l10` | 0.39% | 15 |
| 28 | `a_depth_rank` | 0.37% | 26 |
| 29 | `m_adp_high` | 0.36% | 21 |
| 30 | `a_prev_snap_pct` | 0.35% | 22 |

## TE  (300 selected features, 312 rounds, blend_w(lgb)=0.60)

| rank | feature | gain share | splits |
|---:|---|---:|---:|
| 1 | `r_opportunities_ewm5` | 12.25% | 40 |
| 2 | `r_touches_ewm5` | 10.94% | 26 |
| 3 | `r_target_share_ewm5` | 9.83% | 41 |
| 4 | `r_fp_ewm5` | 4.99% | 19 |
| 5 | `r_opportunities_ewm2` | 2.25% | 17 |
| 6 | `r_wopr_ewm2` | 2.11% | 21 |
| 7 | `r_yards_scrimmage_ewm5` | 1.68% | 26 |
| 8 | `r_yards_scrimmage_ewm2` | 1.43% | 21 |
| 9 | `r_offense_pct_l1` | 1.24% | 126 |
| 10 | `r_receiving_yards_ewm5` | 1.07% | 14 |
| 11 | `r_receiving_yards_l10` | 0.97% | 18 |
| 12 | `r_opp_share_ytd` | 0.77% | 27 |
| 13 | `r_yards_scrimmage_l10` | 0.77% | 17 |
| 14 | `m_adp_sd` | 0.74% | 81 |
| 15 | `r_touches_l10` | 0.70% | 33 |
| 16 | `r_tgt_share_ytd` | 0.70% | 25 |
| 17 | `r_offense_snaps_l1` | 0.59% | 81 |
| 18 | `r_wopr_ytd` | 0.59% | 29 |
| 19 | `a_prev_snap_pct` | 0.49% | 42 |
| 20 | `r_wopr_ewm5` | 0.47% | 17 |
| 21 | `r_fp_ewm5_pos_rank` | 0.45% | 11 |
| 22 | `t_implied_total` | 0.44% | 53 |
| 23 | `r_touches_ewm2` | 0.43% | 16 |
| 24 | `r_opportunities_ytd` | 0.42% | 30 |
| 25 | `r_yards_scrimmage_l5` | 0.41% | 28 |
| 26 | `r_prev_receiving_yards` | 0.41% | 26 |
| 27 | `r_yards_share_ytd` | 0.39% | 23 |
| 28 | `r_prev_yards_scrimmage` | 0.35% | 34 |
| 29 | `r_target_share_ytd` | 0.34% | 13 |
| 30 | `d_draft_pick` | 0.29% | 58 |

## K  (120 selected features, 85 rounds, blend_w(lgb)=1.00)

| rank | feature | gain share | splits |
|---:|---|---:|---:|
| 1 | `t_temp` | 10.87% | 45 |
| 2 | `t_moneyline` | 10.52% | 29 |
| 3 | `t_implied_total` | 5.57% | 19 |
| 4 | `t_spread` | 4.21% | 15 |
| 5 | `t_wind` | 3.01% | 15 |
| 6 | `r_fp_ewm5` | 2.18% | 10 |
| 7 | `o_def_sec_per_play_l4` | 2.10% | 12 |
| 8 | `r_fg_long_car` | 2.03% | 11 |
| 9 | `r_fg_made_40_49_ewm5` | 1.97% | 11 |
| 10 | `m_adp_pct` | 1.96% | 10 |
| 11 | `r_pat_made_car` | 1.88% | 11 |
| 12 | `o_pass_oe_prev` | 1.79% | 10 |
| 13 | `t_neutral_pass_rate_prev` | 1.77% | 10 |
| 14 | `o_sacks_taken_ewm6` | 1.74% | 9 |
| 15 | `m_adp_high` | 1.65% | 8 |
| 16 | `t_tm_passing_yards_ytd` | 1.62% | 8 |
| 17 | `r_fg_made_50p_ytd` | 1.49% | 8 |
| 18 | `o_turnovers_ytd` | 1.49% | 10 |
| 19 | `t_plays_ytd` | 1.40% | 9 |
| 20 | `o_def_explosive_rate_prev` | 1.30% | 9 |
| 21 | `r_prev2_fp` | 1.24% | 7 |
| 22 | `o_def_success_rate_ytd` | 1.19% | 7 |
| 23 | `o_success_rate_prev` | 1.15% | 7 |
| 24 | `t_tm_air_yards_l4` | 1.11% | 6 |
| 25 | `r_fp_l10` | 1.08% | 6 |
| 26 | `o_success_rate_ytd` | 1.07% | 6 |
| 27 | `r_fg_long_l3` | 1.03% | 6 |
| 28 | `r_pat_att_car` | 1.02% | 5 |
| 29 | `t_dropbacks_l8` | 1.00% | 6 |
| 30 | `t_fp_RB_prev` | 0.97% | 6 |

## DST  (150 selected features, 137 rounds, blend_w(lgb)=1.00)

| rank | feature | gain share | splits |
|---:|---|---:|---:|
| 1 | `t_opp_implied` | 17.22% | 97 |
| 2 | `t_moneyline` | 3.83% | 22 |
| 3 | `t_spread` | 3.81% | 36 |
| 4 | `o_sacks_taken_ytd` | 1.46% | 26 |
| 5 | `t_turnovers_ytd` | 1.30% | 31 |
| 6 | `o_sacks_taken_ewm6` | 1.22% | 22 |
| 7 | `t_def_success_rate_l8` | 1.19% | 28 |
| 8 | `t_explosive_rate_l4` | 1.14% | 26 |
| 9 | `o_success_rate_l4` | 1.06% | 13 |
| 10 | `o_def_sec_per_play_l8` | 1.06% | 23 |
| 11 | `t_no_huddle_rate_l8` | 1.05% | 26 |
| 12 | `r_games_car` | 1.03% | 24 |
| 13 | `r_def_qb_hits_ewm5` | 1.02% | 21 |
| 14 | `t_air_yards_per_att_ytd` | 1.00% | 22 |
| 15 | `r_def_pass_defended_ewm2` | 0.99% | 22 |
| 16 | `t_neutral_pass_rate_l4` | 0.98% | 25 |
| 17 | `r_prev_fp` | 0.96% | 21 |
| 18 | `t_no_huddle_rate_prev` | 0.96% | 25 |
| 19 | `t_favored` | 0.93% | 2 |
| 20 | `t_yards_per_play_l8` | 0.91% | 23 |
| 21 | `o_def_pass_epa_per_db_prev` | 0.90% | 20 |
| 22 | `t_pass_oe_l4` | 0.88% | 23 |
| 23 | `o_success_rate_ewm6` | 0.87% | 16 |
| 24 | `t_plays_l8` | 0.85% | 24 |
| 25 | `o_success_rate_l8` | 0.84% | 19 |
| 26 | `r_fp_car` | 0.83% | 19 |
| 27 | `o_def_sec_per_play_ewm6` | 0.82% | 20 |
| 28 | `t_fp_QB_ytd` | 0.81% | 18 |
| 29 | `o_success_rate_ytd` | 0.80% | 17 |
| 30 | `o_sacks_taken_prev` | 0.78% | 18 |
