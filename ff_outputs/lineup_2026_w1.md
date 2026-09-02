# Lineup — Gridiron Gang — week 1

Mode: win_prob; expected points 116.9; P(win) 56.2% vs Two Minute Drill (108.2 expected)

## Starters

| slot | name | position | team | opponent | mean | p_play | sd | q10 | q90 |
|---|---|---|---|---|---|---|---|---|---|
| QB | Bo Nix | QB | DEN | KC | 15.79 | 0.99 | 7.76 | 5.85 | 25.81 |
| RB | Christian McCaffrey | RB | SF | LA | 20.19 | 0.97 | 9.39 | 7.30 | 28.76 |
| RB | Ashton Jeanty | RB | LV | MIA | 15.67 | 0.97 | 8.43 | 6.42 | 24.10 |
| WR | Terry McLaurin | WR | WAS | PHI | 11.69 | 1.00 | 7.00 | 3.40 | 19.63 |
| WR | Ladd McConkey | WR | LAC | ARI | 12.73 | 0.99 | 7.59 | 2.17 | 21.18 |
| TE | Juwan Johnson | TE | NO | DET | 9.96 | 1.00 | 5.76 | 1.94 | 15.20 |
| FLEX | Breece Hall | RB | NYJ | TEN | 14.29 | 0.97 | 7.39 | 4.58 | 22.46 |
| K | Brandon Aubrey | K | DAL | NYG | 9.35 | 1.00 | 4.55 | 3.40 | 14.45 |
| DEF | DEN DST | DST | DEN | KC | 7.18 | 1.00 | 5.25 | 1.30 | 15.63 |

## Bench

| name | position | team | opponent | mean | p_play | sd |
|---|---|---|---|---|---|---|
| Geno Smith | QB | NYJ | TEN | 12.38 | 0.94 | 8.24 |
| Stefon Diggs | WR | WAS | PHI | 9.09 | 0.99 | 6.14 |
| Colby Parkinson | TE | LA | SF | 7.81 | 1.00 | 5.45 |
| Jauan Jennings | WR | MIN | GB | 7.63 | 0.99 | 6.48 |
| Ryan Flournoy | WR | DAL | NYG | 6.82 | 0.99 | 6.45 |

## Changes vs the current lineup

| action | name | position | from_slot | to_slot | mean |
|---|---|---|---|---|---|
| start | Terry McLaurin | WR | BN | WR | 11.69 |
| bench | Stefon Diggs | WR | WR | BN | 9.09 |

## Rostered players without a projection this week (bye / inactive / IR)

| slot | player_id | name | position |
|---|---|---|---|
| BN | 00-0040130 | Jayden Higgins | WR |

## Notes

- favourite (E[me]=116.9 vs E[opp]=108.2): prefer consistent floor plays and players positively correlated with the opponent's starters
- mean-optimal lineup is already win-probability optimal (no single swap gains > 0.002)
