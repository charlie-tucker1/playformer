# Draft simulation — My League (12 teams, snake, slot 6, 1 draft(s) per strategy)

Opponents follow ADP with log-normal noise and need-aware positional penalties. `lineup_points` = projected
season points of the best starting lineup; `roster_value` adds a discounted bench value.

| strategy | lineup points (mean) | sd | roster value (mean) | sd |
|---|---|---|---|---|
| adp | 1602.2 | 0.0 | 1629.2 | 0.0 |
| assistant | 1711.5 | 0.0 | 1729.2 | 0.0 |

## assistant: roster from draft 1 (lineup 1711.5 pts)

| round | name | position | team | bye | proj | vorp | adp | starter |
|---|---|---|---|---|---|---|---|---|
| 1 | Christian McCaffrey | RB | SF | 8 | 248.3 | 131.3 | 6.5 | True |
| 2 | Saquon Barkley | RB | PHI | 10 | 216.3 | 99.3 | 18.8 | True |
| 3 | Trey McBride | TE | ARI | 14 | 212.7 | 98.4 | 29.0 | True |
| 4 | Jaylen Waddle | WR | MIA | 6 | 185.1 | 55.7 | 44.7 | True |
| 5 | Terry McLaurin | WR | WAS | 7 | 177.3 | 48.0 | 48.3 | True |
| 6 | Jalen Hurts | QB | PHI | 10 | 270.9 | 39.3 | 78.9 | True |
| 7 | Tyler Warren | TE | IND | 13 | 159.7 | 45.4 | 65.4 | True |
| 8 | Michael Pittman | WR | IND | 13 | 157.6 | 28.3 | 76.0 | False |
| 9 | Caleb Williams | QB | CHI | 10 | 266.4 | 34.8 | 89.4 | False |
| 10 | Rachaad White | RB | TB | 10 | 122.3 | 5.3 | 114.9 | False |
| 11 | KC Concepcion | WR | CLE | 11 | 131.9 | 2.6 | 119.5 | False |
| 12 | Tyjae Spears | RB | TEN | 9 | 114.9 | -2.1 | 130.1 | False |
| 13 | Brandon Aubrey | K | DAL | 14 | 118.6 | 20.1 | 128.2 | True |
| 14 | DET DST | DST | DET | 6 | 122.6 | 3.2 | 129.4 | True |
| 15 | Tre Tucker | WR | LV | 13 | 123.4 | -6.0 | 131.5 | False |

## adp: roster from draft 1 (lineup 1602.2 pts)

| round | name | position | team | bye | proj | vorp | adp | starter |
|---|---|---|---|---|---|---|---|---|
| 1 | Amon-Ra St. Brown | WR | DET | 6 | 257.6 | 128.3 | 6.4 | True |
| 2 | Rashee Rice | WR | KC | 5 | 209.4 | 80.1 | 16.1 | True |
| 3 | Trey McBride | TE | ARI | 14 | 212.7 | 98.4 | 29.0 | True |
| 4 | Ladd McConkey | WR | LAC | 7 | 193.9 | 64.6 | 37.9 | True |
| 5 | Terry McLaurin | WR | WAS | 7 | 177.3 | 48.0 | 48.3 | False |
| 6 | Parker Washington | WR | JAX | 7 | 158.4 | 29.1 | 63.6 | False |
| 7 | Jayden Daniels | QB | WAS | 7 | 245.1 | 13.5 | 72.7 | True |
| 8 | J.K. Dobbins | RB | DEN | 10 | 120.2 | 3.2 | 87.4 | True |
| 9 | Jaleel McLaughlin | RB | DEN | 10 | 78.2 | -38.8 | 97.8 | False |
| 10 | Jacory Croskey-Merritt | RB | WAS | 7 | 117.0 | 0.0 | 115.2 | True |
| 11 | Zach Charbonnet | RB | SEA | 11 | 95.7 | -21.3 | 133.3 | False |
| 12 | Sam LaPorta | TE | DET | 6 | 147.2 | 32.9 | 114.7 | False |
| 13 | Brandon Aubrey | K | DAL | 14 | 118.6 | 20.1 | 128.2 | True |
| 14 | PIT DST | DST | PIT | 9 | 127.6 | 8.2 | 137.0 | True |
| 15 | Jared Goff | QB | DET | 6 | 244.1 | 12.5 | 101.8 | False |
