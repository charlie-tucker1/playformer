"""PlayFormer data pipeline: nflfastR loading, feature engineering, DriveDataset."""

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import CONFIG, PLAY_TYPE_MAP, SEQ_MAP

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# NFL team abbreviation -> integer index (0 reserved for unknown)
# ---------------------------------------------------------------------------
NFL_TEAMS = [
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE",
    "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
    "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG",
    "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS",
]
# Handle historical abbreviations
TEAM_ALIAS = {
    "STL": "LA", "SD": "LAC", "OAK": "LV",
}
TEAM_TO_IDX = {team: i for i, team in enumerate(NFL_TEAMS)}


def _team_idx(name: str) -> int:
    name = TEAM_ALIAS.get(name, name)
    return TEAM_TO_IDX.get(name, 0)


# ---------------------------------------------------------------------------
# 1. Load nflfastR data
# ---------------------------------------------------------------------------

def load_nflfastr_seasons(seasons: list[int], cache_dir: str = "data/raw") -> pd.DataFrame:
    """Download nflfastR play-by-play CSVs from nflverse GitHub and cache as Parquet."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    frames = []
    for season in seasons:
        parquet_file = cache_path / f"pbp_{season}.parquet"
        if parquet_file.exists():
            df = pd.read_parquet(parquet_file)
        else:
            url = (
                f"https://github.com/nflverse/nflverse-data/releases/download/"
                f"pbp/play_by_play_{season}.parquet"
            )
            print(f"Downloading {season} play-by-play data...")
            df = pd.read_parquet(url)
            df.to_parquet(parquet_file, index=False)
            print(f"  Cached to {parquet_file}")
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 1b. Load participation data (personnel, formation, defenders in box)
# ---------------------------------------------------------------------------

# Formation mapping — vocabulary differs across seasons so we collapse:
# 2016-2022: SHOTGUN, SINGLEBACK, I_FORM, EMPTY, PISTOL, JUMBO, WILDCAT
# 2023-2024: SHOTGUN, UNDER CENTER, PISTOL
FORMATION_MAP = {
    "SHOTGUN": 1, "EMPTY": 1,                                      # spread
    "UNDER CENTER": 2, "SINGLEBACK": 2, "I_FORM": 2, "JUMBO": 2, "WILDCAT": 2,  # under center
    "PISTOL": 3,
}  # 0 = unknown/NaN


def load_participation_seasons(seasons: list[int], cache_dir: str = "data/raw") -> pd.DataFrame:
    """Download nflverse pbp_participation data and cache as Parquet.

    Participation data is only available from 2016+. Older seasons are skipped
    gracefully — the merge in build_datasets produces NaN for those plays,
    which are handled by fillna in engineer_base_features.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    frames = []
    for season in seasons:
        parquet_file = cache_path / f"participation_{season}.parquet"
        if parquet_file.exists():
            df = pd.read_parquet(parquet_file)
        else:
            url = (
                f"https://github.com/nflverse/nflverse-data/releases/download/"
                f"pbp_participation/pbp_participation_{season}.parquet"
            )
            try:
                print(f"Downloading {season} participation data...")
                df = pd.read_parquet(url)
                df.to_parquet(parquet_file, index=False)
                print(f"  Cached to {parquet_file}")
            except Exception:
                print(f"  No participation data for {season}, skipping")
                continue
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _parse_personnel_counts(series: pd.Series) -> pd.DataFrame:
    """Parse offense_personnel strings into RB, TE, WR, FB counts."""
    def _extract(s):
        if pd.isna(s):
            return 1, 1, 3, 0  # default: 11 personnel
        rb = sum(int(m.group(1)) for m in re.finditer(r'(\d+)\s+RB', s))
        te = sum(int(m.group(1)) for m in re.finditer(r'(\d+)\s+TE', s))
        wr = sum(int(m.group(1)) for m in re.finditer(r'(\d+)\s+WR', s))
        fb = sum(int(m.group(1)) for m in re.finditer(r'(\d+)\s+FB', s))
        return rb, te, wr, fb

    parsed = series.apply(_extract)
    return pd.DataFrame(parsed.tolist(), columns=["n_rb", "n_te", "n_wr", "n_fb"], index=series.index)


# ---------------------------------------------------------------------------
# 2. Filter plays
# ---------------------------------------------------------------------------

def filter_plays(df: pd.DataFrame) -> pd.DataFrame:
    """Keep pass/run/punt/field_goal. Remove kneels, spikes, 2pt, preseason."""
    # Only regular season and postseason
    df = df[df["season_type"].isin(["REG", "POST"])].copy()

    # Remove two-point conversions and extra points
    df = df[df["two_point_attempt"] == 0]
    df = df[df["extra_point_attempt"] == 0]

    # Map play types
    df = df[df["play_type"].isin(PLAY_TYPE_MAP.keys())].copy()

    # Remove QB kneels and spikes
    if "qb_kneel" in df.columns:
        df = df[df["qb_kneel"] == 0]
    if "qb_spike" in df.columns:
        df = df[df["qb_spike"] == 0]

    # Add label column
    df["label"] = df["play_type"].map(PLAY_TYPE_MAP)

    # Drop rows with missing critical fields
    critical_cols = ["game_id", "posteam", "drive", "down", "ydstogo",
                     "yardline_100", "play_id", "label"]
    df = df.dropna(subset=critical_cols)

    df = df.sort_values(["game_id", "drive", "play_id"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 3. Base feature engineering
# ---------------------------------------------------------------------------

def engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add categorical indices and normalized continuous features."""
    df = df.copy()

    # --- Categorical indices ---
    df["down_idx"] = (df["down"].astype(int) - 1).clip(0, 3)  # 0-3
    df["team_idx"] = df["posteam"].apply(_team_idx)
    df["formation_idx"] = df["offense_formation"].map(FORMATION_MAP).fillna(0).astype(int)
    df["no_huddle_idx"] = df["no_huddle"].fillna(0).astype(int).clip(0, 1)
    df["qtr_idx"] = (df["qtr"].fillna(1).astype(int) - 1).clip(0, 4)  # 0-4

    # --- Normalized continuous features ---
    df["yards_to_go_norm"] = (df["ydstogo"].clip(0, 30) / 30.0).astype(np.float32)
    df["yard_line_norm"] = (df["yardline_100"].clip(0, 100) / 100.0).astype(np.float32)

    score_diff = df["posteam_score"].fillna(0) - df["defteam_score"].fillna(0)
    df["score_diff_norm"] = (score_diff.clip(-35, 35) / 35.0).astype(np.float32)

    df["half_seconds_norm"] = (df["half_seconds_remaining"].fillna(900) / 1800.0).astype(np.float32)
    df["game_seconds_norm"] = (df["game_seconds_remaining"].fillna(1800) / 3600.0).astype(np.float32)

    df["timeouts_pos_norm"] = (df["posteam_timeouts_remaining"].fillna(3) / 3.0).astype(np.float32)
    df["timeouts_def_norm"] = (df["defteam_timeouts_remaining"].fillna(3) / 3.0).astype(np.float32)

    df["wp"] = df["wp"].fillna(0.5).clip(0, 1).astype(np.float32)
    df["ep_norm"] = (df["ep"].fillna(0).clip(-5, 7) / 7.0).astype(np.float32)

    # Season progress: week / max_week
    df["season_progress"] = (df["week"].fillna(1) / 22.0).clip(0, 1).astype(np.float32)

    # PRE-SNAP: fg_prob (nflfastR pre-play field goal probability, computed from game state)
    df["fg_prob"] = df["fg_prob"].fillna(0).clip(0, 1).astype(np.float32)

    # PRE-SNAP: td_prob (nflfastR pre-play touchdown probability, computed from game state)
    df["td_prob"] = df["td_prob"].fillna(0).clip(0, 1).astype(np.float32)

    # --- Personnel counts (from participation data) ---
    df["n_rb_norm"] = (df["n_rb"].fillna(1) / 3.0).clip(0, 1).astype(np.float32)
    df["n_te_norm"] = (df["n_te"].fillna(1) / 4.0).clip(0, 1).astype(np.float32)
    df["n_wr_norm"] = (df["n_wr"].fillna(3) / 5.0).clip(0, 1).astype(np.float32)

    # --- Defenders in the box (pre-snap charted count) ---
    df["defenders_in_box_norm"] = (df["defenders_in_box"].fillna(6) / 11.0).clip(0, 1).astype(np.float32)

    # --- Weather ---
    df["temp_norm"] = ((df["temp"].fillna(65) - 32) / 68.0).clip(0, 1).astype(np.float32)
    df["wind_norm"] = (df["wind"].fillna(0) / 30.0).clip(0, 1).astype(np.float32)

    # PRE-SNAP: goal_to_go (binary — at the goal line, no punts, FG spikes)
    df["goal_to_go"] = df["goal_to_go"].fillna(0).astype(np.float32)

    # Missing indicator: participation data (personnel/formation/DIB) only available 2016+
    df["has_participation"] = df["offense_personnel"].notna().astype(np.float32)

    return df


# ---------------------------------------------------------------------------
# 4. Sequential features (vectorized)
# ---------------------------------------------------------------------------

def compute_sequential_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add sequential features using groupby + shift (all causal)."""
    df = df.sort_values(["game_id", "drive", "play_id"]).copy()
    g = df.groupby(["game_id", "posteam", "drive"], observed=True)

    # Previous play type (mapped to SEQ_MAP indices)
    df["prev_play_type"] = (
        g["play_type"].shift(1).map(SEQ_MAP).fillna(0).astype(int)
    )

    # Previous yards gained (normalized)
    df["prev_yards_norm"] = (
        (g["yards_gained"].shift(1).fillna(0) / 10.0).clip(-2, 2).astype(np.float32)
    )

    # Previous play success (EPA > 0)
    df["prev_success"] = (
        (g["epa"].shift(1).fillna(0) > 0).astype(np.float32)
    )

    # Play number within drive (normalized)
    df["play_num_norm"] = (g.cumcount() / 19.0).clip(0, 1).astype(np.float32)

    # Drive pass ratio (expanding mean up to but not including current play)
    is_pass = (df["play_type"] == "pass").astype(float)
    df["_is_pass"] = is_pass
    shifted_expanding_sum = g["_is_pass"].transform(
        lambda x: x.shift(1).expanding().sum()
    )
    shifted_expanding_count = g["_is_pass"].transform(
        lambda x: x.shift(1).expanding().count()
    )
    df["drive_pass_ratio"] = (
        (shifted_expanding_sum / shifted_expanding_count.replace(0, 1))
        .fillna(0.5).astype(np.float32)
    )

    # Cumulative drive yards (up to but not including current play)
    df["cum_drive_yards_norm"] = (
        (g["yards_gained"].transform(lambda x: x.shift(1).expanding().sum()).fillna(0) / 100.0)
        .clip(-1, 1).astype(np.float32)
    )

    df.drop(columns=["_is_pass"], inplace=True)
    return df


# ---------------------------------------------------------------------------
# 5. Temporal split
# ---------------------------------------------------------------------------

def temporal_split(df: pd.DataFrame, config: dict) -> tuple:
    """Split data by season — no game overlap between splits."""
    train_df = df[df["season"].isin(config["train_seasons"])].copy()
    val_df = df[df["season"] == config["val_season"]].copy()
    test_df = df[df["season"] == config["test_season"]].copy()
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# 6. DriveDataset
# ---------------------------------------------------------------------------

# Columns that compose the feature vectors
CAT_COLS = ["down_idx", "team_idx", "prev_play_type", "formation_idx", "no_huddle_idx", "qtr_idx"]
NUM_COLS = [
    "yards_to_go_norm", "yard_line_norm", "score_diff_norm",
    "half_seconds_norm", "game_seconds_norm",
    "timeouts_pos_norm", "timeouts_def_norm",
    "wp", "ep_norm", "season_progress",
    "prev_yards_norm", "prev_success", "play_num_norm",
    "drive_pass_ratio", "cum_drive_yards_norm",
    "fg_prob", "td_prob",
    "n_rb_norm", "n_te_norm", "n_wr_norm",
    "defenders_in_box_norm",
    "temp_norm", "wind_norm",
    "goal_to_go", "has_participation",
]
assert len(NUM_COLS) == 25, f"Expected 25 numerical features, got {len(NUM_COLS)}"


class DriveDataset(Dataset):
    """Groups plays by drive, pads/truncates to max_seq_len.

    All features are pre-tensorized at construction time so the dataset
    holds a few compact numpy arrays (~175 MB for 80K drives) instead of
    tens of thousands of pandas DataFrames (~3-5 GB).
    """

    def __init__(self, df: pd.DataFrame, max_seq_len: int, min_drive_len: int = 2):
        self.max_seq_len = max_seq_len
        T = max_seq_len

        # Group by drive and collect valid drives
        grouped = df.groupby(["game_id", "posteam", "drive"], observed=True)
        drives = []
        for _, drive_df in grouped:
            if len(drive_df) < min_drive_len:
                continue
            drives.append(drive_df.sort_values("play_id"))

        N = len(drives)

        # Pre-allocate arrays
        self.cat_feats = np.zeros((N, T, len(CAT_COLS)), dtype=np.int64)
        self.num_feats = np.zeros((N, T, len(NUM_COLS)), dtype=np.float32)
        self.labels = np.full((N, T), -100, dtype=np.int64)
        self.padding_masks = np.ones((N, T), dtype=bool)
        self.seq_lens = np.zeros(N, dtype=np.int32)

        # Fill from DataFrames, then discard them
        for i, drive_df in enumerate(drives):
            seq_len = min(len(drive_df), T)
            drive_df = drive_df.iloc[:T]
            self.cat_feats[i, :seq_len] = drive_df[CAT_COLS].values
            self.num_feats[i, :seq_len] = drive_df[NUM_COLS].values
            self.labels[i, :seq_len] = drive_df["label"].values
            self.padding_masks[i, :seq_len] = False
            self.seq_lens[i] = seq_len

    def __len__(self):
        return len(self.seq_lens)

    def __getitem__(self, idx):
        return {
            "cat_feats": torch.from_numpy(self.cat_feats[idx]),
            "num_feats": torch.from_numpy(self.num_feats[idx]),
            "labels": torch.from_numpy(self.labels[idx]),
            "padding_mask": torch.from_numpy(self.padding_masks[idx]),
            "seq_len": int(self.seq_lens[idx]),
        }


# ---------------------------------------------------------------------------
# 7. Full pipeline entry point
# ---------------------------------------------------------------------------

def build_datasets(config: dict = CONFIG) -> tuple:
    """Full pipeline: load -> filter -> merge participation -> engineer -> split -> datasets."""
    all_seasons = config["train_seasons"] + [config["val_season"], config["test_season"]]
    print(f"Loading {len(all_seasons)} seasons: {all_seasons[0]}-{all_seasons[-1]}")

    df = load_nflfastr_seasons(all_seasons, config["data_cache_dir"])
    print(f"  Raw plays: {len(df):,}")

    df = filter_plays(df)
    print(f"  After filtering: {len(df):,}")

    # Merge participation data (personnel, formation, defenders in box)
    part_df = load_participation_seasons(all_seasons, config["data_cache_dir"])
    part_cols = ["nflverse_game_id", "play_id", "offense_personnel",
                 "offense_formation", "defenders_in_box"]
    df = df.merge(
        part_df[part_cols],
        left_on=["game_id", "play_id"],
        right_on=["nflverse_game_id", "play_id"],
        how="left",
    )
    df.drop(columns=["nflverse_game_id"], inplace=True)

    # Parse personnel string into counts
    personnel = _parse_personnel_counts(df["offense_personnel"])
    df[["n_rb", "n_te", "n_wr", "n_fb"]] = personnel.values
    print(f"  Participation merge: {df['offense_personnel'].notna().sum():,}/{len(df):,} matched")

    df = engineer_base_features(df)
    df = compute_sequential_features(df)

    # Replace any remaining NaN in feature columns with 0
    for col in NUM_COLS:
        df[col] = df[col].fillna(0).astype(np.float32)
    for col in CAT_COLS:
        df[col] = df[col].fillna(0).astype(np.int64)

    train_df, val_df, test_df = temporal_split(df, config)
    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")

    # Class distribution
    for name, split in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        dist = split["label"].value_counts(normalize=True).sort_index()
        dist_str = " | ".join(f"{PLAY_TYPE_MAP}={v:.1%}" for PLAY_TYPE_MAP, v in dist.items())
        print(f"  {name} dist: {dist_str}")

    max_sl = config["max_seq_len"]
    min_dl = config["min_drive_len"]

    train_ds = DriveDataset(train_df, max_sl, min_dl)
    val_ds = DriveDataset(val_df, max_sl, min_dl)
    test_ds = DriveDataset(test_df, max_sl, min_dl)
    print(f"  Drives — Train: {len(train_ds):,}  Val: {len(val_ds):,}  Test: {len(test_ds):,}")

    return train_ds, val_ds, test_ds, train_df, val_df, test_df


if __name__ == "__main__":
    train_ds, val_ds, test_ds, *_ = build_datasets()
    sample = train_ds[0]
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"  {k}: {v}")
