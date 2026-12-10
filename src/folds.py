from pathlib import Path
import pandas as pd
import numpy as np
from src import config

def fold_paths(fold_num, f_type):
    if fold_num < 10:
        stem = f"fold_0{fold_num}"
    else:
        stem = f"fold_{fold_num}"
    return (
        Path(config.FEATURES, f"{stem}_m.csv"),
        Path(config.FEATURES, f"{stem}_{f_type}.npy")
    )

def load_all_folds(f_type):
    all_features = []
    all_tables = []

    for fold_num in range(1, config.N_FOLDS + 1):
        meta_path, mfcc_path = fold_paths(fold_num, f_type)

        metadata = pd.read_csv(meta_path)
        features = np.load(mfcc_path)
        assert len(features) == len(metadata), f"fold {fold_num}: {len(features)} features != {len(metadata)} metadata"
        labels_table = pd.DataFrame({
            "fold": fold_num,
            "slice_file_name": metadata["slice_file_name"],
            "fsID": metadata["fsID"],
            "true": metadata["classID"]
        })
        all_features.append(features)
        all_tables.append(labels_table)

    X = np.concatenate(all_features)
    table = pd.concat(all_tables, ignore_index=True)

    assert len(table) == len(X), f"table {len(table)} != X {len(X)}"
    assert len(X) == config.N_CLIPS, f"X: has {len(X)} instead of {config.N_CLIPS}"

    return X, table

def leakage_check (table):
    #checks that no recording is used with the same classid in more than one fold
    folds_per_pair = table.groupby(["fsID", "true"])["fold"].nunique()
    assert folds_per_pair.max() == 1, f"{(folds_per_pair > 1).sum()}"
