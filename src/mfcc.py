import os
from pathlib import Path
import pandas as pd
import numpy as np
import librosa
from src import config, data
from tqdm.auto import tqdm

def fold_paths(fold_num):
    if fold_num < 10:
        stem = f"fold_0{fold_num}"
    else:
        stem = f"fold_{fold_num}"
    return (
        Path(config.FEATURES, f"{stem}_logmel.npy"),
        Path(config.FEATURES, f"{stem}_m.csv"),
        Path(config.FEATURES, f"{stem}_mfcc.npy")
    )

def to_mfcc(X):
    assert X.shape[1:] == (config.N_MELS, config.N_FRAMES), X.shape
    M = librosa.feature.mfcc(S=X, n_mfcc=config.N_MFCC)
    assert M.shape == (X.shape[0], config.N_MFCC, config.N_FRAMES), M.shape
    return M

def summarize(M):
    #mean, standard deviation over time
    mean_f = M.mean(axis=2)
    std_f = M.std(axis=2)
    feats = np.concatenate([mean_f, std_f], axis=1).astype(np.float32)
    assert feats.shape == (M.shape[0], 2*config.N_MFCC), feats.shape
    assert np.isfinite(feats).all()
    return feats

def mfcc_stats(X):
    return summarize(to_mfcc(X))

def mfcc_done(fold_num):
    return fold_paths(fold_num)[2].exists()

def mfcc_fold(fold_num):
    if mfcc_done(fold_num):
        print(f"fold {fold_num} already done, skipping")
        return
    paths = fold_paths(fold_num)
    logmel_path, mfcc_path = paths[0], paths[2]

    X = np.load(logmel_path)
    feats = mfcc_stats(X)
    Path(config.FEATURES).mkdir(parents=True, exist_ok=True)
    np.save(mfcc_path, feats)
    print(f"fold {fold_num}: saved {feats.shape}")

def mfcc_all_folds():
    for fold_num in range(1, config.N_FOLDS + 1):
        mfcc_fold(fold_num)

def check_mfcc_fold(fold_num, meta_df):
    logmel_path, meta_path, mfcc_path = fold_paths(fold_num)
    feats = np.load(mfcc_path)
    saved = pd.read_csv(meta_path)

    n = (meta_df["fold"] == fold_num).sum()

    #checking everything

    assert feats.shape == (n, 2 * config.N_MFCC), f"fold {fold_num}: incorrect shape {feats.shape}"
    assert len(saved) == n, f"fold {fold_num}: meta should have {n} rows, but has {len(saved)} rows"
    assert feats.dtype == np.float32, f"fold {fold_num}: dtype {feats.dtype}"
    assert np.isfinite(feats).all(), f"fold {fold_num}: invalid"


    return {
        "fold": fold_num,
        "n_clips": n,
        "shape": str(feats.shape),
        "min": round(float(feats.min()), 2),
        "max": round(float(feats.max()), 2),
        "mean": round(float(feats.mean()), 2)
    }

def check_all_mfcc_folds(meta_df):
    results = [check_mfcc_fold(f,meta_df) for f in range(1, config.N_FOLDS + 1)]
    report = pd.DataFrame(results).set_index("fold")
    total = report["n_clips"].sum()
    assert total == config.N_CLIPS, f"total {total} != {config.N_CLIPS}"
    return report


