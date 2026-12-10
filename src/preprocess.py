#all the functions for preprocesing the audio
import os
from pathlib import Path
import pandas as pd
import numpy as np
import librosa
from src import config, data
from tqdm.auto import tqdm

def load_clip(path):
    y,x=librosa.load(path, sr=config.SR, mono=True)
    return librosa.util.fix_length(y,size=config.CLIP_SAMPLES)

def mel_power (y):
    return librosa.feature.melspectrogram(y=y, sr=config.SR,n_fft=config.N_FFT,hop_length=config.HOP,n_mels=config.N_MELS)
def to_log_mel(S):
    S_dB = librosa.power_to_db(S,ref=np.max)
    assert S_dB.shape == (config.N_MELS, config.N_FRAMES), S_dB.shape 
    return S_dB
def log_mel(path):
    return to_log_mel(mel_power(load_clip(path)))

def fold_paths(fold_num):
    if fold_num < 10:
        stem = f"fold_0{fold_num}"
    else:
        stem = f"fold_{fold_num}"
    return (
        Path(config.FEATURES, f"{stem}_logmel.npy"),
        Path(config.FEATURES, f"{stem}_m.csv")
    )
def fold_done(fold_num):
    return all(p.exists() for p in fold_paths(fold_num))

def preprocess_fold(fold_num, meta_df):
    if fold_done(fold_num):
        print(f"fold {fold_num} skipped, already done")
        return
    logmel_path, meta_path = fold_paths(fold_num)

    in_fold = meta_df["fold"] == fold_num
    rows = meta_df[in_fold].reset_index(drop=True)

    shape= (len(rows), config.N_MELS, config.N_FRAMES)
    clips = np.zeros(shape, dtype=np.float32)

    paths = [data.wav_path(fold_num, n) for n in rows ["slice_file_name"]]

    for i, path in enumerate(tqdm(paths, desc=f"fold {fold_num}")):
        clips[i] = log_mel(path)

    Path(config.FEATURES).mkdir(parents=True, exist_ok=True)
    np.save(logmel_path, clips)
    rows.to_csv(meta_path, index=False)
    print(f"fold {fold_num}: saved {clips.shape}")

def preprocess_all_folds(meta_df):
    for fold_num in range(1, config.N_FOLDS + 1):
        preprocess_fold(fold_num, meta_df)

def check_fold(fold_num, meta_df):
    logmel_path, meta_path = fold_paths(fold_num)
    clips = np.load(logmel_path)
    saved = pd.read_csv(meta_path)

    expected = meta_df[meta_df["fold"] == fold_num].reset_index(drop=True)
    n = len(expected)

    assert clips.shape == (n, config.N_MELS, config.N_FRAMES), f"fold {fold_num}: incorrect shape {clips.shape}"
    assert saved["slice_file_name"].equals(expected["slice_file_name"]), f"fold {fold_num}: incorrect names"
    assert np.isfinite(clips).all(), f"fold {fold_num}: invalid"
    assert clips.min() >= -80.0, f"fold {fold_num}: min {clips.min()}"
    assert clips.max() <= 0.0, f"fold {fold_num}: max {clips.max()}"

    return {
        "fold": fold_num,
        "n_clips": n,
        "shape": str(clips.shape),
        "min_db": round(float(clips.min()), 2),
        "max_db": round(float(clips.max()), 2),
        "mean_db": round(float(clips.mean()), 2),
    }

def check_all_folds(meta_df):
    results = []
    for fold_num in range (1, config.N_FOLDS + 1):
        results.append(check_fold(fold_num, meta_df))

    report = pd.DataFrame(results).set_index("fold")
    total = report["n_clips"].sum()
    assert total == config.N_CLIPS, f"total {total} != {config.N_CLIPS}"
    return report