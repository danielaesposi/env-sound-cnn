from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from src import config

TIDY = Path(config.TABLES)


def save_table(table, name, index=True):
    TIDY.mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(TIDY, name), index=index)
    print (f"{name} table saved")
    return table


def shared_recording_counts(table):
    rows = []

    for fold_num in sorted(table["fold"].unique()):
        in_fold = table["fold"] == fold_num
        other_ids = set(table.loc[~in_fold, "fsID"])
        n_shared = table.loc[in_fold, "fsID"].isin(other_ids).sum()

        rows.append({"fold": fold_num, "n_clips": in_fold.sum(), "n_shared": n_shared})

    return pd.DataFrame(rows).set_index("fold")


def metadata_tables(df):
    per_class = df.groupby(["classID", "class"]).size().reset_index(name="clips")
    save_table(per_class, "clips_per_class_count.csv", index=False)
    per_fold = df["fold"].value_counts().sort_index()
    save_table(per_fold.rename("clips"), "clips_per_fold_count.csv")

    folds_per_rec = df.groupby("fsID")["fold"].nunique()
    bad_ids = folds_per_rec[folds_per_rec > 1].index
    bad = df[df["fsID"].isin(bad_ids)]
    print("recordings in more than one fold:", len(bad_ids), "of", df["fsID"].nunique())
    print("clips involved:", len(bad), "of", len(df))
    save_table(bad.sort_values(["fsID", "fold"]), "shared_recordings_per_clip.csv", index=False)

    m = bad.merge(bad, on="fsID", suffixes=("_a", "_b"))
    m = m[m["fold_a"] < m["fold_b"]].copy()
    m["overlap_s"] = m[["end_a", "end_b"]].min(axis=1) - m[["start_a", "start_b"]].max(axis=1)
    over = m[m["overlap_s"] > 0]
    print("clip pairs sharing seconds of audio:", len(over))
    save_table(over, "shared_recordings_per_pair_overlap.csv", index=False)

    save_table(pd.crosstab(df["fold"], df["class"]), "clips_per_fold_class_count.csv")
    save_table(pd.crosstab(df["fold"], df["class"], margins=True, margins_name="Totals"),
         "clips_per_fold_class_count_totals.csv")

    shared = shared_recording_counts(df)
    print(shared)
    print(f"total clips from shared recordings: {shared['n_shared'].sum()}")
    save_table(shared, "shared_recordings_per_fold_count.csv")

    full = df[(df["salience"] == 1) & (df["end"] - df["start"] >= 3.99)]
    picks = full.groupby("classID").first().reset_index()
    assert len(picks) == 10, "expected one example clip per class"
    save_table(picks, "clips_per_class_example.csv", index=False)

    d = df.copy()
    d["duration"] = d["end"] - d["start"]
    d["full"] = d["duration"] >= 3.99
    d["fg"] = d["salience"] == 1
    summary = d.groupby("class").agg(
        clips=("slice_file_name", "size"),
        full_4s=("full", "sum"),
        foreground=("fg", "sum"),
        median_s=("duration", "median"),
    )
    summary["both"] = d[d["full"] & d["fg"]].groupby("class").size()
    summary = summary.fillna(0).astype({"both": int})
    save_table(summary, "clips_per_class_length_salience.csv")


def fold_report(table):
    rows = []

    for fold_num in sorted(table["fold"].unique()):
        this_fold = table[table["fold"]== fold_num]
        n_clips = len(this_fold)
        n_correct = (this_fold["pred"] == this_fold["true"]).sum()
        accuracy = (n_correct/n_clips)

        rows.append({"fold": fold_num, "n_clips": n_clips, "accuracy": accuracy})
    return pd.DataFrame(rows).set_index("fold")


def svm_fold_file(k):
    return Path(config.RESULTS, "mfcc_svm", f"fold_{k:02d}_predictions.csv")

def cnn_fold_file(k):
    copy = Path(config.RESULTS, "logmel_cnn", f"fold_{k:02d}_predictions.csv")
    if copy.exists():
        return copy
    return Path(config.MODELS, f"logmel_cnn_fold{k:02d}_preds.csv")


def read_folds(path_for_fold):
    frames = []
    for k in range(1, config.N_FOLDS + 1):
        path = path_for_fold(k)
        if not path.exists():
            raise FileNotFoundError(f"saved predictions missing: {path}")
        frames.append(pd.read_csv(path, usecols=["fold", "slice_file_name", "true", "pred"]))
    return pd.concat(frames, ignore_index=True)


def prediction_tables():
    svm = read_folds(svm_fold_file)
    cnn = read_folds(cnn_fold_file)

    save_table(fold_report(svm), "svm_per_fold_accuracy.csv")
    save_table(fold_report(cnn), "cnn_per_fold_accuracy.csv")

    save_table(svm, "svm_per_clip_predictions.csv", index=False)
    save_table(cnn, "cnn_per_clip_predictions.csv", index=False)

    svm_f = svm.rename(columns={'true':'svm_true', 'pred':'svm_pred'})
    cnn_f = cnn.rename(columns={"true": "cnn_true", "pred": "cnn_pred"})
    both = svm_f.merge(cnn_f, on=["slice_file_name", "fold"], validate="one_to_one")
    save_table(both, "svm_cnn_per_clip_predictions_both_labels.csv", index=False)

    svm_f2 = svm.rename(columns={"pred": "svm_pred"})
    cnn_f2 = cnn.rename(columns={'pred':'cnn_pred'}).drop(columns="true")
    clean = svm_f2.merge(cnn_f2, on=["slice_file_name", "fold"], validate="one_to_one")
    save_table(clean, "svm_cnn_per_clip_predictions.csv", index=False)

    wrong = pd.DataFrame({
        "clip_count": clean.groupby("true").size(),
        "svm_wrong": (clean["svm_pred"] != clean["true"]).groupby(clean["true"]).sum(),
        "cnn_wrong": (clean["cnn_pred"] != clean["true"]).groupby(clean["true"]).sum(),
    })
    wrong.index = config.CLASS_NAMES
    wrong.loc["TOTAL"] = wrong.sum()
    wrong.index.name = "class"
    print(wrong)
    save_table(wrong, "svm_cnn_per_class_wrong_count.csv")

    error = pd.DataFrame({
        'svm_error_pct':wrong["svm_wrong"] / wrong["clip_count"] * 100,
        "cnn_error_pct": wrong["cnn_wrong"] / wrong["clip_count"] * 100,
    })
    error.index.name = "class"
    print(error)
    save_table(error, "svm_cnn_per_class_error_rate.csv")

    scores = pd.DataFrame(index=config.CLASS_NAMES)
    for model in ("svm", "cnn"):
        result = precision_recall_fscore_support(clean["true"], clean[f"{model}_pred"])
        for name, values in zip(("precision", "recall", "f1"), result):
            scores[f"{model}_{name}_pct"] = values * 100
    scores.loc["MACRO AVERAGE"] = scores.mean()
    scores.index.name = "class"
    print(scores.round(1))
    save_table(scores.round(1), "svm_cnn_per_class_scores.csv")


def clean_accuracy(df):
    folds_per_rec = df.groupby("fsID")["fold"].nunique()
    shared = set(df.loc[df["fsID"].isin(folds_per_rec[folds_per_rec > 1].index), "slice_file_name"])
    table = pd.DataFrame(index=sorted(df["fold"].unique()))
    table.index.name = "fold"
    table["n_clips"] = df.groupby("fold").size()
    table["n_clean"] = df[~df["slice_file_name"].isin(shared)].groupby("fold").size()
    for model, path_for_fold in (("svm", svm_fold_file), ("cnn", cnn_fold_file)):
        preds = read_folds(path_for_fold)
        preds["correct"] = preds["pred"] == preds["true"]
        preds["clean"] = ~preds["slice_file_name"].isin(shared)
        table[f"{model}_accuracy"] = preds.groupby("fold")["correct"].mean()
        table[f"{model}_clean_accuracy"] = preds[preds["clean"]].groupby("fold")["correct"].mean()
    print(table)
    save_table(table, "clean_fold_accuracy.csv")
    return table
