from pathlib import Path
import pandas as pd
import numpy as np
from src import config
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC



def fold_m_paths(fold_num):
    if fold_num < 10:
        stem = f"fold_0{fold_num}"
    else:
        stem = f"fold_{fold_num}"
    return (
        Path(config.FEATURES, f"{stem}_m.csv"),
        Path(config.FEATURES, f"{stem}_mfcc.npy")
    )

def load_all_folds():
    all_features = []
    all_tables = []

    for fold_num in range(1, config.N_FOLDS + 1):
        meta_path, mfcc_path = fold_m_paths(fold_num)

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

    assert X.shape == (config.N_CLIPS, 2 * config.N_MFCC), f"X: incorrect shape {X.shape}"
    assert len(table) == len(X), f"table {len(table)} != X {len(X)}"

    return X, table


def leakage_check (table):
    #checks that no clip is used with the same classid in more than one fold
    folds_per_pair = table.groupby(["fsID", "true"])["fold"].nunique()
    assert folds_per_pair.max() == 1, f"{(folds_per_pair > 1).sum()}"

def save_table(report, name):
    Path(config.TABLES).mkdir(parents=True, exist_ok=True)
    save_file = Path(config.TABLES, name)
    report.to_csv(save_file)
    print (f"{name} table saved")

def leakage_counts(table):
    rows = []

    for fold_num in sorted(table["fold"].unique()):
        in_fold = table["fold"] == fold_num
        other_ids = set(table.loc[~in_fold, "fsID"])
        n_leaked = table.loc[in_fold, "fsID"].isin(other_ids).sum()

        rows.append({
            "fold": fold_num,
            "n_clips": in_fold.sum(),
            "n_leaked": n_leaked
            })
        
    return pd.DataFrame(rows).set_index("fold")

def leakage_report(table):
    report = leakage_counts(table)
    print(report)
    print(f"total leaked: {report['n_leaked'].sum()}")
    save_table(report, "fold_leakage.csv")
    return report

def fold_report(table):
    rows = []

    for fold_num in sorted(table["fold"].unique()):
        this_fold = table[table["fold"]== fold_num]
        n_clips = len(this_fold)
        n_correct = (this_fold["pred"] == this_fold["true"]).sum()
        accuracy = (n_correct/n_clips)
        
        rows.append({
            "fold": fold_num,
            "n_clips": n_clips,
            "accuracy": accuracy
            })
    return pd.DataFrame(rows).set_index("fold")

def save_fold_report(table):
    report = fold_report(table)
    print(report)
    save_table(report, "mfcc_svm_fold_accuracy.csv")
    return report



def run_svm():
    X, table = load_all_folds()
    leakage_check(table)

    scaler = StandardScaler()
    classifier = SVC(kernel="rbf", C= 1.0, gamma="scale") #I used the defaults in sklearn's docummentation
    model = make_pipeline(scaler,classifier)
    splitter = LeaveOneGroupOut()
    
    guesses = cross_val_predict(
        model,
        X,
        table["true"],
        groups=table["fold"],
        cv=splitter,
        n_jobs=-1,
    )
    table["pred"]= guesses
    
    out_dir = Path(config.RESULTS, "mfcc_svm")
    out_dir.mkdir(parents=True,exist_ok=True)
    for fold_num in sorted(table["fold"].unique()):
        this_fold = table[table["fold"] == fold_num]
        save_file = Path(out_dir, f"fold_{fold_num:02d}_predictions.csv")
        this_fold.to_csv(save_file, index=False)

    save_fold_report(table)
    return table

