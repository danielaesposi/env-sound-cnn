from pathlib import Path
import pandas as pd
from src import config

def save_table(report, name):
    Path(config.TABLES).mkdir(parents=True, exist_ok=True)
    save_file = Path(config.TABLES, name)
    report.to_csv(save_file)
    print (f"{name} table saved")

def leakage_check (table):
    #checks that no clip is used with the same classid in more than one fold
    folds_per_pair = table.groupby(["fsID", "true"])["fold"].nunique()
    assert folds_per_pair.max() == 1, f"{(folds_per_pair > 1).sum()}"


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

def save_fold_report(table, f_type, m_type):
    report = fold_report(table)
    print(report)
    save_table(report, f"{f_type}_{m_type}_fold_accuracy.csv")
    return report