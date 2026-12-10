from pathlib import Path
from src import config, folds
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC



def run_svm():
    X, table = folds.load_all_folds("mfcc")
    folds.leakage_check(table)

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

    return table

