#all my data extracting, cleaning etc code
import os
import pandas as pd
from src import config

COLUMNS = ["slice_file_name", "fsID", "start", "end", "salience", "fold", "classID", "class"]

def csv_path():
    return os.path.join(config.DATA, "UrbanSound8K.csv")

def wav_path(fold, slice_file_name):
    return os.path.join(config.DATA, f"fold{fold}", slice_file_name)

def load_metadata(check_files=True):
    df = pd.read_csv(csv_path())
    assert df.shape == (config.N_CLIPS, len(COLUMNS)), df.shape
    assert list(df.columns) == COLUMNS, list(df.columns)
    assert not df.isna().any().any(), "missing values in the table"
    assert sorted(df["fold"].unique()) == list(range(1, config.N_FOLDS + 1)), "folds"
    names = df.groupby("classID")["class"].first().sort_index().tolist()
    assert names == config.CLASS_NAMES, names
    if check_files:
        missing = [name for fold, name in zip(df["fold"], df["slice_file_name"])
                   if not os.path.exists(wav_path(fold, name))]
        assert not missing, (len(missing), missing[:3])
    return df
