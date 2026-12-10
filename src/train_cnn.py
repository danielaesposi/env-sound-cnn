from pathlib import Path
import json
import shutil
from importlib.metadata import version
import numpy as np
import pandas as pd
import keras
import platform
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from src import config, cnn_arch, folds, tables


F_TYPE = "logmel"
RECORD_PATH = Path(config.MODELS, f"{F_TYPE}_cnn_run.json")

def get_val_fold(test_fold):
    return test_fold % config.N_FOLDS + 1

def fold_file_path(test_fold, ending):
    return Path(config.MODELS, f"{F_TYPE}_cnn_fold{test_fold:02d}{ending}")

def check_settings():
    settings = {
        "input_shape": list(config.INPUT_SHAPE),
        "filters": list(config.FILTERS),
        "kernel": config.KERNEL,
        "pool": config.POOL,
        "dropout": config.DROPOUT,
        "learning_rate": config.LEARNING_RATE,
        "batch_size": config.BATCH_SIZE,
        "max_epochs": config.MAX_EPOCHS,
        "patience": config.PATIENCE,
        "seed": config.SEED,
    }

    if RECORD_PATH.exists():
        old_settings = json.loads(RECORD_PATH.read_text())["settings"]
        assert old_settings == settings, "settings changed"
        return

    versions = {"keras": version("keras"), "numpy": np.__version__, "pandas": pd.__version__, "tensorflow": version("tensorflow"), "python": platform.python_version()}
    record = {"settings": settings, "versions": versions}
    RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECORD_PATH.write_text(json.dumps(record, indent=2))

def scale_spectrograms(X_train, X_val, X_test):
    mean = X_train.mean()
    std = X_train.std()

    for part in (X_train, X_val, X_test):
        part -= mean
        part /= std

    return mean, std

def train_new_cnn(X_train, y_train, X_val, y_val):
    model = cnn_arch.build_cnn()
    model.compile(
        optimizer=Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=config.PATIENCE,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=config.BATCH_SIZE,
        epochs=config.MAX_EPOCHS,
        shuffle=True,
        callbacks=[early_stop],
        verbose=1,
    )

    return model, history


def save_model_files(model, history, mean, std, test_fold):
    Path(config.MODELS).mkdir(parents=True, exist_ok=True)
    model.save(fold_file_path(test_fold, ".keras"))
    np.savez(fold_file_path(test_fold, "_scaler.npz"), mean=mean, std=std)

    history_table = pd.DataFrame(history.history)
    history_table.index += 1
    history_table.to_csv(fold_file_path(test_fold, "_history.csv"), index_label="epoch")


def train_fold(X, table, test_fold):
    keras.backend.clear_session()
    keras.utils.set_random_seed(config.SEED)

    test_mask = (table["fold"] == test_fold).to_numpy()
    val_mask = (table["fold"] == get_val_fold(test_fold)).to_numpy()
    train_mask = ~test_mask & ~val_mask

    X_train = X[train_mask][..., np.newaxis]
    X_val = X[val_mask][..., np.newaxis]
    X_test = X[test_mask][..., np.newaxis]

    y_train = table.loc[train_mask, "true"].to_numpy()
    y_val = table.loc[val_mask, "true"].to_numpy()

    assert set(y_train) == set(range(len(config.CLASS_NAMES))), f"fold {test_fold} is missing a class"

    mean, std = scale_spectrograms(X_train, X_val, X_test)
    model, history = train_new_cnn(X_train, y_train, X_val, y_val)

    y_pred = model.predict(X_test, verbose=0).argmax(axis=1)

    save_model_files(model, history, mean, std, test_fold)
    return test_mask, y_pred


def train_all_folds():
    X, table = folds.load_all_folds(F_TYPE)
    folds.leakage_check(table)
    check_settings()

    table["pred"] = -1

    for test_fold in range(1, config.N_FOLDS + 1):
        path = fold_file_path(test_fold, "_preds.csv")

        if path.exists():
            print(f"fold {test_fold} skipped already done")
            saved = pd.read_csv(path, index_col=0)
            table.loc[saved.index, "pred"] = saved["pred"].to_numpy()
            continue

        print(f"\nfold {test_fold}- validating on fold {get_val_fold(test_fold)}")
        test_mask, y_pred = train_fold(X, table, test_fold)
        table.loc[test_mask, "pred"] = y_pred
        Path(config.MODELS).mkdir(parents=True, exist_ok=True)
        table.loc[test_mask].to_csv(path)

    assert (table["pred"] >= 0).all(), "some clips missing predictions"
    report = tables.fold_report(table)
    fold_acc = np.asarray(report["accuracy"], dtype=float)
    print(f"\naccuracy mean: {fold_acc.mean():.4f}, std: {fold_acc.std(ddof=1):.4f}")
    print("overall accuracy:", (table["pred"] == table["true"]).mean())

    return table, report


def copy_predictions_to_results():
    out_dir = Path(config.RESULTS, "logmel_cnn")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(1, config.N_FOLDS + 1):
        current = fold_file_path(fold, "_preds.csv")
        if not current.exists():
            continue
        new = out_dir / f"fold_{fold:02d}_predictions.csv"
        shutil.copy2(current, new)
        print(f"{current} -> {new}")