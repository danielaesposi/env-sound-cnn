from pathlib import Path
import pandas as pd
import numpy as np
import librosa
import matplotlib.pyplot as plt
from src import config, data
from tqdm.auto import tqdm
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def save_figure(figure, name):
    Path(config.FIGURES).mkdir(parents=True, exist_ok=True)
    save_file = Path(config.FIGURES, name)
    figure.savefig(save_file, dpi=300)
    print (f"{name} figure saved")

def make_conf_matrix (df, fold_num, m_type, cm_norm):
    if cm_norm:
        is_normalize, v_format, file_sur, im_kw, cm_title = "true", ".0%", "_norm", {"vmin": 0, "vmax": 1}, " Normalised"
    else:
        is_normalize, v_format, file_sur, im_kw, cm_title = None, "d", "", None, ""
    y_test = df["true"]
    y_pred = df["pred"]
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        labels=range(10),
        display_labels=config.CLASS_NAMES,
        xticks_rotation=90,
        cmap=config.CMAP,
        normalize=is_normalize,
        values_format=v_format,
        im_kw=im_kw,
        ax=ax
    )
    ax.set_title(f"Fold {fold_num}{cm_title}")
    fig.tight_layout()
    save_figure(fig, f"{m_type}_fold_{fold_num:02d}_confusion_matrix{file_sur}.png")
    plt.show()

def all_pred_conf_matrix(df, m_type, cm_norm):
    if cm_norm:
        is_normalize, v_format, file_sur, im_kw, cm_title = "true", ".0%", "_norm", {"vmin": 0, "vmax": 1}, " Normalised"
    else:
        is_normalize, v_format, file_sur, im_kw, cm_title = None, "d", "", None, ""
    y_test = df["true"]
    y_pred = df["pred"]
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        labels=range(10),
        display_labels=config.CLASS_NAMES,
        xticks_rotation=90,
        cmap=config.CMAP,
        normalize=is_normalize,
        values_format=v_format,
        im_kw=im_kw,
        ax=ax
    )
    ax.set_title(f"All Predictions{cm_title}")
    fig.tight_layout()
    save_figure(fig, f"{m_type}_all_predictions_confusion_matrix{file_sur}.png")
    plt.show()

def make_all_conf_matrix (f_type, m_type, cm_norm):
    frames = []
    for fold_num in range(1,11):
        predictions_path = Path(config.RESULTS, f"{f_type}_{m_type}", f"fold_{fold_num:02d}_predictions.csv")
        df = pd.read_csv(predictions_path)
        df["fold"] = fold_num
        frames.append(df)
        make_conf_matrix(df, fold_num, m_type, cm_norm)
    all_predictions = pd.concat(frames, ignore_index=True)
    all_pred_conf_matrix(all_predictions, m_type, cm_norm)
