import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay

from src import config, data

FIG = Path(config.FIGURES)
SHORT = dict(zip(config.CLASS_NAMES, config.CLASS_NAMES_SHORT))
CLASSES = range(len(config.CLASS_NAMES))
PADDING_CLASS = "gun_shot"
PAD_SECONDS = config.CLIP_SAMPLES / config.SR
BOX_COLOUR = "#EEEEEE"
SVM_BOX_COLOUR = "#C9DFEC"
CNN_BOX_COLOUR = "#CFE0C5"


def load_table(name):
    return pd.read_csv(Path(config.TABLES, f"{name}.csv"))


def save_plot(fig, name):
    save_file = Path(FIG, name)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_file, dpi=300, bbox_inches="tight")
    print(f"{save_file.name} has been saved in {save_file.parent}")
    plt.close(fig)


def load_predictions():
    t = load_table("svm_cnn_per_clip_predictions")
    t["svm_wrong"] = t["svm_pred"] != t["true"]
    t["cnn_wrong"] = t["cnn_pred"] != t["true"]
    t["both_wrong"] = t["svm_wrong"] & t["cnn_wrong"]
    t["same_answer"] = t["svm_pred"] == t["cnn_pred"]
    return t


def count_by_class():
    t = load_table("svm_cnn_per_clip_predictions")
    svm_wrong = t["svm_pred"] != t["true"]
    cnn_wrong = t["cnn_pred"] != t["true"]
    per_clip = pd.DataFrame({
        "true": t["true"],
        "svm_wrong": svm_wrong,
        "cnn_wrong": cnn_wrong,
        "both_wrong": svm_wrong & cnn_wrong,
        "both_wrong_same": svm_wrong & cnn_wrong & (t["svm_pred"] == t["cnn_pred"]),
        "both_wrong_different": svm_wrong & cnn_wrong & (t["svm_pred"] != t["cnn_pred"]),
        "only_svm_wrong": svm_wrong & ~cnn_wrong,
        "only_cnn_wrong": ~svm_wrong & cnn_wrong,
        "both_right": ~svm_wrong & ~cnn_wrong,
    })
    counts = per_clip.groupby("true").sum()
    counts.insert(0, "clip_count", per_clip.groupby("true").size())
    counts.index = config.CLASS_NAMES
    return counts


def confusion_counts(t, pred):
    return pd.crosstab(t["true"], t[pred]).reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_numpy()


def pipeline_box(ax, x, y, text, colour, w=2.0, h=1.15):
    ax.add_patch(plt.Rectangle((x, y - h / 2), w, h, facecolor=colour, edgecolor="black", linewidth=0.8))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=9)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "shrinkA": 1, "shrinkB": 1})


def pipeline_plot():
    top, mid, low = 4.0, 2.75, 1.5
    fig, ax = plt.subplots(figsize=(10, 4))
    boxes = [
        (0, mid, f"UrbanSound8K\n{config.N_CLIPS:,} clips\n{config.N_FOLDS} folds", BOX_COLOUR),
        (2.45, mid, f"Mono audio\n{config.SR:,} Hz\npadded to {PAD_SECONDS:.0f} s", BOX_COLOUR),
        (4.9, mid, f"Log-mel\nspectrogram\n{config.N_MELS}×{config.N_FRAMES}", BOX_COLOUR),
        (7.35, top, f"{config.N_MFCC} MFCCs\nmean and std\n{2 * config.N_MFCC} features", SVM_BOX_COLOUR),
        (9.8, top, f"SVM (RBF)\ntrain on\n{config.N_FOLDS - 1} folds", SVM_BOX_COLOUR),
        (7.35, low, "Whole\nspectrogram", CNN_BOX_COLOUR),
        (9.8, low, f"CNN\ntrain on {config.N_FOLDS - 2} folds\nvalidate on 1", CNN_BOX_COLOUR),
        (12.25, mid, "Predictions\nfor the\ntest fold", BOX_COLOUR),
        (12.25, 0.55, "Compare\naccuracy and\nerrors", BOX_COLOUR),
    ]
    for x, y, text, colour in boxes:
        pipeline_box(ax, x, y, text, colour)
    arrows = [
        ((2, mid), (2.45, mid)), ((4.45, mid), (4.9, mid)),
        ((6.9, mid + 0.2), (7.35, top - 0.3)), ((6.9, mid - 0.2), (7.35, low + 0.3)),
        ((9.35, top), (9.8, top)), ((9.35, low), (9.8, low)),
        ((11.8, top - 0.3), (12.25, mid + 0.25)), ((11.8, low + 0.3), (12.25, mid - 0.25)),
        ((13.25, mid - 0.575), (13.25, 0.55 + 0.575)),
    ]
    for start, end in arrows:
        arrow(ax, start, end)
    ax.annotate("", xy=(9.75, 4.95), xytext=(14.3, 4.95),
                arrowprops={"arrowstyle": "|-|", "mutation_scale": 4, "linewidth": 0.8})
    ax.text(12.02, 5.4, f"Repeated {config.N_FOLDS} times, so each\nfold is the test fold once",
            ha="center", va="center", fontsize=9)
    ax.set_xlim(-0.05, 14.4)
    ax.set_ylim(-0.1, 5.8)
    ax.axis("off")
    save_plot(fig, "pipeline.png")


def draw_boxes(ax, y, boxes, width, gap):
    for i, (text, size, colour) in enumerate(boxes):
        x = i * (width + gap)
        ax.add_patch(plt.Rectangle((x, y), width, 1, facecolor=colour, edgecolor="black", linewidth=0.8))
        ax.text(x + width / 2, y + 0.5, text, ha="center", va="center")
        ax.text(x + width / 2, y - 0.2, size, ha="center", va="center", fontsize=8.5)
        if i > 0:
            ax.annotate("", xy=(x, y + 0.5), xytext=(x - gap, y + 0.5), arrowprops={"arrowstyle": "->"})


def cnn_architecture_plot():
    height, width, channels = config.INPUT_SHAPE
    layers = [("Input\nlog-mel", f"{height}×{width}×{channels}", BOX_COLOUR)]
    for i, filters in enumerate(config.FILTERS, start=1):
        height, width = height // config.POOL, width // config.POOL
        layers.append((f"Block {i}\n{filters}\nfilters", f"{height}×{width}×{filters}", CNN_BOX_COLOUR))
    layers.append(("Global\naverage\npooling", f"{filters}", BOX_COLOUR))
    layers.append((f"Dropout\n{config.DROPOUT}", f"{filters}", BOX_COLOUR))
    layers.append(("Dense\nsoftmax", f"{len(config.CLASS_NAMES)}", BOX_COLOUR))
    block = [
        (f"{config.KERNEL}×{config.KERNEL}\nconvolution", "", CNN_BOX_COLOUR),
        ("Batch\nnormalisation", "", CNN_BOX_COLOUR),
        ("ReLU", "", CNN_BOX_COLOUR),
        (f"{config.POOL}×{config.POOL}\nmax pooling", "", CNN_BOX_COLOUR),
    ]

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.text(0, 3.6, "CNN layers, with the output size under each")
    draw_boxes(ax, 2.4, layers, width=1, gap=0.3)
    ax.text(0, 1.4, "Inside each block")
    draw_boxes(ax, 0.2, block, width=2.1, gap=0.5667)
    ax.set_xlim(-0.05, 10.15)
    ax.set_ylim(0, 3.9)
    ax.axis("off")
    save_plot(fig, "cnn_architecture.png")


def cnn_learning_curves_plot():
    fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True, sharey=True)
    for fold, ax in enumerate(axes.ravel(), start=1):
        h = pd.read_csv(Path(config.MODELS, f"logmel_cnn_fold{fold:02d}_history.csv"))
        ax.plot(h["epoch"], h["loss"], color="black", linestyle="--", label="Training loss")
        ax.plot(h["epoch"], h["val_loss"], color=config.CNN_COLOUR, label="Validation loss")
        ax.axvline(h.loc[h["val_loss"].idxmin(), "epoch"], color=config.HIGHLIGHT_COLOUR, label="Epoch kept")
        ax.set_title(f"Test fold {fold}")
    fig.suptitle("CNN learning curves, one model per test fold", fontsize=13)
    fig.supxlabel("Epoch")
    fig.supylabel("Loss")
    fig.tight_layout()
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3)
    save_plot(fig, "cnn_learning_curves.png")


def clips_per_class_count_plot():
    t = load_table("clips_per_class_count").sort_values("clips")
    fig, ax = plt.subplots(figsize=(9, 5))
    colours = [config.WRONG_COLOUR if c < 1000 else config.GENERAL_COLOUR for c in t["clips"]]
    bars = ax.barh(t["class"], t["clips"], color = colours)
    ax.bar_label(bars, padding=3)
    ax.margins(x=.1)
    ax.set(title="UrbanSound8K: clips per class\n(red bars: fewer than 1,000 clips)",
           xlabel="Clips", ylabel="Class")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "clips_per_class_count.png")


def clips_per_class_length_salience_plot():
    t = load_table("clips_per_class_length_salience").copy()
    t["full_pct"] = t["full_4s"] / t["clips"] * 100
    t = t.sort_values("full_pct")
    fig, ax = plt.subplots()
    bars = ax.barh(t["class"], t["full_pct"], color=config.GENERAL_COLOUR)
    ax.bar_label(bars, labels=[f"{p:.0f}%" for p in t["full_pct"]], padding=3)
    ax.set(title="Share of each class's clips that are 4 seconds long",
           xlabel="Percentage of clips that are 4 seconds (at least 3.99 s)", ylabel="Class")
    ax.set_xlim(0, 120)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "clips_per_class_length_salience.png")


def svm_cnn_per_fold_accuracy_plot(t):
    acc = pd.DataFrame({"SVM": ~t["svm_wrong"], "CNN": ~t["cnn_wrong"]}).groupby(t["fold"]).mean() * 100
    points = pd.concat([acc, acc.mean().to_frame("mean").T])
    x = np.append(np.arange(len(acc)), len(acc) + 0.5)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.vlines(x, points.min(axis=1), points.max(axis=1), color=config.NEUTRAL_COLOUR, linewidth=2, zorder=1)
    for name, colour, marker in (("SVM", config.SVM_COLOUR, "o"), ("CNN", config.CNN_COLOUR, "D")):
        ax.scatter(x, points[name], s=70, marker=marker, color=colour, edgecolor="white", zorder=2,
                   label=f"{name} (mean of the ten folds: {acc[name].mean():.1f}%)")
    ax.axvline(len(acc) - 0.25, color=config.NEUTRAL_COLOUR, linewidth=0.8)
    ax.set_xticks(x, [str(fold) for fold in acc.index] + ["mean"])
    ax.set_ylim(min(45, points.min(axis=None) - 2), max(85, points.max(axis=None) + 2))
    ax.set(title="Accuracy per test fold, SVM against CNN", xlabel="Test fold", ylabel="Accuracy (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "svm_cnn_per_fold_accuracy.png")


def svm_cnn_per_class_error_rate_plot():
    t = load_table("svm_cnn_per_class_error_rate")
    err = t[t["class"] != "TOTAL"].copy()
    fig, ax = plt.subplots()
    ax.scatter(err["svm_error_pct"], err["cnn_error_pct"], color=config.GENERAL_COLOUR)
    ax.plot([0, 70], [0, 70], linestyle="--", color=config.NEUTRAL_COLOUR, label="equal error")
    for _, row in err.iterrows():
        ax.annotate(SHORT[row["class"]], (row["svm_error_pct"], row["cnn_error_pct"]),
                    xytext=(3, 5), textcoords="offset points")
    ax.set(title="Error rate per class: SVM against CNN\n(points above the dashed line: CNN makes more errors than SVM)",
           xlabel="SVM error rate (%)", ylabel="CNN error rate (%)")
    ax.margins(y=0.1)
    ax.legend()
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "svm_cnn_per_class_error_rate.png")


def confusion_matrix_plot(preds, title, name, normalized):
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        preds["true"], preds["pred"],
        labels=CLASSES,
        display_labels=config.CLASS_NAMES,
        xticks_rotation=90,
        cmap=config.CMAP,
        normalize="true" if normalized else None,
        values_format=".0%" if normalized else "d",
        im_kw={"vmin": 0, "vmax": 1} if normalized else None,
        ax=ax,
    )
    ax.set_title(f"{title} (normalised)" if normalized else title)
    fig.tight_layout()
    suffix = "_norm" if normalized else ""
    save_plot(fig, f"confusion_matrix/{name}_confusion_matrix{suffix}.png")


def save_confusion_matrices(table, m_type, label):
    for normalized in (False, True):
        for fold_num in sorted(table["fold"].unique()):
            this_fold = table[table["fold"] == fold_num]
            confusion_matrix_plot(this_fold, f"{label}, fold {fold_num}", f"{m_type}_fold_{fold_num:02d}", normalized)
        confusion_matrix_plot(table, f"{label}, all predictions", f"{m_type}_all_predictions", normalized)


def shared_errors_confusion_matrix_plot(t):
    shared = t[t["both_wrong"] & t["same_answer"]].rename(columns={"svm_pred": "pred"})
    confusion_matrix_plot(shared, f"Clips where both models give the same wrong label ({len(shared)} clips)",
                          "shared_errors", False)


def svm_cnn_confusion_direction_plot(t, min_pct=10):
    svm = confusion_counts(t, "svm_pred")
    cnn = confusion_counts(t, "cnn_pred")
    clips = svm.sum(axis=1, keepdims=True)
    svm_pct, cnn_pct = svm / clips * 100, cnn / clips * 100
    rows = [
        (f"{config.CLASS_NAMES_SHORT[i]} → {config.CLASS_NAMES_SHORT[j]}", svm_pct[i, j], cnn_pct[i, j])
        for i in CLASSES for j in CLASSES
        if i != j and max(svm_pct[i, j], cnn_pct[i, j]) >= min_pct
    ]
    d = pd.DataFrame(rows, columns=["pair", "svm", "cnn"])
    d = d.loc[(d["svm"] + d["cnn"]).sort_values().index]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hlines(d["pair"], d[["svm", "cnn"]].min(axis=1), d[["svm", "cnn"]].max(axis=1),
              color=config.NEUTRAL_COLOUR, linewidth=2, zorder=1)
    ax.scatter(d["svm"], d["pair"], s=70, color=config.SVM_COLOUR, edgecolor="white", label="SVM", zorder=2)
    ax.scatter(d["cnn"], d["pair"], s=70, marker="D", color=config.CNN_COLOUR, edgecolor="white", label="CNN", zorder=2)
    ax.set_xlim(0, max(30, d[["svm", "cnn"]].max(axis=None) + 2))
    ax.set(title=f"Largest confusions, SVM against CNN\n(every mix-up that takes at least {min_pct}% of a class in either model)",
           xlabel="Percent of the true class's clips", ylabel="True class → predicted class")
    ax.legend(loc="lower right")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "svm_cnn_confusion_direction.png")


def svm_cnn_per_class_outcome_split_plot(counts):
    parts = [
        ("both_right", "Both right", config.NEUTRAL_COLOUR),
        ("only_cnn_wrong", "Only SVM right", config.SVM_COLOUR),
        ("only_svm_wrong", "Only CNN right", config.CNN_COLOUR),
        ("both_wrong_same", "Both wrong, same label", config.WRONG_COLOUR),
        ("both_wrong_different", "Both wrong, different labels", "#DDB8B7"),
    ]
    share = counts.div(counts["clip_count"], axis=0) * 100
    share = share.sort_values("both_wrong", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    left = np.zeros(len(share))
    for col, label, colour in parts:
        ax.barh(share.index, share[col], left=left, label=label, color=colour)
        left = left + share[col].to_numpy()
    for name, value in share["both_wrong"].items():
        ax.text(101, name, f"{value:.1f}%", va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set(title="Outcome for each class, SVM and CNN together\n(label at right: share of the class's clips that both models get wrong)",
           xlabel="Percent of the class's clips", ylabel="Class")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "svm_cnn_per_class_outcome_split.png")


def svm_cnn_agree_disagree_plot(t):
    agree = t[t["same_answer"]]
    disagree = t[~t["same_answer"]]
    rows = [
        (f"Same answer\n({len(agree):,} clips)", [
            ("Both right", config.NEUTRAL_COLOUR, (~agree["both_wrong"]).mean()),
            ("Both wrong", config.WRONG_COLOUR, agree["both_wrong"].mean()),
        ]),
        (f"Different answers\n({len(disagree):,} clips)", [
            ("SVM right", config.SVM_COLOUR, (~disagree["svm_wrong"]).mean()),
            ("CNN right", config.CNN_COLOUR, (~disagree["cnn_wrong"]).mean()),
            ("Both wrong", config.WRONG_COLOUR, disagree["both_wrong"].mean()),
        ]),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for name, parts in rows:
        left = 0
        for label, colour, share in parts:
            ax.barh(name, share * 100, left=left, height=0.55, color=colour, edgecolor="white", linewidth=2)
            ax.text(left + share * 50, name, f"{label}\n{share:.0%}", ha="center", va="center",
                    color="black" if colour == config.NEUTRAL_COLOUR else "white", fontweight="bold")
            left += share * 100
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set(title="Who is right when the two models agree, and when they disagree", xlabel="Percent of clips in the row")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "svm_cnn_agree_disagree.png")


def svm_cnn_both_wrong_by_salience_plot(t, metadata=None):
    if metadata is None:
        metadata = data.load_metadata()
    d = t.merge(metadata[["slice_file_name", "salience"]], on="slice_file_name")
    d["salience"] = d["salience"].map({1: "Foreground", 2: "Background"})
    share = d.groupby(["true", "salience"])["both_wrong"].mean().unstack() * 100
    share.index = config.CLASS_NAMES
    share = share.sort_values("Background")
    share.loc["ALL CLIPS"] = d.groupby("salience")["both_wrong"].mean() * 100

    fig, ax = plt.subplots(figsize=(9, 7))
    share.plot.barh(ax=ax, width=0.8, color={"Background": config.WRONG_COLOUR, "Foreground": config.NEUTRAL_COLOUR})
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.margins(x=0.1)
    ax.set(title="Clips that both models get wrong, foreground against background",
           xlabel="Percent of the group's clips", ylabel="Class")
    ax.legend(loc="lower right", reverse=True)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "svm_cnn_both_wrong_by_salience.png")


def svm_cnn_both_wrong_per_recording_plot(t, marked=50, shuffles=200):
    recording = t["slice_file_name"].str.split("-").str[0]

    def cumulative(both_wrong):
        per_recording = both_wrong.groupby(recording).sum().sort_values(ascending=False)
        return (per_recording.cumsum() / per_recording.sum() * 100).to_numpy()

    rng = np.random.default_rng(config.SEED)
    by_class = t.groupby("true")["both_wrong"]
    actual = cumulative(t["both_wrong"])
    random = np.mean([cumulative(by_class.transform(lambda x: rng.permutation(x.to_numpy())))
                      for _ in range(shuffles)], axis=0)
    x = np.arange(1, len(actual) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, actual, color=config.WRONG_COLOUR, linewidth=2, label="Actual")
    ax.plot(x, random, color="grey", linewidth=2, linestyle="--", label="Random: errors shuffled within each class")
    for line, offset, side in ((actual, (-8, 4), "right"), (random, (8, -12), "left")):
        ax.plot(marked, line[marked - 1], "o", color="black")
        ax.annotate(f"{line[marked - 1]:.0f}%", (marked, line[marked - 1]), xytext=offset,
                    textcoords="offset points", ha=side)
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 102)
    ax.set(title=f"How concentrated the shared errors are ({len(x):,} recordings in total)\n(dots: the {marked} recordings with the most shared errors)",
           xlabel="Recordings, ranked by number of clips both models get wrong",
           ylabel="Percent of all clips both models get wrong")
    ax.legend(loc="lower right")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "svm_cnn_both_wrong_per_recording.png")


def clips_per_class_example_logmel_plot():
    import librosa.display

    from src import preprocess

    fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True, sharey=True)
    img = None
    by_class = {int(r["classID"]): r for _, r in load_table("clips_per_class_example").iterrows()}
    for class_id, ax in enumerate(axes.ravel()):
        if class_id not in by_class:
            ax.set_axis_off()
            ax.set_title(f"{config.CLASS_NAMES[class_id]}: no clip qualifies", color="grey")
            continue
        r = by_class[class_id]
        path = data.wav_path(r["fold"], r["slice_file_name"])
        s_db = preprocess.log_mel(path)
        img = librosa.display.specshow(
            s_db, sr=config.SR, hop_length=config.HOP, x_axis="time", y_axis="mel",
            vmin=-80, vmax=0, cmap=config.CMAP, ax=ax,
        )
        ax.set_title(r["class"])
    for ax in axes[0]:
        ax.set_xlabel("")
    fig.colorbar(img, ax=axes, format="%+2.0f dB")
    fig.suptitle("Log-mel spectrogram of one example clip per class", fontsize=13)
    save_plot(fig, "clips_per_class_example_logmel_1.png")


def padding_short_vs_full_logmel_plot(meta=None):
    import librosa.display

    from src import preprocess

    if meta is None:
        meta = data.load_metadata()

    cls = meta[meta["class"] == PADDING_CLASS]
    duration = cls["end"] - cls["start"]
    short = cls[duration < 3.99]
    full = cls[duration >= 3.99]
    short_duration = short["end"] - short["start"]
    short_pick = short.loc[(short_duration - short_duration.median()).abs().idxmin()]
    full_pick = full.iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey=True)
    img = None
    for i, (row, kind) in enumerate([(short_pick, "short"), (full_pick, "full")]):
        ax_raw, ax_pad = axes[i]
        path = data.wav_path(row["fold"], row["slice_file_name"])

        y, _ = librosa.load(path, sr=config.SR, mono=True)
        real_s = len(y) / config.SR
        raw_db = librosa.power_to_db(preprocess.mel_power(y), ref=np.max)
        pad_db = preprocess.to_log_mel(preprocess.mel_power(preprocess.load_clip(path)))

        for ax, S_db in ((ax_raw, raw_db), (ax_pad, pad_db)):
            img = librosa.display.specshow(
                S_db, sr=config.SR, hop_length=config.HOP, x_axis="time", y_axis="mel",
                vmin=-80, vmax=0, cmap=config.CMAP, ax=ax,
            )
            ax.set_xlim(0, PAD_SECONDS)
            ax.axvline(real_s, color=config.HIGHLIGHT_COLOUR, linestyle="--", linewidth=1.5)

        if real_s < PAD_SECONDS - 0.05:
            ax_pad.axvspan(real_s, PAD_SECONDS, facecolor="none", edgecolor=config.HIGHLIGHT_COLOUR, hatch="//")
            ax_pad.text((real_s + PAD_SECONDS) / 2, 0.9, "silence added (zeros)", transform=ax_pad.get_xaxis_transform(),
                        ha="center", va="top", fontweight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))

        if kind == "short":
            ax_raw.set_title(f"Short {PADDING_CLASS} clip, real length ({real_s:.2f} s)")
            ax_pad.set_title("Same clip padded to 4 s (what the models see)")
        else:
            ax_raw.set_title(f"Full-length {PADDING_CLASS} clip ({real_s:.2f} s)")
            ax_pad.set_title("Same clip after padding (nothing to add)")

    fig.colorbar(img, ax=axes, format="%+2.0f dB")
    fig.suptitle("Silence is added at the end of each clip, up to 4 seconds (log-mel, same colour scale)", fontsize=13)
    save_plot(fig, "padding_short_vs_full_logmel.png")


def cnn_architecture_keras_plot():
    import keras

    model = keras.models.load_model(Path(config.MODELS, "logmel_cnn_fold01.keras"))
    FIG.mkdir(parents=True, exist_ok=True)
    keras.utils.plot_model(model, Path(FIG, "cnn_architecture_keras.png"),
                           show_shapes=True, show_layer_activations=True, dpi=200)


def make_all_plots(metadata=None):
    pipeline_plot()
    clips_per_class_count_plot()
    clips_per_class_length_salience_plot()
    cnn_architecture_plot()
    t = load_predictions()
    svm_cnn_per_fold_accuracy_plot(t)
    cnn_learning_curves_plot()
    svm_cnn_per_class_error_rate_plot()
    svm_cnn_confusion_direction_plot(t)
    shared_errors_confusion_matrix_plot(t)
    svm_cnn_per_class_outcome_split_plot(count_by_class())
    svm_cnn_agree_disagree_plot(t)
    svm_cnn_both_wrong_by_salience_plot(t, metadata)
    svm_cnn_both_wrong_per_recording_plot(t)
    clips_per_class_example_logmel_plot()
    padding_short_vs_full_logmel_plot(metadata)
