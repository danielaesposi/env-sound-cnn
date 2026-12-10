import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from src import config

def load_table(name):
    table = pd.read_csv(f"{config.TABLES}/{name}.csv")
    return table

def save_plot(plot, name):
    Path(config.FIGURES).mkdir(parents=True, exist_ok=True)
    save_file = Path(config.FIGURES, name)
    plot.savefig(save_file, dpi=300)
    print (f"{name} plot saved")


def clips_per_class_plot():
    t_stage0_clips_per_class = load_table("stage0_clips_per_class")
    all_clips = t_stage0_clips_per_class.sort_values("clips")
    fig, ax = plt.subplots()
    colours = [config.WRONG_COLOUR if c < 1000 else config.GENERAL_COLOUR for c in all_clips["clips"]]
    bars = ax.barh(all_clips["class"],all_clips["clips"], color = colours)
    ax.bar_label(bars,padding=3)
    ax.set(title="Clips per Class", xlabel="Clips")

    ax.margins(x=.1)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig,"clips_per_class")
    plt.show()
    



def clips_per_fold_plot():
    t_fold_leakage = load_table("fold_leakage")
    clips_leak = t_fold_leakage.copy()
    clips_leak["not_leaked"]= clips_leak["n_clips"] - clips_leak["n_leaked"]
    fig, ax = plt.subplots()
    ax.bar(clips_leak["fold"],clips_leak["not_leaked"], color = config.GENERAL_COLOUR, label="not leaked")
    ax.bar(clips_leak["fold"],clips_leak["n_leaked"],  bottom=clips_leak["not_leaked"], color = config.WRONG_COLOUR, label="in multiple folds")
    ax.bar_label(ax.containers[1],labels=clips_leak["n_clips"].astype(str), padding=3)
    ax.set(title="Clips per fold", xlabel="Fold", ylabel="Clips")
    ax.set_xticks(clips_leak["fold"])
    ax.legend()
    ax.margins(y=.1)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig,"clips_per_fold")
    plt.show()

def clip_lenght_plot():
    t_clip_length_and_salience_per_class = load_table("clip_length_and_salience_per_class")    
    clips = t_clip_length_and_salience_per_class.copy()
    clips['full_pct'] = clips['full_4s']/clips['clips']*100
    clips = clips.sort_values("full_pct")
    fig, ax = plt.subplots()
    bars = ax.barh(clips["class"], clips["full_pct"], color=config.GENERAL_COLOUR)
    ax.bar_label(bars, labels=[f"{pct:.0f}%" for pct in clips["full_pct"]], padding=3)
    ax.set(title="4s Clips per Class", xlabel="Percentage of clips that are 4 seconds")
    ax.set_xlim(0,120)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    save_plot(fig,"4s_clips_per_class")
    plt.show()

def error_rate_per_class_plot():
    t_error_rate_per_model =load_table("error_rate_per_model")
    err = t_error_rate_per_model.iloc[:-1].copy()
    err['class'] = config.CLASS_NAMES_SHORT
    fig, ax = plt.subplots()
    ax.scatter(err['svm_error_pct'],err['cnn_error_pct'],color=config.GENERAL_COLOUR)
    ax.plot([0,70], [0,70],linestyle="--", color=config.NEUTRAL_COLOUR)
    for _, row in err.iterrows():
        ax.annotate(row['class'], (row['svm_error_pct'], row['cnn_error_pct']), xytext=(3,5), textcoords='offset points')
    ax.margins(y=.1)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.set(title="Error Rate Per Class", xlabel="SVM Error Rate (%)", ylabel="CNN Error Rate(%)")
    fig.tight_layout()
    save_plot(fig,"error_rate_per_class")
    plt.show()

def make_all_plots():
    clips_per_class_plot()
    clips_per_fold_plot()
    clip_lenght_plot()
    error_rate_per_class_plot()
