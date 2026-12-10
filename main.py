from pathlib import Path

from src import config, data, mfcc, plots, preprocess, save_settings, svm, tables, train_cnn


def run_preprocess(meta):
    preprocess.preprocess_all_folds(meta)
    preprocess.check_all_folds(meta)
    mfcc.mfcc_all_folds()
    mfcc.check_all_mfcc_folds(meta)


def run_svm_exp():
    table = svm.run_svm()
    plots.save_confusion_matrices(table, "svm", "SVM")
    return table


def run_cnn_exp():
    table, report = train_cnn.train_all_folds()
    train_cnn.copy_predictions_to_results()
    plots.save_confusion_matrices(table, "cnn", "CNN")
    return table, report


def run_all():
    meta = data.load_metadata()
    run_preprocess(meta)
    run_svm_exp()
    run_cnn_exp()
    save_settings.write_settings(Path(config.OUTPUTS))
    tables.metadata_tables(meta)
    tables.prediction_tables()
    tables.clean_accuracy(meta)
    plots.make_all_plots(meta)


if __name__ == "__main__":
    run_all()
