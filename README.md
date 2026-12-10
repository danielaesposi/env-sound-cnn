# env-sound-cnn

Environmental Noise Classification using Spectrograms and CNNs

Compares an SVM on MFCC features with a CNN on log-mel spectrograms, using the ten official folds of UrbanSound8K.

## Data

Put UrbanSound8K in `data/` so that `data/UrbanSound8K.csv` and the folders `data/fold1` to `data/fold10` exist. The dataset is not included in this repo. See [data/README.md](data/README.md) for download links.

## Run

Needs Python 3.12.

On Windows, install Python 3.12 from python.org, then run this in PowerShell from the repo folder. The script finds Python 3.12 with the `py` launcher that comes with that install.

```
powershell -ExecutionPolicy Bypass -File reproduce.ps1
```

On Linux or WSL, run:

```
bash reproduce.sh
```

Both check the dataset, create `.venv`, install the pinned packages and run `main.py`. Results are saved in `outputs/`. The CNN is slow on a CPU. GPU use needs Linux or WSL2 with an NVIDIA card, so Windows runs on the CPU. For a fresh run, move or delete `outputs/` first.

## About the code

The original project was written in Jupyter notebooks and small Python modules. These are kept unchanged in `legacy/` and are not needed to run the project.

The code in `main.py` and `src/` is a refactor of that work, made with the help of Claude by Anthropic. I decided the code structure and the main functions in `main.py`, and I reviewed and ran all of the code. The refactor keeps my original code as intact as possible. The CNN and SVM architectures, training, and testing remain unchanged.

Claude generated the plots following my direct instructions, and I checked them against the project data.
