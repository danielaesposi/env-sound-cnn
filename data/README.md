# Dataset

Put UrbanSound8K in this folder so that it looks like this:

```
data/
  UrbanSound8K.csv
  fold1/
  fold2/
  ...
  fold10/
```

The fold folders hold the 8,732 audio clips, and `UrbanSound8K.csv` lists the fold of each clip. The dataset is not included in this repo, and git ignores everything in this folder except this file.

## Getting the dataset

- **Kaggle mirror** (the thesis results used this, downloaded 5 October 2026): https://www.kaggle.com/datasets/chrisfilo/urbansound8k
  It already has this layout. Unzip it so that the CSV and the fold folders sit directly in `data/`.
- **Zenodo** (`UrbanSound8K.tar.gz`, 6.0 GB): https://zenodo.org/records/1203745
  Extract the archive, then move `metadata/UrbanSound8K.csv` and the `audio/fold*` folders into `data/`:

  ```
  tar -xzf UrbanSound8K.tar.gz
  ```

  Windows 10 and later include `tar`, so the same command works in PowerShell.

## Checks

`reproduce.sh` and `reproduce.ps1` check for the CSV and the ten fold folders before they install anything. The data loader also checks that all 8,732 clips are present in the fold folder their CSV row names.

## Licence

UrbanSound8K is for non-commercial use only, under CC BY-NC 3.0. See `FREESOUNDCREDITS.txt` in the official archive for attribution.
