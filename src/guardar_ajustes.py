import datetime
import inspect
import json
import sys
from pathlib import Path
import librosa
import numpy as np
from src import config

def signature_defaults(func):
    return {
        name: param.default
        for name, param in inspect.signature(func).parameters.items()
        if param.default is not inspect.Parameter.empty
    }

def write_settings(settings_path):
    settings = {
        "recorded": datetime.datetime.now().astimezone().isoformat(),
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "librosa": librosa.__version__,
        },
        "pipeline": {
            "sr": config.SR,
            "mono": True,
            "clip_samples": config.CLIP_SAMPLES,
            "n_fft": config.N_FFT,
            "hop_length": config.HOP,
            "n_mels": config.N_MELS,
            "n_frames": config.N_FRAMES,
            "power_to_db_ref": "np.max (applied per clip)",
            "power_to_db_top_db": 80,
        },
        "librosa_defaults": {
            "load": signature_defaults(librosa.load),
            "stft": signature_defaults(librosa.stft),
            "melspectrogram": signature_defaults(librosa.feature.melspectrogram),
            "mel": signature_defaults(librosa.filters.mel),
            "power_to_db": signature_defaults(librosa.power_to_db),
            "mfcc": signature_defaults(librosa.feature.mfcc),
        },
    }
    settings_path
    settings_path.mkdir(parents=True, exist_ok=True)
    (settings_path / "settings.json").write_text(
        json.dumps(settings, indent=2, default=repr)
    )
    return settings