"""Paper input protocol: 64-bin log-Mel and exactly one RGB frame."""
import hashlib
import re
from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 16000
N_MELS = 64
WIN_LENGTH = 400  # 25 ms at 16 kHz
HOP_LENGTH = 160  # 10 ms at 16 kHz
N_FFT = 512


def log_mel(path, seconds):
    wave, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if wave.size == 0 or not np.isfinite(wave).all():
        raise ValueError(f'Empty or nonfinite audio: {path}')
    # Fixed duration is required for batching and learned positional embeddings.
    wave = librosa.util.fix_length(wave, size=round(seconds * SAMPLE_RATE))
    mel = librosa.feature.melspectrogram(
        y=wave, sr=SAMPLE_RATE, n_fft=N_FFT, win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH, window='hann', center=True, pad_mode='constant',
        power=2.0, n_mels=N_MELS, fmin=0.0, fmax=SAMPLE_RATE / 2,
        htk=False, norm='slaney',
    )
    # Dataset returns [time, mel]; the backbone transposes to [mel, time].
    return np.log(np.maximum(mel, 1e-7)).T.astype(np.float32)


def frame_files(path):
    def natural(p):
        return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', p.name)]
    return sorted((p for p in Path(path).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')), key=natural)


def frame_index(sample_id, count, mode, seed):
    if count < 1:
        raise ValueError(f'No frames for {sample_id}')
    if mode == 'train':
        return int(np.random.randint(count))
    # A single seeded random frame, fixed per clip for repeatable validation/test.
    key = hashlib.sha256(f'{seed}:{sample_id}'.encode()).digest()
    return int.from_bytes(key[:8], 'big') % count
