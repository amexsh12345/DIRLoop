import csv
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from datasets.cremad import CramedDataset
from datasets.kinetics_sounds import KSDataset
from datasets.preprocessing import log_mel, frame_files, frame_index
from datasets.protocol import audit_splits
from models.mm_transformer import MMTransformerAttn
from prepare_splits import make_splits
from selection import fit

torch.set_num_threads(1)


def lists(tmp_path, dataset):
    original, test = tmp_path/'original.csv', tmp_path/'test_source.csv'
    rows = [(f'clip{i}', 'NEU' if i < 10 else 'HAP') for i in range(20)]
    if dataset == 'KineticSound':
        rows = [(s, '0' if l == 'NEU' else '1') for s, l in rows]
    for p, content in ((original, rows), (test, [('heldout', rows[0][1])])):
        with p.open('w', newline='') as f:
            if dataset == 'CREMAD':
                csv.writer(f).writerows(content)
            else:
                f.writelines(f'{s} {l}\n' for s, l in content)
    return make_splits(original, test, dataset, tmp_path/'splits')


@pytest.mark.parametrize('dataset', ['CREMAD', 'KineticSound'])
def test_split_independence_and_reproducibility(tmp_path, dataset):
    paths = lists(tmp_path, dataset)
    a = SimpleNamespace(dataset=dataset, data_path=str(tmp_path))
    prefix, suffix = ('cremad', 'csv') if dataset == 'CREMAD' else ('ks', 'list')
    for split, path in paths.items():
        setattr(a, f'{prefix}_{split}_{suffix}', str(path))
    result = audit_splits(a)
    assert [result[s]['samples'] for s in ('train', 'valid', 'test')] == [18, 2, 1]
    # Same seeded split must not depend on invocation time.
    second = make_splits(tmp_path/'original.csv', tmp_path/'test_source.csv', dataset, tmp_path/'repeat')
    assert all(paths[s].read_bytes() == second[s].read_bytes() for s in paths)
    setattr(a, f'{prefix}_valid_{suffix}', str(paths['test']))
    with pytest.raises(ValueError, match='overlap'):
        audit_splits(a)
    setattr(a, f'{prefix}_valid_{suffix}', str(tmp_path/'absent'))
    with pytest.raises(FileNotFoundError, match='never a validation fallback'):
        audit_splits(a)


def test_validation_selects_then_restores_before_single_test(tmp_path):
    (tmp_path/'ckpt').mkdir()
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    args = SimpleNamespace(epochs=3, exp_root=str(tmp_path), method='vanilla', evaluate_test=True)
    calls = []
    def train(*args, **kw):
        epoch = args[1]
        with torch.no_grad():
            model.weight.fill_(epoch)
    def evaluate(args, model, device, loader, epoch, logger):
        calls.append((loader, epoch, model.weight.item()))
        if loader == 'test':
            assert model.weight.item() == 1  # valid optimum, not final epoch
            return 0.05, 0.1, 0.2
        assert loader == 'valid'
        return [0.2, 0.8, 0.3][epoch], 0, 0
    out = fit(args, model, 'cpu', 'train', 'valid', 'test', optimizer,
              scheduler, None, train, evaluate, None, None)
    assert [c[0] for c in calls] == ['valid', 'valid', 'valid', 'test']
    assert out['selected_epoch'] == 1
    assert torch.load(tmp_path/'ckpt/best.pth', weights_only=False)['selection_split'] == 'valid'
    calls.clear()
    args.evaluate_test = False
    fit(args, model, 'cpu', 'train', 'valid', 'test', optimizer,
        scheduler, None, train, evaluate, None, None)
    assert [c[0] for c in calls] == ['valid', 'valid', 'valid']


def test_log_mel_matches_explicit_frontend(tmp_path):
    wav = tmp_path/'sine.wav'
    sf.write(wav, np.sin(2*np.pi*440*np.arange(16000)/16000)*0.2, 16000)
    actual = log_mel(wav, 3)
    wave, _ = librosa.load(wav, sr=16000, mono=True)
    wave = librosa.util.fix_length(wave, size=48000)
    power = np.abs(librosa.stft(wave, n_fft=512, win_length=400, hop_length=160, window='hann', center=True, pad_mode='constant'))**2
    mel = librosa.filters.mel(sr=16000, n_fft=512, n_mels=64, fmin=0, fmax=8000, htk=False, norm='slaney') @ power
    np.testing.assert_allclose(actual, np.log(np.maximum(mel, 1e-7)).T, atol=2e-6)
    assert actual.shape == (301, 64)
    assert np.isfinite(actual).all()


@pytest.mark.parametrize('dataset', ['CREMAD', 'KineticSound'])
def test_real_dataset_single_frame_and_backbone_forward_backward(tmp_path, dataset):
    paths = lists(tmp_path, dataset)
    args = SimpleNamespace(dataset=dataset, data_path=str(tmp_path), fps=1,
                           random_seed=0, ks_valid_from_train=True,
                           use_video_frames=1, edim=24, depth=1, multi_depth=0,
                           method='vanilla', qes_enabled=False, s_max=0.0)
    prefix, suffix = ('cremad', 'csv') if dataset == 'CREMAD' else ('ks', 'list')
    for split, path in paths.items():
        setattr(args, f'{prefix}_{split}_{suffix}', str(path))
    heldout = 'heldout'
    if dataset == 'CREMAD':
        audio = tmp_path/'CREMAD/AudioWAV'/f'{heldout}.wav'
        frames = tmp_path/'CREMAD/Image-01-FPS'/heldout
        cls = CramedDataset
    else:
        audio = tmp_path/'test_audio'/f'{heldout}.wav'
        frames = tmp_path/'val-frames-1fps/val-frames-1fps/test'/heldout
        cls = KSDataset
    audio.parent.mkdir(parents=True)
    frames.mkdir(parents=True)
    sf.write(audio, np.zeros(16000), 16000)
    Image.new('RGB', (240, 240), 'red').save(frames/'frame_1.png')
    Image.new('RGB', (240, 240), 'blue').save(frames/'frame_10.png')
    Image.new('RGB', (240, 240), 'green').save(frames/'frame_2.png')
    ds = cls(args, 'test')
    one, two = ds[0], ds[0]
    assert one['v'].shape == (3, 1, 224, 224)
    assert one['a'].shape == ((301 if dataset == 'CREMAD' else 1001), 64)
    assert torch.equal(one['v'], two['v'])
    assert [p.name for p in frame_files(frames)] == ['frame_1.png', 'frame_2.png', 'frame_10.png']
    if dataset == 'CREMAD':
        assert one['v'][0].mean() > 2  # first (red) frame, regardless of RNG
    else:
        assert len({frame_index(heldout, 10, 'train', 0) for _ in range(50)}) > 1
    model = MMTransformerAttn(args, 6 if dataset == 'CREMAD' else 31)
    out = model(torch.tensor(one['a'])[None, None], one['v'][None])['out'][0]
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert model.encoder.patch_embed_audio.proj.weight.grad is not None


def test_ks_rejects_unverified_spectrogram_only_inputs(tmp_path):
    paths = lists(tmp_path, 'KineticSound')
    args = SimpleNamespace(dataset='KineticSound', data_path=str(tmp_path),
                           ks_train_list=str(paths['train']), ks_valid_list=str(paths['valid']), ks_test_list=str(paths['test']))
    (tmp_path/'test_spec').mkdir()
    with pytest.raises(FileNotFoundError, match='Raw WAV'):
        KSDataset(args, 'test')
