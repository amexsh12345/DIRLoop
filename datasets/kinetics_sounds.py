from pathlib import Path
import os
import os.path as osp
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _find_visual_dir(visual_root, stem):
    p = osp.join(visual_root, stem)
    if osp.isdir(p):
        return p
    if not osp.isdir(visual_root):
        return None
    try:
        for sub in os.listdir(visual_root):
            sp = osp.join(visual_root, sub, stem)
            if osp.isdir(sp):
                return sp
    except OSError:
        return None
    return None


class KSDataset(Dataset):
    def __init__(self, args, mode='train'):
        from .protocol import audit_splits, split_paths, read_records
        from .preprocessing import frame_files
        if mode not in ('train', 'val', 'valid', 'test'):
            raise ValueError(f'Unknown split: {mode}')
        if not getattr(args, 'ks_valid_from_train', True):
            raise ValueError('Validation must use original training media, never the test media partition.')
        audit_splits(args)
        self.mode = mode
        self.seed = int(getattr(args, 'random_seed', 0))
        root = Path(args.data_path or '/data/Lab105/Datasets/ks_new')
        split = 'valid' if mode in ('val', 'valid') else mode
        train_media = split != 'test'
        audio_root = Path((getattr(args, 'ks_train_audio_root', '') if train_media else getattr(args, 'ks_test_audio_root', '')) or root/('train_audio' if train_media else 'test_audio'))
        if not audio_root.is_dir():
            raise FileNotFoundError(f'Raw WAV directory required: {audio_root}. Legacy train_spec/test_spec NPY files are not accepted as verified log-Mel inputs.')
        audio_index = {}
        for path in audio_root.rglob('*'):
            if path.suffix.lower() == '.wav':
                if path.stem in audio_index:
                    raise ValueError(f'Ambiguous duplicate WAV stem: {path.stem}')
                audio_index[path.stem] = path
        visual_root = root/('train-frames-1fps/train-frames-1fps/train' if train_media else 'val-frames-1fps/val-frames-1fps/test')
        self.data, self.label, self.audio, self.frames = [], [], [], []
        for stem, label in read_records(split_paths(args)[split], args.dataset):
            audio = audio_index.get(Path(stem).name)
            vdir = _find_visual_dir(str(visual_root), stem)
            frames = frame_files(vdir) if vdir else []
            if audio is None or not frames:
                raise FileNotFoundError(f'Missing raw audio or frames for KS clip: {stem}')
            self.data.append(stem)
            self.label.append(int(label))
            self.audio.append(audio)
            self.frames.append(frames)
        self.sample_ids = self.data
        print('Kinetics-Sounds %s: %d samples' % (mode, len(self.data)))
        ops = [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()] if mode == 'train' else [transforms.Resize((224, 224))]
        self.transform = transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        from .preprocessing import frame_index, log_mel
        spectrogram = log_mel(self.audio[idx], seconds=10)
        frames = self.frames[idx]
        chosen = frame_index(self.data[idx], len(frames), self.mode, self.seed)
        with Image.open(frames[chosen]) as image:
            image = self.transform(image.convert('RGB')).unsqueeze(1)
        return {'a': spectrogram, 'v': image, 'label': self.label[idx], 'idx': idx}
