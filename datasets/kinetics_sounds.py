import copy
import os
import os.path as osp
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _build_npy_index(audio_root):
    index = {}
    if not osp.isdir(audio_root):
        return index
    for fn in os.listdir(audio_root):
        fp = osp.join(audio_root, fn)
        if fn.endswith('.npy') and osp.isfile(fp):
            index[fn[:-4]] = fp
    for sub in os.listdir(audio_root):
        sdp = osp.join(audio_root, sub)
        if not osp.isdir(sdp):
            continue
        try:
            for fn in os.listdir(sdp):
                if fn.endswith('.npy') and osp.isfile(osp.join(sdp, fn)):
                    index[fn[:-4]] = osp.join(sdp, fn)
        except OSError:
            continue
    return index


def _parse_ks_list_line(line):
    line = line.strip()
    if not line or line.startswith('#'):
        return None, None
    parts = line.split()
    if len(parts) < 2:
        return None, None
    stem = parts[0].strip()
    if stem.lower().endswith('.wav'):
        stem = stem[:-4]
    elif stem.lower().endswith('.npy'):
        stem = stem[:-4]
    try:
        label = int(parts[-1])
    except ValueError:
        return None, None
    return stem, label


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
        self.data = []
        self.label = []
        self._audio_npy_path = []
        self._visual_dir = []
        root = getattr(args, 'data_path', None) or '/data/Lab105/Datasets/ks_new'
        legacy_train = osp.join(root, 'ks_train_overlap.txt')
        legacy_test = osp.join(root, 'ks_test_overlap.txt')
        train_list = getattr(args, 'ks_train_list', '') or legacy_train
        valid_list = getattr(args, 'ks_valid_list', '') or legacy_test
        test_list = getattr(args, 'ks_test_list', '') or legacy_test
        valid_from_train = bool(getattr(args, 'ks_valid_from_train', False))
        if mode == 'train':
            csv_path = train_list
            self.audio_path = osp.join(root, 'train_spec')
            self.visual_path = osp.join(root, 'train-frames-1fps/train-frames-1fps/train')
        elif mode in ('val', 'valid'):
            csv_path = valid_list
            if valid_from_train:
                self.audio_path = osp.join(root, 'train_spec')
                self.visual_path = osp.join(root, 'train-frames-1fps/train-frames-1fps/train')
            else:
                self.audio_path = osp.join(root, 'test_spec')
                self.visual_path = osp.join(root, 'val-frames-1fps/val-frames-1fps/test')
        else:
            csv_path = test_list
            self.audio_path = osp.join(root, 'test_spec')
            self.visual_path = osp.join(root, 'val-frames-1fps/val-frames-1fps/test')
        audio_index = _build_npy_index(self.audio_path)
        with open(csv_path) as f:
            for line in f:
                stem, label = _parse_ks_list_line(line)
                if stem is None:
                    continue
                npy_path = audio_index.get(stem)
                if npy_path is None:
                    continue
                vdir = _find_visual_dir(self.visual_path, stem)
                if vdir is None:
                    continue
                try:
                    files_list = os.listdir(vdir)
                except OSError:
                    continue
                if len(files_list) > 3:
                    self.data.append(stem)
                    self.label.append(label)
                    self._audio_npy_path.append(npy_path)
                    self._visual_dir.append(vdir)
        self.mode = mode
        print('Kinetics-Sounds %s: %d samples' % (mode, len(self.data)))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        spectrogram = np.load(self._audio_npy_path[idx])
        path = self._visual_dir[idx]
        files_list = [fn for fn in os.listdir(path) if fn.endswith('jpg')]
        file_num = len(files_list)
        if self.mode == 'train':
            transf = transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            transf = transforms.Compose([
                transforms.Resize(size=(224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        pick_num = 3
        seg = int(file_num / pick_num)
        image_n = None
        for i in range(pick_num):
            if self.mode == 'train':
                t = random.randint(i * seg + 1, i * seg + seg) if file_num > 6 else 1
                if t >= 10:
                    t = 9
            else:
                t = i * seg + max(int(seg / 2), 1) if file_num > 6 else 1
            img = Image.open(osp.join(path, 'frame_0000' + str(t) + '.jpg')).convert('RGB')
            arr = transf(img).unsqueeze(1).float()
            image_n = arr if image_n is None else torch.cat((image_n, arr), 1)
        return {'a': spectrogram, 'v': image_n, 'label': self.label[idx], 'idx': idx}
