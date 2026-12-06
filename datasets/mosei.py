import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


class MOSEIDataset(Dataset):
    """CMU-MOSEI from MultiBench mosei_senti_data_noalign.pkl (3-class polarity)."""

    def __init__(self, args, mode='train', use_text=False):
        self.mode = mode
        self.use_text = use_text
        self.max_seq_len_a = int(getattr(args, 'mosei_max_seq_len_a', 0) or 0)
        self.max_seq_len_v = int(getattr(args, 'mosei_max_seq_len_v', 0) or 0)
        data_dir = getattr(args, 'data_path', None) or '/data/Lab105/Datasets/CMU-MOSEI'
        dataset_path = os.path.join(data_dir, 'mosei_senti_data_noalign.pkl')
        print('Loading MOSEI %s (%s) from %s' % (
            mode, 'V+T' if use_text else 'A+V', dataset_path,
        ))
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)
        if mode not in dataset:
            raise ValueError("split '%s' not in %s" % (mode, list(dataset.keys())))
        split = dataset[mode]
        self.vision = torch.tensor(split['vision'].astype(np.float32))
        self.text = torch.tensor(split['text'].astype(np.float32))
        audio = split['audio'].astype(np.float32)
        audio[audio == -np.inf] = 0
        self.audio = torch.tensor(audio)
        self.labels = torch.tensor(split['labels'].astype(np.float32))
        print('MOSEI %s: %d samples' % (mode, len(self.labels)))

    def __len__(self):
        return len(self.labels)

    @staticmethod
    def _uniform_downsample(x, max_len):
        if max_len <= 0 or x.shape[0] <= max_len:
            return x
        idx = torch.linspace(0, x.shape[0] - 1, steps=max_len).long()
        return x.index_select(0, idx)

    def __getitem__(self, index):
        y = self.labels[index][0, 0].item()
        if -3 <= y <= -0.5:
            label = 0
        elif -0.5 < y <= 0.5:
            label = 1
        else:
            label = 2
        if self.use_text:
            a_feat = self._uniform_downsample(self.text[index], self.max_seq_len_a)
            v_feat = self._uniform_downsample(self.vision[index], self.max_seq_len_v)
        else:
            a_feat = self._uniform_downsample(self.audio[index], self.max_seq_len_a)
            v_feat = self._uniform_downsample(self.vision[index], self.max_seq_len_v)
        return {'a': a_feat, 'v': v_feat, 'label': label}
