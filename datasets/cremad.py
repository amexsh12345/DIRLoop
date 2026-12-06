import csv
import os

import librosa
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CramedDataset(Dataset):
    def __init__(self, args, mode='train'):
        self.args = args
        self.image = []
        self.audio = []
        self.label = []
        self.mode = mode
        self.data_root = getattr(args, 'data_path', None) or '/data/Lab105/Datasets/CREMA-D'
        class_dict = {'NEU': 0, 'HAP': 1, 'SAD': 2, 'FEA': 3, 'DIS': 4, 'ANG': 5}
        self.visual_feature_path = os.path.join(self.data_root, 'CREMAD')
        self.audio_feature_path = os.path.join(self.visual_feature_path, 'AudioWAV')
        legacy_train = os.path.join(self.data_root, 'CREMAD/train.csv')
        legacy_test = os.path.join(self.data_root, 'CREMAD/test.csv')
        train_csv = getattr(args, 'cremad_train_csv', '') or legacy_train
        valid_csv = getattr(args, 'cremad_valid_csv', '') or legacy_test
        test_csv = getattr(args, 'cremad_test_csv', '') or legacy_test
        if mode == 'train':
            csv_file = train_csv
        elif mode in ('val', 'valid'):
            csv_file = valid_csv
        else:
            csv_file = test_csv
        with open(csv_file, encoding='UTF-8-sig') as f:
            for item in csv.reader(f):
                audio_path = os.path.join(self.audio_feature_path, item[0] + '.wav')
                visual_path = os.path.join(
                    self.visual_feature_path,
                    'Image-{:02d}-FPS'.format(self.args.fps),
                    item[0],
                )
                if os.path.exists(audio_path) and os.path.exists(visual_path):
                    self.image.append(visual_path)
                    self.audio.append(audio_path)
                    self.label.append(class_dict[item[1]])
        print('CREMA-D %s: %d samples' % (mode, len(self.label)))

    def __len__(self):
        return len(self.image)

    def __getitem__(self, idx):
        samples, _ = librosa.load(self.audio[idx], sr=22050)
        resamples = np.tile(samples, 3)[:22050 * 3]
        resamples = np.clip(resamples, -1.0, 1.0)
        spectrogram = np.log(np.abs(librosa.stft(resamples, n_fft=512, hop_length=353)) + 1e-7)
        if self.mode == 'train':
            transform = transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize(size=(224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        image_samples = os.listdir(self.image[idx])
        pick_num = self.args.use_video_frames
        select_index = np.random.choice(len(image_samples), size=pick_num, replace=True)
        select_index.sort()
        images = torch.zeros((pick_num, 3, 224, 224))
        for i in range(pick_num):
            img = Image.open(os.path.join(self.image[idx], image_samples[select_index[i]])).convert('RGB')
            images[i] = transform(img)
        images = images.permute((1, 0, 2, 3))
        return {'a': spectrogram, 'v': images, 'label': self.label[idx], 'idx': idx}
