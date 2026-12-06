import csv
import os

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from .preprocessing import frame_files, log_mel
from .protocol import audit_splits, split_paths


class CramedDataset(Dataset):
    def __init__(self, args, mode='train'):
        self.args = args
        self.image = []
        self.audio = []
        self.label = []
        self.mode = mode
        if mode not in ('train', 'val', 'valid', 'test'):
            raise ValueError(f'Unknown split: {mode}')
        audit_splits(args)
        self.sample_ids = []
        self.data_root = getattr(args, 'data_path', None) or '/data/Lab105/Datasets/CREMA-D'
        class_dict = {'NEU': 0, 'HAP': 1, 'SAD': 2, 'FEA': 3, 'DIS': 4, 'ANG': 5}
        self.visual_feature_path = os.path.join(self.data_root, 'CREMAD')
        self.audio_feature_path = os.path.join(self.visual_feature_path, 'AudioWAV')
        legacy_train = os.path.join(self.data_root, 'CREMAD/train.csv')
        legacy_test = os.path.join(self.data_root, 'CREMAD/test.csv')
        train_csv = getattr(args, 'cremad_train_csv', '') or legacy_train
        valid_csv = split_paths(args)['valid']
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
                    if not frame_files(visual_path):
                        raise FileNotFoundError(f'No face frames: {visual_path}')
                    self.sample_ids.append(item[0])
                    self.image.append(visual_path)
                    self.audio.append(audio_path)
                    self.label.append(class_dict[item[1]])
                else:
                    raise FileNotFoundError(f'Missing CREMA-D media: {audio_path}, {visual_path}')
        print('CREMA-D %s: %d samples' % (mode, len(self.label)))

    def __len__(self):
        return len(self.image)

    def __getitem__(self, idx):
        spectrogram = log_mel(self.audio[idx], seconds=3)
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
        with Image.open(frame_files(self.image[idx])[0]) as img:
            images = transform(img.convert('RGB')).unsqueeze(1)
        return {'a': spectrogram, 'v': images, 'label': self.label[idx], 'idx': idx}
