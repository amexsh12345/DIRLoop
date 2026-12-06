import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


class Logger(object):
    def __init__(self, path, header):
        self.log_file = open(path, 'w')
        self.logger = csv.writer(self.log_file, delimiter='\t')
        self.logger.writerow(header)
        self.header = header

    def log(self, values):
        write_values = [values[col] for col in self.header]
        self.logger.writerow(write_values)
        self.log_file.flush()


def get_logger(path):
    train_logger = Logger(os.path.join(path, 'train.log'), ['epoch', 'loss', 'lr'])
    val_logger = Logger(os.path.join(path, 'val.log'), ['epoch', 'loss', 'acc'])
    return train_logger, val_logger
