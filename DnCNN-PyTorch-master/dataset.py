import os
import glob
import random
import h5py
import numpy as np
import torch
import torch.utils.data as udata
import cv2
from utils import data_augmentation  # 你项目的辅助函数

def normalize(data):
    return data / 255.

def Im2Patch(img, win, stride=1):
    k = 0
    endc, endw, endh = img.shape
    patch = img[:, 0:endw-win+1:stride, 0:endh-win+1:stride]
    TotalPatNum = patch.shape[1] * patch.shape[2]
    Y = np.zeros([endc, win*win, TotalPatNum], np.float32)
    for i in range(win):
        for j in range(win):
            patch = img[:, i:endw-win+i+1:stride, j:endh-win+j+1:stride]
            Y[:, k, :] = patch.reshape(endc, TotalPatNum)
            k += 1
    return Y.reshape([endc, win, win, TotalPatNum])

def prepare_data(data_path, patch_size, stride, aug_times=1):
    # 生成训练集 h5 文件
    print('process training data...')
    scales = [1, 0.9, 0.8, 0.7]
    train_files = glob.glob(os.path.join(data_path, 'train', '*.png'))
    train_files.sort()
    h5f_train = h5py.File('train.h5', 'w')
    train_count = 0

    for fpath in train_files:
        img = cv2.imread(fpath)
        h, w, c = img.shape
        for scale in scales:
            resized = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
            gray = resized[:, :, 0]  # 只用第一个通道
            gray = np.expand_dims(gray, 0)  # (C=1,H,W)
            gray = np.float32(normalize(gray))
            patches = Im2Patch(gray, patch_size, stride)  # (C, win, win, Npatch)

            print(f'file: {fpath}, scale: {scale}, patches: {patches.shape[3]*aug_times}')
            for i in range(patches.shape[3]):
                data = patches[:, :, :, i].copy()
                h5f_train.create_dataset(str(train_count), data=data)
                train_count += 1

                for a in range(aug_times - 1):
                    aug_data = data_augmentation(data, np.random.randint(1, 8))
                    h5f_train.create_dataset(f'{train_count}_aug_{a+1}', data=aug_data)
                    train_count += 1
    h5f_train.close()

    # 生成验证集 h5 文件
    print('process validation data...')
    val_files = glob.glob(os.path.join(data_path, 'Set12', '*.png'))
    val_files.sort()
    h5f_val = h5py.File('val.h5', 'w')
    val_count = 0
    for fpath in val_files:
        img = cv2.imread(fpath)
        gray = img[:, :, 0]
        gray = np.expand_dims(gray, 0).astype(np.float32)
        gray = normalize(gray)
        h5f_val.create_dataset(str(val_count), data=gray)
        val_count += 1
    h5f_val.close()

    print(f'training samples: {train_count}')
    print(f'validation samples: {val_count}')


class Dataset(udata.Dataset):
    def __init__(self, train=True, noise_level=25, file_path=None):
        super(Dataset, self).__init__()
        self.train = train
        self.noise_level = noise_level
        if file_path is not None:
            self.file_path = file_path
        else:
            self.file_path = 'train.h5' if self.train else 'val.h5'

        with h5py.File(self.file_path, 'r') as h5f:
            self.keys = list(h5f.keys())
        random.shuffle(self.keys)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        with h5py.File(self.file_path, 'r') as h5f:
            key = self.keys[idx]
            clean_img = np.array(h5f[key])  # (C,H,W)
        clean_img = clean_img.astype(np.float32)

        if self.train:
            noise = np.random.normal(0, self.noise_level / 255., clean_img.shape).astype(np.float32)
            noisy_img = clean_img + noise
            noisy_img = np.clip(noisy_img, 0., 1.)
        else:
            noisy_img = clean_img

        clean_tensor = torch.from_numpy(clean_img)
        noisy_tensor = torch.from_numpy(noisy_img)

        return noisy_tensor, clean_tensor
