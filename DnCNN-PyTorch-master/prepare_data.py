import os
import glob
import h5py
import numpy as np
import cv2
import random
from utils import data_augmentation

# 归一化
def normalize(data):
    return data / 255.

# 将图像分割为 patch
def Im2Patch(img, win, stride=1):
    k = 0
    endc = img.shape[0]
    endw = img.shape[1]
    endh = img.shape[2]
    patch = img[:, 0:endw - win + 1:stride, 0:endh - win + 1:stride]
    TotalPatNum = patch.shape[1] * patch.shape[2]
    Y = np.zeros([endc, win * win, TotalPatNum], np.float32)
    for i in range(win):
        for j in range(win):
            patch = img[:, i:endw - win + i + 1:stride, j:endh - win + j + 1:stride]
            Y[:, k, :] = np.array(patch[:]).reshape(endc, TotalPatNum)
            k += 1
    return Y.reshape([endc, win, win, TotalPatNum])

# 创建训练/验证集
def prepare_data(data_path, patch_size=40, stride=10, max_patches=15000, aug_times=1):
    print('Processing training data...')
    scales = [1, 0.9, 0.8, 0.7]
    files = glob.glob(os.path.join(data_path, 'train', '*.png'))
    files.sort()
    h5f = h5py.File('train_subset_15000.h5', 'w')
    train_num = 0

    for i in range(len(files)):
        if train_num >= max_patches:
            break
        img = cv2.imread(files[i])
        h, w, c = img.shape
        for scale in scales:
            if train_num >= max_patches:
                break
            Img = cv2.resize(img, (int(h * scale), int(w * scale)), interpolation=cv2.INTER_CUBIC)
            Img = np.expand_dims(Img[:, :, 0].copy(), 0)  # 使用灰度图
            Img = np.float32(normalize(Img))
            patches = Im2Patch(Img, win=patch_size, stride=stride)

            for n in range(patches.shape[3]):
                if train_num >= max_patches:
                    break
                data = patches[:, :, :, n].copy()
                h5f.create_dataset(str(train_num), data=data)
                train_num += 1

                # 数据增强
                for m in range(aug_times - 1):
                    if train_num >= max_patches:
                        break
                    data_aug = data_augmentation(data, np.random.randint(1, 8))
                    h5f.create_dataset(str(train_num) + "_aug_%d" % (m + 1), data=data_aug)
                    train_num += 1

    h5f.close()
    print(f'Training set generated: {train_num} patches saved to train_subset_15000.h5')

    # 验证集处理（保持不变）
    print('\nProcessing validation data...')
    files = glob.glob(os.path.join(data_path, 'Set12', '*.png'))
    files.sort()
    h5f = h5py.File('val.h5', 'w')
    val_num = 0
    for file in files:
        print(f"file: {file}")
        img = cv2.imread(file)
        img = np.expand_dims(img[:, :, 0], 0)  # 灰度
        img = np.float32(normalize(img))
        h5f.create_dataset(str(val_num), data=img)
        val_num += 1
    h5f.close()
    print(f'Validation set generated: {val_num} images saved to val.h5')

if __name__ == '__main__':
    prepare_data(data_path='./data', patch_size=40, stride=10, max_patches=15000)
