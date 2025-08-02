import h5py
import random

original_file = 'train.h5'  # 原始大文件
subset_file = 'train_subset_8000.h5'  # 新的子集文件

with h5py.File(original_file, 'r') as h5f_orig:
    keys = list(h5f_orig.keys())
    print(f"Total samples in original train.h5: {len(keys)}")

    # 如果样本数量不足8000会报错
    assert len(keys) >= 8000, "原始train.h5样本数不足8000！"

    # 随机采样8000个键
    subset_keys = random.sample(keys, 8000)

    # 创建新的h5文件并写入子集样本
    with h5py.File(subset_file, 'w') as h5f_subset:
        for key in subset_keys:
            h5f_subset.create_dataset(key, data=h5f_orig[key][:])

print("✅ 子集 train_subset_8000.h5 创建完成！")
