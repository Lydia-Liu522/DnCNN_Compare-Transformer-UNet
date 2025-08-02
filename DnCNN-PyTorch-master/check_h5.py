import h5py

with h5py.File('val.h5', 'r') as hf:
    print(hf['0'])  # 试试打印第一个key的内容

