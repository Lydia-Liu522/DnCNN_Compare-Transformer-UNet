# train_single.py
import os
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as utils
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from dataset import Dataset
from models.model_dncnn import DnCNN
from models.model_gan import DnCNN_GAN
from models.model_unet import UNet
from utils import weights_init_kaiming, batch_PSNR

# 设置 GPU
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 参数配置
parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True, help='DnCNN / DnCNN_GAN / DnCNN_Transformer')
parser.add_argument('--batchSize', type=int, default=128)
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--milestone', type=int, default=30)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--outf', type=str, default='logs')  # 输出目录
parser.add_argument('--trainfile', type=str, default='data/train.h5', help='Path to training h5 file')
opt = parser.parse_args()

# 获取模型函数
def get_model(name):
    if name == "DnCNN":
        return DnCNN(channels=1, num_of_layers=17)
    elif name == "DnCNN_GAN":
        return DnCNN_GAN(channels=1)
    # elif name == "DnCNN_Transformer":
    #     return DnCNNTransformer(channels=1)
    elif name == "Unet":
        return UNet(in_ch=1, out_ch=1)
    else:
        raise ValueError(f"Unknown model name: {name}")

# 训练函数
def train_model(name):
    print(f"\n=== Training model: {name} ===")
    net = get_model(name)
    net.apply(weights_init_kaiming)
    model = nn.DataParallel(net).to(device)
    criterion = nn.MSELoss(reduction='sum').to(device)
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)
    writer = SummaryWriter(log_dir=os.path.join(opt.outf, name))

    dataset_train = Dataset(train=True, file_path='train.h5')
    # dataset_train = Dataset(train=True, file_path=opt.trainfile)
    dataset_val = Dataset(train=False, file_path='val.h5')
    loader_train = DataLoader(dataset=dataset_train, batch_size=opt.batchSize, shuffle=True, num_workers=4)

    print(f"# of training samples: {len(dataset_train)}")

    psnr_list = []
    loss_list = []

    for epoch in range(opt.epochs):
        current_lr = opt.lr if epoch < opt.milestone else opt.lr / 10.
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr
        print(f"[{name}] Epoch {epoch+1}/{opt.epochs}, LR: {current_lr:.6f}")

        model.train()
        epoch_loss = 0
        for i, (img_noisy, img_clean) in enumerate(loader_train):
            img_noisy = img_noisy.to(device)
            img_clean = img_clean.to(device)

            optimizer.zero_grad()
            out_denoised = model(img_noisy)
            loss = criterion(out_denoised, img_clean) / (img_noisy.size(0) * 2)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        loss_avg = epoch_loss / len(loader_train)
        loss_list.append(loss_avg)

        # 验证阶段
        model.eval()
        psnr_val = 0
        with torch.no_grad():
            for k in range(len(dataset_val)):
                noisy_val, clean_val = dataset_val[k]
                noisy_val = noisy_val.unsqueeze(0).to(device)
                clean_val = clean_val.unsqueeze(0).to(device)
                out_val = torch.clamp(model(noisy_val), 0., 1.)
                psnr_val += batch_PSNR(out_val, clean_val, 1.)
        psnr_val /= len(dataset_val)
        psnr_list.append(psnr_val)

        print(f"[{name}] Epoch {epoch+1}, Loss: {loss_avg:.4f}, Val PSNR: {psnr_val:.4f}")
        writer.add_scalar('Loss', loss_avg, epoch)
        writer.add_scalar('PSNR_val', psnr_val, epoch)

        # 保存可视化图像
        if epoch % 5 == 0 or epoch == opt.epochs - 1:
            utils.save_image(img_clean, f"{opt.outf}/{name}_epoch{epoch+1}_clean.png")
            utils.save_image(img_noisy, f"{opt.outf}/{name}_epoch{epoch+1}_noisy.png")
            utils.save_image(out_denoised, f"{opt.outf}/{name}_epoch{epoch+1}_recon.png")

        # 保存模型
        torch.save(model.state_dict(), os.path.join(opt.outf, f'{name}_epoch{epoch+1}.pth'))

    # 保存结果曲线
    with open(os.path.join(opt.outf, f"{name}_psnr.json"), 'w') as f:
        json.dump(psnr_list, f)
    with open(os.path.join(opt.outf, f"{name}_loss.json"), 'w') as f:
        json.dump(loss_list, f)

    print(f"\nTraining for {name} complete. Models and logs saved in {opt.outf}/")

if __name__ == '__main__':
    train_model(opt.model)
