import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as utils
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from dataset import Dataset
from models.model_dncnn import DnCNN
from models.model_gan import DnCNN_GAN
from models.model_transformer import DnCNNTransformer
from utils import weights_init_kaiming, batch_PSNR

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description="DnCNN Variants")
parser.add_argument("--batchSize", type=int, default=128, help="Training batch size")
parser.add_argument("--num_of_layers", type=int, default=17, help="Number of total layers")
parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
parser.add_argument("--milestone", type=int, default=30, help="When to decay learning rate")
parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
parser.add_argument("--outf", type=str, default="logs", help='log file path')
parser.add_argument("--val_noiseL", type=float, default=25, help='noise level used on validation set')
opt = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

all_psnr = {}
all_loss = {}

def train_model(net, name):
    print(f"\n=== Training model: {name} ===")
    net.apply(weights_init_kaiming)
    criterion = nn.MSELoss(reduction='sum')
    model = nn.DataParallel(net).to(device)
    criterion.to(device)
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)
    writer = SummaryWriter(log_dir=os.path.join(opt.outf, name))

    dataset_train = Dataset(train=True, file_path='train.h5')
    dataset_val = Dataset(train=False, file_path='val.h5')
    loader_train = DataLoader(dataset=dataset_train, batch_size=opt.batchSize, shuffle=True, num_workers=4)
    print(f"# of training samples: {len(dataset_train)}")

    step = 0
    psnr_list = []
    loss_list = []

    for epoch in range(opt.epochs):
        current_lr = opt.lr if epoch < opt.milestone else opt.lr / 10.
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr
        print(f"[{name}] Epoch {epoch+1}, LR: {current_lr:.6f}")

        model.train()
        for i, (img_noisy, img_clean) in enumerate(loader_train):
            img_noisy = img_noisy.to(device)
            img_clean = img_clean.to(device)

            optimizer.zero_grad()
            out_denoised = model(img_noisy)
            loss = criterion(out_denoised, img_clean) / (img_noisy.size(0) * 2)
            loss.backward()
            optimizer.step()

        # 验证
        psnr_val = 0
        model.eval()
        for k in range(len(dataset_val)):
            noisy_val, clean_val = dataset_val[k]
            noisy_val = noisy_val.unsqueeze(0).to(device)
            clean_val = clean_val.unsqueeze(0).to(device)
            with torch.no_grad():
                out_val = torch.clamp(model(noisy_val), 0., 1.)
                psnr_val += batch_PSNR(out_val, clean_val, 1.)
        psnr_val /= len(dataset_val)
        psnr_list.append(psnr_val)
        loss_list.append(loss.item())

        print(f"[{name}] Validation PSNR: {psnr_val:.4f}")
        writer.add_scalar('PSNR_val', psnr_val, epoch)
        writer.add_scalar('Loss', loss.item(), epoch)

        # 保存图像对比
        Img = utils.make_grid(img_clean.data, nrow=8, normalize=True, scale_each=True)
        Imgn = utils.make_grid(img_noisy.data, nrow=8, normalize=True, scale_each=True)
        Irecon = utils.make_grid(out_denoised.data, nrow=8, normalize=True, scale_each=True)
        utils.save_image(Img, f"{opt.outf}/{name}_epoch{epoch+1}_clean.png")
        utils.save_image(Imgn, f"{opt.outf}/{name}_epoch{epoch+1}_noisy.png")
        utils.save_image(Irecon, f"{opt.outf}/{name}_epoch{epoch+1}_recon.png")

        writer.add_image('clean', Img, epoch)
        writer.add_image('noisy', Imgn, epoch)
        writer.add_image('reconstructed', Irecon, epoch)

        # 保存模型
        torch.save(model.state_dict(), os.path.join(opt.outf, f'{name}_epoch{epoch+1}.pth'))

    all_psnr[name] = psnr_list
    all_loss[name] = loss_list

def plot_curve(data_dict, ylabel, filename):
    plt.figure()
    for name, values in data_dict.items():
        plt.plot(values, label=name)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(opt.outf, filename))
    plt.close()

if __name__ == "__main__":
    train_model(DnCNN(channels=1, num_of_layers=opt.num_of_layers), "DnCNN")
    train_model(DnCNN_GAN(channels=1), "DnCNN_GAN")
    train_model(DnCNNTransformer(channels=1), "DnCNN_Transformer")

    plot_curve(all_psnr, "PSNR", "psnr_comparison.png")
    plot_curve(all_loss, "Loss", "loss_comparison.png")
