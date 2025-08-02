import os
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

def add_gaussian_noise(img, sigma=25):
    noise = np.random.normal(0, sigma / 255.0, img.shape).astype(np.float32)
    noisy_img = img + noise
    noisy_img = np.clip(noisy_img, 0., 1.)
    return noisy_img

def load_image(filepath):
    img = Image.open(filepath).convert('L')
    transform = transforms.ToTensor()
    return transform(img)  # [C,H,W]

def save_images(orig, noisy, denoised, save_dir, name):
    os.makedirs(save_dir, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(12,4))
    axs[0].imshow(orig.squeeze(), cmap='gray')
    axs[0].set_title('Original')
    axs[0].axis('off')

    axs[1].imshow(noisy.squeeze(), cmap='gray')
    axs[1].set_title('Noisy')
    axs[1].axis('off')

    axs[2].imshow(denoised.squeeze(), cmap='gray')
    axs[2].set_title('Denoised')
    axs[2].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{name}.png'))
    plt.close()

def remove_module_prefix(state_dict):
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace('module.', '')
        new_state_dict[name] = v
    return new_state_dict

def test_model_on_folder(model, device, folder_path, save_dir, sigma=25):
    model.eval()
    img_names = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.bmp'))]
    for name in img_names:
        img_path = os.path.join(folder_path, name)
        img = load_image(img_path).to(device)  # [C,H,W]
        img = img.unsqueeze(0)  # [1,C,H,W]

        noisy = add_gaussian_noise(img.cpu().numpy(), sigma)
        noisy_tensor = torch.tensor(noisy).to(device).float()

        with torch.no_grad():
            output = model(noisy_tensor)

        # 如果模型是残差结构，请改成 noisy_tensor - output
        denoised = output.cpu().squeeze().numpy()
        orig = img.cpu().squeeze().numpy()
        noisy = noisy_tensor.cpu().squeeze().numpy()

        save_images(orig, noisy, denoised, save_dir, os.path.splitext(name)[0])
    print(f"测试完成，结果保存在 {save_dir}")

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    from models.model_dncnn import DnCNN
    from models.model_gan import DnCNN_GAN
    from models.model_unet import UNet
    
    model_dncnn = DnCNN(channels=1).to(device)
    model_gan = DnCNN_GAN(channels=1).to(device)
    model_unet = UNet(in_ch=1, out_ch=1).to(device)

    model_dncnn.load_state_dict(remove_module_prefix(torch.load('logs/DnCNN_epoch50.pth', map_location=device)))
    model_gan.load_state_dict(remove_module_prefix(torch.load('logs/DnCNN_GAN_epoch50.pth', map_location=device)))
    model_unet.load_state_dict(remove_module_prefix(torch.load('logs/Unet_epoch50.pth', map_location=device)))
    
    folder_path = 'data/Set12'
    test_model_on_folder(model_dncnn, device, folder_path, 'results/test_results/DnCNN')
    test_model_on_folder(model_gan, device, folder_path, 'results/test_results/DnCNN-GAN')
    test_model_on_folder(model_unet, device, folder_path, 'results/test_results/DnCNN-UNet')
