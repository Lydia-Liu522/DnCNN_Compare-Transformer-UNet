import json
import os
import matplotlib.pyplot as plt

def load_metric_list(path):
    with open(path, 'r') as f:
        metric_list = json.load(f)
    return list(range(1, len(metric_list)+1)), metric_list  # epoch list, metric list

def plot_curve(log_paths, labels, ylabel, title, save_path):
    plt.figure(figsize=(8,6))
    for path, label in zip(log_paths, labels):
        epochs, values = load_metric_list(path)
        plt.plot(epochs, values, label=label)
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f'{title} 已保存至: {save_path}')
    plt.close()

if __name__ == '__main__':
    log_dir = 'logs'
    save_dir = 'results'
    os.makedirs(save_dir, exist_ok=True)

    models = ['DnCNN', 'DnCNN_GAN', 'Unet']
    labels = ['DnCNN', 'DnCNN-GAN', 'DnCNN-UNet']

    # Loss 曲线
    loss_files = [os.path.join(log_dir, f'{m}_loss.json') for m in models]
    plot_curve(loss_files, labels, ylabel='Loss', title='Training Loss Curve',
               save_path=os.path.join(save_dir, 'loss_curve.png'))

    # PSNR 曲线
    psnr_files = [os.path.join(log_dir, f'{m}_psnr.json') for m in models]
    plot_curve(psnr_files, labels, ylabel='PSNR (dB)', title='Validation PSNR Curve',
               save_path=os.path.join(save_dir, 'psnr_curve.png'))
