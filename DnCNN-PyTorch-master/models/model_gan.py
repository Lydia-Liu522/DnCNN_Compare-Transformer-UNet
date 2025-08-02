# models/dncnn_gan.py
import torch
import torch.nn as nn
from models.model_dncnn import DnCNN



class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, 4, 1, 0),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.main(x)

class DnCNN_GAN(nn.Module):
    def __init__(self, channels=1, num_of_layers=17):
        super(DnCNN_GAN, self).__init__()
        self.generator = DnCNN(channels=channels, num_of_layers=num_of_layers)
        self.discriminator = Discriminator()

    def forward(self, x):
        out = self.generator(x)
        return out

    def discriminate(self, x):
        return self.discriminator(x)
