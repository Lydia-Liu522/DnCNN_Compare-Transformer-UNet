import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, ff_expansion=2, dropout=0.1):
        super(TransformerBlock, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_expansion),
            nn.ReLU(inplace=True),
            nn.Linear(dim * ff_expansion, dim)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Self-attention
        attn_out, _ = self.attn(x, x, x)
        x = x + self.dropout(attn_out)
        x = self.norm1(x)
        # Feed-forward
        ff_out = self.ff(x)
        x = x + self.dropout(ff_out)
        x = self.norm2(x)
        return x


class DnCNNTransformer(nn.Module):
    def __init__(self, channels=1, num_of_layers=17):
        super(DnCNNTransformer, self).__init__()
        kernel_size = 3
        padding = 1
        features = 64

        layers = [
            nn.Conv2d(in_channels=channels, out_channels=features, kernel_size=kernel_size, padding=padding, bias=False),
            nn.ReLU(inplace=True)
        ]
        for _ in range(num_of_layers - 2):
            layers.append(nn.Conv2d(in_channels=features, out_channels=features, kernel_size=kernel_size, padding=padding, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_channels=features, out_channels=channels, kernel_size=kernel_size, padding=padding, bias=False))

        self.dncnn = nn.Sequential(*layers)

        # Transformer block in the middle
        self.transformer = TransformerBlock(dim=64, num_heads=4)

    def forward(self, x):
        out = self.dncnn[0](x)
        out = self.dncnn[1](out)

        B, C, H, W = out.shape
        out_flat = out.view(B, C, -1).permute(0, 2, 1)  # (B, H*W, C)
        out_flat = self.transformer(out_flat)
        out = out_flat.permute(0, 2, 1).view(B, C, H, W)

        for layer in self.dncnn[2:]:
            out = layer(out)

        return x - out  # residual learning
