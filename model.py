import torch
import torch.nn as nn

def conv_bn(in_ch, out_ch, pool=False):
    layers = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),  # BN makes bias redundant
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class Residual(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(conv_bn(ch, ch), conv_bn(ch, ch))

    def forward(self, x):
        return x + self.block(x)


class ResNet9(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 64),                  # (64,  32 x 32)
            conv_bn(64, 128, pool=True),     # (128, 16 x 16)
            Residual(128),                   # (128, 16 x 16)
            conv_bn(128, 256, pool=True),    # (256,  8 x  8)
            conv_bn(256, 512, pool=True),    # (512,  4 x  4)
            Residual(512),                   # (512,  4 x  4)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),         # (512,  1 x  1)
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )
        self.logit_scale = 0.125

    def forward(self, x):
        return self.classifier(self.features(x)) * self.logit_scale
