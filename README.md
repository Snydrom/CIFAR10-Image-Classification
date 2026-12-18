# ResNet9 for CIFAR-10 (PyTorch) — 94% test accuracy

A compact 9-layer residual network trained from scratch on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). This repo shares the trained weights as a PyTorch `state_dict`, so you can load the model and classify images in a few lines.

| | |
|---|---|
| **Test accuracy** | **~94%** (CIFAR-10 test set, 10,000 images) |
| **Parameters** | 6.57 M |
| **Weights file** | `Image_Classification_weight.pth` — 25 MB, float32 `state_dict` |
| **Input** | 3 × 32 × 32 RGB, normalized (see below) |
| **Classes** | plane, car, bird, cat, deer, dog, frog, horse, ship, truck |
| **Training** | 30 epochs, SGD + OneCycleLR, label smoothing, mixed precision |

## Example predictions

![Cat predicted with 94.3% confidence](assets/CIFAR10-1.png)
![Ship predicted with 71.7% confidence](assets/CIFAR10-2.png)
![Horse predicted with 62.8% confidence](assets/CIFAR10-3.png)

## Quick start

### 1. Install

```bash
pip install torch torchvision pillow
```

### 2. Get the code and weights

```bash
git clone https://github.com/Snydrom/CIFAR10-Image-Classification.git
cd CIFAR10-Image-Classification
```

### 3. Classify an image

```python
import torch
import torchvision.transforms as T
from PIL import Image

from model import ResNet9

CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

model = ResNet9()
state_dict = torch.load("Image_Classification_weight.pth", map_location="cpu", weights_only=True)
model.load_state_dict(state_dict)
model.eval()

transform = T.Compose([
    T.Resize((32, 32)),
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

image = transform(Image.open("your_image.jpg").convert("RGB")).unsqueeze(0)  # (1, 3, 32, 32)

with torch.no_grad():
    probs = model(image).softmax(dim=1)[0]

top = probs.argmax().item()
print(f"Predicted: {CLASSES[top]} ({probs[top]:.1%})")
```

> **Note:** The weights were saved from a GPU. Keep `map_location="cpu"` if you load them on a CPU-only machine, or use `map_location="cuda"` to load them straight onto a GPU.

### 4. Reproduce the test accuracy

```python
import torch
import torchvision
import torchvision.transforms as T

from model import ResNet9

device = "cuda" if torch.cuda.is_available() else "cpu"

transform = T.Compose([
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
test_set = torchvision.datasets.CIFAR10(root="data", train=False, download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=512, num_workers=2)

model = ResNet9().to(device)
model.load_state_dict(torch.load("Image_Classification_weight.pth", map_location=device, weights_only=True))
model.eval()

correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        preds = model(images.to(device)).argmax(dim=1)
        correct += (preds == labels.to(device)).sum().item()

print(f"Test accuracy: {correct / len(test_set):.2%}")
```

## Model architecture

ResNet9 has 8 convolutional layers and 1 linear layer. Each `conv_bn` block is a 3×3 convolution (no bias, because BatchNorm makes it redundant), followed by BatchNorm and ReLU.

| Stage | Layers | Output shape |
|---|---|---|
| Prep | `conv_bn(3 → 64)` | 64 × 32 × 32 |
| Layer 1 | `conv_bn(64 → 128)` + MaxPool | 128 × 16 × 16 |
| Residual 1 | `x + conv_bn(conv_bn(x))` | 128 × 16 × 16 |
| Layer 2 | `conv_bn(128 → 256)` + MaxPool | 256 × 8 × 8 |
| Layer 3 | `conv_bn(256 → 512)` + MaxPool | 512 × 4 × 4 |
| Residual 2 | `x + conv_bn(conv_bn(x))` | 512 × 4 × 4 |
| Head | AdaptiveMaxPool → Flatten → Dropout(0.2) → Linear(512 → 10) | 10 |
| Output | logits × 0.125 | 10 |

> **About `logit_scale`:** The model multiplies its logits by a fixed `0.125`. This is a plain Python attribute rather than a learned parameter, so it is **not stored in the `.pth` file**. Load the weights into the exact class below. Without the scale, the predicted class stays the same but the softmax probabilities will be wrong.

<details>
<summary><b>Model definition (<code>model.py</code>)</summary>

```python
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
```

</details>

## Training

| Setting | Value |
|---|---|
| Dataset | CIFAR-10 training set (50,000 images) |
| Epochs | 30 |
| Batch size | 256 |
| Optimizer | SGD, Nesterov momentum 0.9, weight decay 5e-4 |
| LR schedule | `OneCycleLR`, `max_lr=0.1`, stepped every batch |
| Loss | Cross-entropy with label smoothing 0.1 |
| Precision | Mixed precision (`torch.autocast` + `GradScaler`) |
| Data augmentation | `RandomCrop(32, padding=4)`, `RandomHorizontalFlip()` |
| Normalization | mean `(0.4914, 0.4822, 0.4465)`, std `(0.2470, 0.2435, 0.2616)` |

```python
import torchvision.transforms as transforms

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
```

Augmentation is used only during training. At test time, images are just converted to a tensor and normalized.

<details>
<summary><b>Training loop</b></summary>

```python
import torch
import torch.nn as nn
import torch.optim as optim

epochs = 30
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=0.1, epochs=epochs, steps_per_epoch=len(loader["train"])
)
scaler = torch.amp.GradScaler()


def train(epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(loader["train"]):
        data, target = data.to(device), target.to(device)
        with torch.autocast(device_type="cuda"):
            loss = loss_fn(model(data), target)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
```

</details>

## Repository structure

```
.
├── README.md
├── model.py                          # ResNet9 definition
├── Image_Classification_weight.pth   # trained weights (state_dict)
└── assets/                           # example prediction figures
```
