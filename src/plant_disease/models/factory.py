from torch import nn
from torchvision import models

ARCHS = ("baseline_cnn", "efficientnet_b0", "resnet50")


def build_model(architecture, num_classes=38, pretrained=False):
    weights = "DEFAULT" if pretrained else None
    if architecture == "baseline_cnn":
        layers = []
        for i, (a, b) in enumerate(zip([3, 32, 64, 128], [32, 64, 128, 256])):
            layers.extend(
                [
                    nn.Conv2d(
                        a, b, 3, stride=2 if i == 0 else 1, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(b),
                    nn.ReLU(),
                ]
            )
            if i < 3:
                layers.append(nn.MaxPool2d(2))
        return nn.Sequential(
            nn.Sequential(*layers),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )
    if architecture == "efficientnet_b0":
        net = models.efficientnet_b0(weights=weights)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
    elif architecture == "resnet50":
        net = models.resnet50(weights=weights)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    else:
        raise ValueError(architecture)
    return net


def target(net, arch):
    if arch == "baseline_cnn":
        return net[0]
    if arch == "efficientnet_b0":
        return net.features[-1]
    return net.layer4


def stage(net, arch, tune):
    if arch == "baseline_cnn":
        net.train()
        return
    net.eval().requires_grad_(False)
    head = net.fc if arch == "resnet50" else net.classifier
    head.train().requires_grad_(True)
    if tune:
        block = net.layer4 if arch == "resnet50" else net.features[-3:]
        block.train().requires_grad_(True)
