"""Expression classes in model-index order and their original YOLO mapping.

Class order: anger, sadness, fear, happiness, neutrality.
YOLO mapping: 0->0, 6->1, 3->2, 4->3, 5->4.
"""

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


CLASS_NAMES = ["anger", "sadness", "fear", "happiness", "neutrality"]
NUM_CLASSES = 5
YOLO_TO_CLASS_INDEX = {0: 0, 6: 1, 3: 2, 4: 3, 5: 4}
STRESS_CLASSES = {"anger", "fear", "sadness"}


class ExpressionNet(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1
        )
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(1280, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


def build_param_groups(
    model,
    backbone_lr=1e-5,
    head_lr=2e-4,
    weight_decay=1e-4,
):
    return [
        {
            "params": model.features.parameters(),
            "lr": backbone_lr,
            "weight_decay": weight_decay,
        },
        {
            "params": model.head.parameters(),
            "lr": head_lr,
            "weight_decay": weight_decay,
        },
    ]


def predict(model, x):
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            probabilities = torch.softmax(model(x), dim=1)
            predicted_indices = probabilities.argmax(dim=1).tolist()
            class_names = [CLASS_NAMES[index] for index in predicted_indices]
            stress_flags = [name in STRESS_CLASSES for name in class_names]
        return class_names, probabilities, stress_flags
    finally:
        model.train(was_training)


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total, trainable
