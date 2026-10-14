import torch
import torch.nn as nn


def get_loss(device, class_weight, args):
    if args.loss_weighted_factor != 0:
        class_weight = torch.FloatTensor(class_weight).to(device)
        print("USING CLASS WEIGHT!")
        criterion = nn.CrossEntropyLoss(
            label_smoothing=args.label_smoothing, weight=class_weight, reduction="mean"
        )
    else:
        criterion = nn.CrossEntropyLoss(
            label_smoothing=args.label_smoothing, reduction="mean"
        )
    return criterion
