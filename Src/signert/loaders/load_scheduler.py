import torch.optim as optim


def get_scheduler(optimizer, args):
    if args.scheduler == "steplr":
        return optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9995)
    elif args.scheduler == "plateu":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.scheduler_factor,
            patience=args.scheduler_patience,
            threshold=0.0001,
            threshold_mode="rel",
            cooldown=0,
            min_lr=1e-5,
            eps=1e-8,
            verbose=False,
        )
    elif args.scheduler == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
    elif args.scheduler is None:
        return None
    else:
        raise ValueError(f"Unsupported scheduler: {args.scheduler}")
