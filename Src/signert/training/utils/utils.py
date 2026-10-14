import traceback
import logging
import torch
import wandb
import hashlib
import os
import json
import random
import string
from pathlib import Path


from collections import deque
import numpy as np


import torch
import logging
import os


def get_trainable_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = trainable_params / total_params
    print("#" * 10)
    print(f"Total Parameters           : {total_params}")
    print(f"Trainable Parameters       : {trainable_params}")
    print(f"Trainable Parameters Ratio : {ratio:.4f}")
    print("#" * 10)
    return total_params, trainable_params, ratio


def save_model(
    slr_model,
    slr_optimizer,
    slr_scheduler,
    epoch,
    train_loss,
    current_lr,
    current_weight_decay,
    top_val_acc,
    args,
    run,
    top_val_acc_meanw,
    top_val_loss_meanw,
    no_improve_epochs,
    train_metric,
    val_metric,
    val_loss_metric,
    checkpoint_path,
):
    checkpoint_dict = {
        "epoch": epoch,
        "model_state_dict": slr_model.state_dict(),
        "optimizer_state_dict": slr_optimizer.state_dict(),
        "loss": train_loss,
        "current_lr": current_lr,
        "slr_scheduler_state_dict": slr_scheduler.state_dict(),
        "current_weight_decay": current_weight_decay,
        "top_val_acc": top_val_acc,
        "top_val_acc_meanw": top_val_acc_meanw,
        "top_val_loss_meanw": top_val_loss_meanw,
        "no_improve_epochs": no_improve_epochs,
        "train_metric": train_metric,
        "val_metric": val_metric,
        "val_loss_metric": val_loss_metric,
    }

    if args.use_wandb and run is not None:
        wandb_id = getattr(run, "id", None)
        wandb_step = run.summary.get("_step") if hasattr(run, "summary") else None
        checkpoint_dict.update({"wandb": wandb_id, "wandb_step": wandb_step})

    torch.save(checkpoint_dict, checkpoint_path)
    logging.info(f"Checkpoint guardado en: {checkpoint_path}")


def init_wandb(args, PROJECT_WANDB, ENTITY, checkpoint):
    print("Reconfiguration")
    if args.tag_wandb != "":
        if "," in args.tag_wandb:
            tag_wandb = args.tag_wandb.split(",")
        elif "-" in args.tag_wandb:
            tag_wandb = args.tag_wandb.split("-")

        else:
            tag_wandb = [args.tag_wandb]
    else:
        tag_wandb = ["2025_paper2024"]
    # MARK: TRAINING PREPARATION AND MODULES
    run = wandb.init(
        project=PROJECT_WANDB,
        entity=ENTITY,
        config=args,
        name=args.experiment_name,
        job_type="model-training",
        allow_val_change=True,
        save_code=True,
        # settings=wandb.Settings(start_method="fork"),
        resume="must" if (args.resume and checkpoint is not None) else None,
        id=checkpoint["wandb"] if (args.resume and checkpoint is not None) else None,
        tags=tag_wandb,
    )
    return run


def resume_models(
    slr_model, slr_optimizer, slr_scheduler, model_save_folder_path, device
):
    checkpoint = None
    try:
        path_model = model_save_folder_path + "/checkpoint_model.pth"
        print("RESUME MODEL 1: Load weights")
        print("path_model:", path_model)
        checkpoint = torch.load(path_model)
    except BaseException:
        print(traceback.format_exc())
        path_model = model_save_folder_path + "/checkpoint_best_model.pth"
        print("RESUME MODEL 2: Load weights")
        print("path_model:", path_model)
        checkpoint = torch.load(path_model)
    # print("lr      :",checkpoint["lr"])
    print("epoch   :", checkpoint["epoch"])
    # for key in checkpoint['model_state_dict'].keys():
    #    print(key)
    slr_model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    slr_model.to(device)
    print("RESUME MODEL : Load optimizer")
    try:
        slr_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    except BaseException:
        print(
            "ERROR : slr_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])"
        )
    try:
        slr_scheduler.load_state_dict(checkpoint["slr_scheduler_state_dict"])
    except BaseException:
        print(
            "ERROR: slr_scheduler.load_state_dict(checkpoint['slr_scheduler_state_dict'])"
        )

    # Ensure optimizer state is on the same device as model
    device = next(slr_model.parameters()).device
    for state in slr_optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)

    return slr_model, slr_optimizer, slr_scheduler, checkpoint


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    g = torch.Generator()
    g.manual_seed(args.seed)
    return g


class MetricCustom:
    def __init__(self, window_size):
        self.window_size = window_size
        self.values = deque(maxlen=window_size)

    def update(self, value):
        self.values.append(value)
        return self.get()

    def get(self):
        if len(self.values) > 0:
            return sum(self.values) / len(self.values)
        else:
            return 0.0


def create_directories(args, PATH_RESULTS="Results/"):

    # Ensure that the path for checkpointing and for images both exist
    Path(f"{PATH_RESULTS}").mkdir(parents=True, exist_ok=True)

    Path(f"{PATH_RESULTS}checkpoints/" + args.experiment_name + "/").mkdir(
        parents=True, exist_ok=True
    )
    Path(
        f"{PATH_RESULTS}checkpoints/"
        + args.experiment_name
        + "/"
        + args.training_set_path.split("/")[-1].split(".")[0]
        + "/"
    ).mkdir(parents=True, exist_ok=True)
    Path(
        f"{PATH_RESULTS}checkpoints/"
        + args.experiment_name
        + "/"
        + args.training_set_path.split("/")[-1].split(".")[0]
        + "/"
        + args.models_random_name
        + "/"
    ).mkdir(parents=True, exist_ok=True)
    Path(f"{PATH_RESULTS}logs/").mkdir(parents=True, exist_ok=True)
    Path(f"{PATH_RESULTS}images/metrics/").mkdir(parents=True, exist_ok=True)
    Path(f"{PATH_RESULTS}images/histograms/").mkdir(parents=True, exist_ok=True)
    Path(f"{PATH_RESULTS}images/keypoints/").mkdir(parents=True, exist_ok=True)

    model_save_folder_path = os.path.join(
        f"{PATH_RESULTS}checkpoints/" + args.experiment_name,
        args.training_set_path.split("/")[-1].split(".")[0],
        args.models_random_name,
    )
    return model_save_folder_path


def generate_string(longitud):
    caracteres = string.ascii_letters + string.digits
    cadena = "".join(random.choice(caracteres) for i in range(longitud))

    return cadena


def get_random_name(args):
    if args.models_random_name == "":
        # args.models_random_name = generate_string(10)

        # early_stopping_patience:    values: [2000]
        # epochs:    values: [20000]

        key_parts = []
        for k, v in vars(args).items():
            if k == "early_stopping_patience":
                v = 1000
            if k == "scheduler_patience":
                v = 50
            if k == "epochs":
                v = 20000
            if k == "device":
                v = 0
            if k == "draw_points":
                v = 0
            if k == "draw_points_epoch":
                v = 200
            if k == "tag_wandb":
                v = "wandb"
            if k == "use_mixup" and v == 0:
                continue
            if k in ["resume"]:
                pass
            else:
                key_parts.append(f"{k}_{v}")

        key = "".join(key_parts)
        # Crear hash final
        hash_object = hashlib.md5(key.encode())
        models_random_name = hash_object.hexdigest()[:8]

        print(models_random_name)
        args.models_random_name = models_random_name

    args.models_random_name += (
        "-"
        + str(args.hidden_dim)
        + "-"
        + str(args.num_heads)
        + "-"
        + str(args.num_layers_1)
        + "-"
    )
    args.models_random_name += (
        str(args.num_layers_2)
        + "-"
        + str(args.dim_feedforward_encoder)
        + "-"
        + str(args.dim_feedforward_decoder)
    )

    return args


# ⚙️ Parameters
class Parameters:
    def __init__(self, config_dict):
        self._params = {}
        for key, val in config_dict.items():
            self._params[key] = val["value"]
            setattr(self, key, val["value"])

    def __getitem__(self, key):
        return self._params[key]


def get_parameters(path):
    with open(path, "r") as f:
        config = json.load(f)
    return Parameters(config)
