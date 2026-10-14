import os
import gc
import time
import logging
import traceback
import wandb
import argparse
import atexit
import torch
import numpy as np
import pandas as pd
from dotenv import load_dotenv

# Custom imports
from Src.datasets.visualization.drawing import drawing
from Src.signert.training.test_util import run_test_evaluation
from Src.signert.training.train_util import train_epoch
from Src.signert.training.evaluate_util import (
    get_df_stats,
    compute_accuracies_paper,
    evaluate,
)
from Src.signert import loaders
from Src.signert.training.utils import utils
from Src.datasets import data_loader_factory
from Src.datasets import data_utils

# Environment Settings
load_dotenv()
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["PYTORCH_USE_CUDA_DSA"] = "1"
os.environ["WANDB_API_KEY"] = os.getenv("WANDB_API_KEY")
PROJECT_WANDB = os.getenv("PROJECT_WANDB")
ENTITY = os.getenv("ENTITY")


# Set the WANDB directories
os.environ["WANDB_DIR"] = "/data/user/paper_2025/wandb_dir"
os.environ["WANDB_CACHE_DIR"] = "/data/user/paper_2025/wandb_dir"
os.environ["WANDB_ARTIFACT_DIR"] = "/data/user/paper_2025/wandb_dir"


# Torch Settings
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
torch.backends.cudnn.benchmark = True

# Global variables
is_finished = False


def finish_process():
    global is_finished
    """
    function to finish wandb if there is an error in the code or force stop
    """
    if is_finished:
        return None
    print("Finishing process")
    try:
        if args.use_wandb:
            print("Waiting for closing wandb.. ")
            time.sleep(30)
            print("Closing wandb.. ")
            wandb.finish()
            time.sleep(2)
            print("Wandb closed")
    except BaseException:
        print(traceback.format_exc())
    print("Cleaning memory.. ")
    gc.collect()
    torch.cuda.empty_cache()
    print("Memory cleaned")
    is_finished = True


atexit.register(finish_process)


def setup_logging(args, PATH_RESULTS="Results/"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(f"{PATH_RESULTS}/logs/" + args.experiment_name + ".log")
        ],
    )


def initialize_model(args, device):
    model, args = loaders.load_model.get_slr_model(args)
    optimizer = loaders.load_optimizer.get_optimizer(model, args)
    scheduler = loaders.load_scheduler.get_scheduler(optimizer, args)
    return model, optimizer, scheduler, args


def train(args):
    global is_finished
    PATH_RESULTS = "Results/"

    g = utils.set_seed(args)
    train_acc, val_acc = 0, 0
    top_val_acc = 0
    top_val_acc_meanw = 0
    top_val_loss_meanw = np.inf
    val_best_acc_meanw = -1
    no_improve_epochs = 0
    train_loss = np.inf
    is_best_loss_meanw = False
    df_merged = None
    run = None

    drawer = drawing(
        w=256,
        h=256,
        path_points="Data/connections_96.csv",
        PATH_RESULTS=PATH_RESULTS,
        radius=8,
        line_size=4,
        factor=2,
    )

    train_metric = utils.MetricCustom(window_size=80)
    val_metric = utils.MetricCustom(window_size=80)
    val_loss_metric = utils.MetricCustom(window_size=80)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    grad_scaler = torch.cuda.amp.GradScaler(enabled=True)

    args = utils.get_random_name(args)
    model_save_folder_path = utils.create_directories(args, PATH_RESULTS=PATH_RESULTS)
    setup_logging(args, PATH_RESULTS=PATH_RESULTS)

    slr_model, slr_optimizer, slr_scheduler, args = initialize_model(args, device)

    epoch_start = 1
    checkpoint = None
    if args.resume and os.path.exists(model_save_folder_path + "/checkpoint_model.pth"):
        slr_model, slr_optimizer, slr_scheduler, checkpoint = utils.resume_models(
            slr_model, slr_optimizer, slr_scheduler, model_save_folder_path, device
        )
        slr_model.to(device)
        epoch_start = checkpoint["epoch"] + 1
        top_val_acc = checkpoint.get("top_val_acc", 0)
        top_val_acc_meanw = checkpoint.get("top_val_acc_meanw", 0)
        top_val_loss_meanw = checkpoint.get("top_val_loss_meanw", 0)
        val_best_acc_meanw = checkpoint.get("val_best_acc_meanw", -1)
        no_improve_epochs = checkpoint.get("no_improve_epochs", no_improve_epochs)
        train_metric = checkpoint.get("train_metric", train_metric)
        val_metric = checkpoint.get("val_metric", val_metric)
        val_loss_metric = checkpoint.get("val_loss_metric", val_loss_metric)

        print("Resume:", val_loss_metric)
        print("val_loss_metric:", val_loss_metric.get())

    total_params, trainable_params, ratio = utils.get_trainable_params(slr_model)

    # Initialize step
    step = 0
    if args.use_wandb:
        run = utils.init_wandb(args, PROJECT_WANDB, ENTITY, checkpoint)
        # Log the parameters to wandb
        wandb.config.update(
            {
                "total_parameters": total_params,
                "trainable_parameters": trainable_params,
                "trainable_parameters_ratio": ratio,
            }
        )

        step = run.summary.get("_step")
        print("RUN WANDB step:", step)
        if step is None:
            step = (
                int(checkpoint.get("wandb_step", 0))
                if (args.resume and checkpoint is not None)
                else 0
            )

    # Load datasets and dataloaders
    factory = data_loader_factory.DataFactory(args, device=device, generator=g)
    (
        train_set,
        train_loader,
        val_set,
        val_loader,
        test_set,
        test_loader,
        class_weights,
    ) = factory.load_all()

    criterion = loaders.load_loss.get_loss(device, class_weights, args)

    data_utils.save_json(
        train_set.inv_dict_labels_dataset,
        os.path.join(model_save_folder_path, "inv_dict_labels_dataset.json"),
    )
    data_utils.save_json(
        train_set.dict_labels_dataset,
        os.path.join(model_save_folder_path, "dict_labels_dataset.json"),
    )

    print("WANDB step:", step)
    print("Starting " + args.experiment_name + "...\n\n")
    logging.info("Starting " + args.experiment_name + "...\n\n")

    print("*" * 50)
    print("args.train_augmentation:", args.train_augmentation)
    print("training_set_path   :", args.training_set_path)
    print("validation_set_path :", args.validation_set_path)
    print("epoch_start, args.epochs", epoch_start, args.epochs)
    print("epoch_start, args.epochs", epoch_start, args.epochs)
    print("args.model_name", args.model_name)
    print("args.script_run_model", args.script_run_model)
    print("step:", step)

    slr_model.train(True)
    slr_model.to(device)

    epoch = epoch_start
    current_lr = slr_optimizer.param_groups[0]["lr"]
    current_weight_decay = slr_optimizer.param_groups[0]["weight_decay"]

    log_values = {}
    for epoch in range(epoch_start, args.epochs + 1):

        is_best_loss_meanw = False
        start_time = time.time()

        current_lr = slr_optimizer.param_groups[0]["lr"]
        current_weight_decay = slr_optimizer.param_groups[0]["weight_decay"]

        slr_model.train(True)
        (
            train_acc,
            train_loss,
            train_acc_top5,
            train_stats,
            list_keypoints_instance_train,
            list_label_name_train,
        ) = train_epoch(
            slr_model,
            train_loader,
            criterion,
            slr_optimizer,
            device,
            clip_grad_max_norm=args.clip_grad_max_norm,
            epoch=epoch,
            args=args,
            grad_scaler=grad_scaler,
        )
        slr_model.train(False)

        train_acc_meanw = train_metric.update(train_acc)

        if val_loader:
            slr_model.train(False)

            val_acc_top5 = None
            (
                val_acc,
                val_loss,
                val_acc_top5,
                val_stats,
                list_keypoints_instance_val,
                list_label_name_val,
                perm_stats_dict_val,
            ) = evaluate(
                [slr_model],
                val_loader,
                criterion,
                device,
                prefix="val",
                epoch=epoch,
                args=args,
            )

            val_acc_meanw = val_metric.update(val_acc)
            val_loss_meanw = val_loss_metric.update(val_loss)

            if val_acc_meanw > val_best_acc_meanw:
                val_best_acc_meanw = val_acc_meanw
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

            if no_improve_epochs >= args.early_stopping_patience:
                print(
                    f"Early stopping! No improvement for {args.early_stopping_patience} consecutive epochs."
                )
                break  # Exit the training loop

        # Logs and Metrics

        df_train_stats = get_df_stats(train_set, train_stats, args.num_classes)
        df_val_stats = get_df_stats(val_set, val_stats, args.num_classes)
        log_paper_train = compute_accuracies_paper(df_train_stats, "train_")
        log_paper_val = compute_accuracies_paper(df_val_stats, "val_")
        df_train_stats = df_train_stats.add_prefix("train_")
        df_val_stats = df_val_stats.add_prefix("val_")

        df_merged = pd.merge(
            df_train_stats,
            df_val_stats,
            how="inner",
            left_on="train_gloss",
            right_on="val_gloss",
        )
        # Puedes eliminar la columna redundante después de la fusión
        df_merged.drop("val_gloss", axis=1, inplace=True)
        # Renombra las columnas para que solo quede el nombre "gloss"
        df_merged.rename(columns={"train_gloss": "gloss"}, inplace=True)

        total_time = time.time() - start_time

        if val_loader:

            if val_acc > top_val_acc:
                top_val_acc = val_acc
            if val_acc_meanw > top_val_acc_meanw:
                top_val_acc_meanw = val_acc_meanw
            if val_loss_meanw < top_val_loss_meanw:
                top_val_loss_meanw = val_loss_meanw
                is_best_loss_meanw = True

            current_weight_decay = slr_optimizer.param_groups[0]["weight_decay"]

            log_values = {
                "current_lr": current_lr,
                "current_weight_decay": current_weight_decay,
                "train_acc": train_acc,
                "train_loss": train_loss,
                "train_acc_top5": train_acc_top5,
                "train_acc_meanw": train_acc_meanw,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "val_acc_top5": val_acc_top5,
                "val_best_acc": top_val_acc,
                "val_acc_meanw": val_acc_meanw,
                "val_loss_meanw": val_loss_meanw,
                "top_val_loss_meanw": top_val_loss_meanw,
                "val_best_acc_meanw": val_best_acc_meanw,
                "epoch": epoch,
                "total_time": total_time,
            }

        if args.scheduler in ["steplr", "cosine"]:
            slr_scheduler.step()

        if args.scheduler in ["plateu"] and val_acc > 0:
            if val_loss is not None:
                slr_scheduler.step(val_acc)

        log_values.update(perm_stats_dict_val)
        log_values.update(log_paper_train)
        log_values.update(log_paper_val)

        if args.model_name in ["silt", "spoter", "silt_paper"] and hasattr(
            slr_model, "class_query"
        ):
            log_values["class_query_mean"] = slr_model.class_query.mean().item()
            log_values["class_query_std"] = slr_model.class_query.std().item()

        if (
            (epoch % args.draw_points_epoch == 0)
            and args.draw_points
            and hasattr(slr_model, "keypoint_attention_map")
            and True
        ):
            keypoint_attention_map = None
            keypoint_attention_map = slr_model.keypoint_attention_map.data

            list_images_train, filename_train = (
                drawer.get_video_frames_25_glosses_batch(
                    list_keypoints_instance_train,
                    list_label_name_train,
                    suffix="train",
                    save_gif=True,
                    keypoint_attention_map=keypoint_attention_map,
                    folder=model_save_folder_path + "/",
                )
            )
            if args.use_wandb:
                print("sending gif")
                wandb.log(
                    {"gloss_train_video": wandb.Video(filename_train, format="gif")},
                    step=step,
                )

            list_images_val, filename_val = drawer.get_video_frames_25_glosses_batch(
                list_keypoints_instance_val,
                list_label_name_val,
                suffix="val",
                save_gif=True,
                keypoint_attention_map=keypoint_attention_map,
                folder=model_save_folder_path + "/",
            )
            if args.use_wandb:
                print("sending gif")
                wandb.log(
                    {"gloss_val_video": wandb.Video(filename_val, format="gif")},
                    step=step,
                )

        # Save checkpoints if they are best in the current subset
        if args.save_checkpoints:
            utils.save_model(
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
                checkpoint_path=os.path.join(
                    model_save_folder_path, "checkpoint_model.pth"
                ),
            )

            if is_best_loss_meanw:
                print("Saving best_loss_meanw model! step:", step)
                print(model_save_folder_path)
                utils.save_model(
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
                    checkpoint_path=os.path.join(
                        model_save_folder_path, "checkpoint_best_loss_model_meanw.pth"
                    ),
                )
                df_merged.to_csv(
                    model_save_folder_path + "/df_merged_best_loss_meanw.csv",
                    index=False,
                )

            if epoch % 500 == 0 and args.use_wandb:
                print("Sending TABLE best model to wandb!")
                df_merged = pd.read_csv(
                    model_save_folder_path + "/df_merged_best_loss_meanw.csv"
                )
                log_values["Compare_table_stats"] = wandb.Table(dataframe=df_merged)
                print("Sending artifact best model to wandb!")
                artifact = wandb.Artifact(
                    f"checkpoint_best_loss_model_meanw_{run.id}.pth", type="model"
                )
                artifact.add_file(
                    model_save_folder_path + "/checkpoint_best_loss_model_meanw.pth"
                )
                run.log_artifact(artifact).wait()
                version = artifact.version
                print("version model in wandb:", version)

        if val_loader:
            if args.use_wandb:
                wandb.log(log_values, step=step)
                step += 1

    if epoch_start >= args.epochs:
        step += 2

    step -= 1

    print("TEST step:", step)
    print("Saving last model ", model_save_folder_path + "/checkpoint_model.pth")

    utils.save_model(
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
        checkpoint_path=os.path.join(model_save_folder_path, "checkpoint_model.pth"),
    )
    ###################################
    if test_loader is not None:

        log_values = run_test_evaluation(
            "checkpoint_best_loss_model_meanw.pth",
            "test_loss",
            model_save_folder_path,
            device,
            args,
            test_loader,
            test_set,
            df_merged,
            criterion,
            epoch,
            run,
            log_values,
            drawer,
            step,
            flag_draw=False,
            flag_permutation=True,
            use_windows=False if args.model_name in ["pose_tgcn", "pose_tgcn_v2"] else True,
        )

    # Persist the final metric dict to disk so results survive without wandb.
    data_utils.save_json(
        {k: v for k, v in log_values.items() if isinstance(v, (int, float, str, list))},
        os.path.join(model_save_folder_path, "final_metrics.json"),
    )

    if args.use_wandb:
        wandb.log(log_values, step=step)

    print("sending last table and model")

    if args.use_wandb:
        print("Sending last table and model")

        df_merged = pd.read_csv(
            model_save_folder_path + "/df_merged_best_loss_meanw.csv"
        )
        log_values["Compare_table_stats"] = wandb.Table(dataframe=df_merged)
        wandb.log(log_values, step=step)

        print("Sending artifact best model to wandb!")
        artifact = wandb.Artifact(
            f"checkpoint_best_loss_model_meanw_{run.id}.pth", type="model"
        )
        artifact.add_file(
            model_save_folder_path + "/checkpoint_best_loss_model_meanw.pth"
        )
        run.log_artifact(artifact)

    finish_process()


if __name__ == "__main__":
    from Src.signert.training.utils.parameters import get_default_args

    parser = argparse.ArgumentParser("", parents=[get_default_args()], add_help=False)
    args = parser.parse_args()

    train(args)
    print("Training finished")
