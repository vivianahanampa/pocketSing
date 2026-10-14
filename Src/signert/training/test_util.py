import torch
import wandb

from Src.signert.training.evaluate_util import (
    get_df_stats,
    compute_accuracies_paper,
    evaluate,
)

from Src.signert import loaders
import pandas as pd


def run_test_evaluation(
    model_name,
    prefix,
    model_save_folder_path,
    device,
    args,
    eval_loader,
    eval_set,
    df_merged,
    criterion,
    epoch,
    run,
    log_values,
    drawer,
    step,
    flag_draw,
    flag_permutation=False,
    use_windows=True,
    weights=None,
):

    slr_model_loaded, _ = loaders.load_model.get_slr_model(args)
    # slr_model.positional_encoder = PositionalEncoding(slr_model.hidden_dim, max_len=2000)
    checkpoint_loaded = torch.load(
        model_save_folder_path + f"/{model_name}", map_location=device
    )  # ,weights_only=False)
    slr_model_loaded.load_state_dict(
        checkpoint_loaded["model_state_dict"], strict=False
    )
    slr_model_loaded.to(device)
    slr_model_loaded.eval()  # Modo evaluación

    # Test evaluation using the best model
    # val_acc, val_loss, val_acc_top5, val_stats,list_keypoints_instance_val,list_label_name_val,perm_stats_dict_val = evaluate([slr_model], val_loader, criterion, device,prefix="val",epoch=epoch,args=args)

    (
        test_acc,
        test_loss,
        test_acc_top5,
        test_stats,
        list_keypoints_instance_test,
        list_label_name_test,
        perm_stats_dict_test,
    ) = evaluate(
        [slr_model_loaded],
        eval_loader,
        criterion,
        device,
        epoch=epoch,
        args=args,
        prefix=prefix,
        flag_permutation=flag_permutation,
        use_windows=use_windows,
        weights=weights,
    )
    df_test_stats = get_df_stats(eval_set, test_stats, args.num_classes)
    log_paper_test = compute_accuracies_paper(df_test_stats, f"{prefix}_")
    df_test_stats = df_test_stats.add_prefix(f"{prefix}_")
    log_values_test = {
        f"{prefix}_acc": test_acc,
        f"{prefix}_loss": test_loss,
        f"{prefix}_top5_acc": test_acc_top5,
    }

    if df_merged is not None:
        df_merged_test = pd.merge(
            df_merged,
            df_test_stats,
            how="inner",
            left_on="gloss",
            right_on=f"{prefix}_gloss",
        )
        df_merged_test.drop(f"{prefix}_gloss", axis=1, inplace=True)
        df_merged_test.to_csv(
            model_save_folder_path + f"/df_merged_best_{prefix}.csv", index=False
        )
        df_merged_test = pd.read_csv(
            model_save_folder_path + f"/df_merged_best_{prefix}.csv"
        )
        if args.use_wandb:
            print("Sending TABLE best test model to wandb!")
            log_values_test[f"Compare_table_stats_{prefix}"] = wandb.Table(
                dataframe=df_merged_test
            )
            print("Sending artifact best test model to wandb!")
            artifact = wandb.Artifact(f"best-{prefix}_model_{run.id}.pth", type="model")
            artifact.add_file(model_save_folder_path + f"/{model_name}")
            run.log_artifact(artifact).wait()
            version = artifact.version
            print("version model in wandb:", version)

    log_values_test.update(perm_stats_dict_test)
    log_values_test.update(log_paper_test)

    log_values.update(log_values_test)

    if (
        flag_draw
        and args.draw_points
        and hasattr(slr_model_loaded, "keypoint_attention_map")
    ):
        keypoint_attention_map = slr_model_loaded.keypoint_attention_map.data
        _, filename_test = drawer.get_video_frames_25_glosses_batch(
            list_keypoints_instance_test,
            list_label_name_test,
            suffix=prefix,
            save_gif=True,
            keypoint_attention_map=keypoint_attention_map,
            folder=model_save_folder_path + "/",
        )
        if args.use_wandb:
            print("sending gif")
            wandb.log(
                {f"gloss_{prefix}_video": wandb.Video(filename_test, format="gif")},
                step=step,
            )

    log_values.update(log_values_test)

    return log_values
