import csv
import tqdm
import torch
import wandb
import pandas as pd
import torch.nn.functional as F
from sklearn.metrics import f1_score
from Src.signert.training import test_metrics


def generate_csv_result(run, model, dataloader, folder_path, meaning, device):

    model.train(False)

    submission = dict()
    trueLabels = dict()
    meaningLabels = dict()

    for i, data in enumerate(dataloader):
        inputs, labels, video_name = data

        inputs = inputs.squeeze(0).to(device)
        labels = labels.to(device, dtype=torch.long)
        outputs = model(inputs).expand(1, -1, -1)

        pred = int(torch.argmax(torch.nn.functional.softmax(outputs, dim=2)))
        trueLab = int(labels[0][0])

        submission[video_name] = pred
        trueLabels[video_name] = trueLab
        meaningLabels[video_name] = meaning[trueLab]

    diccionarios = [submission, trueLabels, meaningLabels]

    # Define the row names
    headers = ["videoName", "prediction", "trueLabel", "class"]

    full_path = folder_path + "/submission.csv"

    # create the csv and define the headers
    with open(full_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)

        # write the acummulated data
        for key in diccionarios[0].keys():
            row = [key[0]]
            for d in diccionarios:
                row.append(d[key])
            writer.writerow(row)

    # artifact = wandb.Artifact(f'predicciones_{run.id}.csv', type='dataset')
    # artifact.add_file(full_path)
    # run.log_artifact(artifact)
    wandb.save(full_path)


def compute_accuracies_paper(df_stats, prefix=""):
    total_correct = df_stats["n_success"].sum()
    total_top5_correct = df_stats["n_top5_success"].sum()
    total_samples = df_stats["n_total"].sum()

    top1_acc = total_correct / total_samples
    top5_acc = total_top5_correct / total_samples

    per_class_acc = df_stats["gloss_acc"].mean()
    per_class_top5_acc = df_stats["gloss_top5_acc"].mean()

    return {
        f"{prefix}Per-Inst Top-1": top1_acc,
        f"{prefix}Per-Inst Top-5": top5_acc,
        f"{prefix}Per-Class Top-1": per_class_acc,
        f"{prefix}Per-Class Top-5": per_class_top5_acc,
    }


def get_df_stats(data_set, stats, num_classes):
    stats = {
        data_set.inv_dict_labels_dataset[k]: v
        for k, v in stats.items()
        if k < num_classes
    }
    df_stats = pd.DataFrame(stats.items(), columns=["gloss", "n_success_n_total"])
    df_stats[["n_success", "n_top5_success", "n_total"]] = pd.DataFrame(
        df_stats["n_success_n_total"].tolist(), index=df_stats.index
    )
    df_stats.drop(columns=["n_success_n_total"], inplace=True)
    df_stats["gloss_acc"] = df_stats["n_success"] / df_stats["n_total"]
    df_stats["gloss_top5_acc"] = df_stats["n_top5_success"] / df_stats["n_total"]
    df_stats = df_stats.sort_values(by="gloss")
    return df_stats


def generate_csv_accuracy(df_stats, folder_path, name="/accuracy.csv"):

    full_path = folder_path + name
    df_stats.to_csv(full_path, index=False, encoding="utf-8")
    wandb.save(full_path)


def print_input_info(i, epoch, inputs_total):
    """Prints input statistics in the first iteration of the first epoch."""
    if i < 2 and epoch == 0:
        print("\nMax inputs:", torch.max(inputs_total[0]).item())
        print("Min inputs:", torch.min(inputs_total[0]).item())
        print("Std inputs:", torch.std(inputs_total[0]).item())


def angular_separation_loss(outputs, permuted_outputs, labels, margin=0.2):
    outputs_norm = F.normalize(outputs, dim=-1)  # [1, C]
    permuted_norm = F.normalize(permuted_outputs, dim=-1)  # [1, C]

    # Extraer directamente el logit angular de la clase correcta
    cos_sim_orig = outputs_norm[0, labels.item()]  # scalar
    cos_sim_perm = permuted_norm[0, labels.item()]  # scalar

    diff = cos_sim_perm + margin - cos_sim_orig
    loss = torch.clamp(diff, min=0.0)
    return loss


def entropy_loss(logits):
    probs = F.softmax(logits, dim=-1)
    return -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean()


def process_instance(list_slrt_model, criterion, inputs, masks, labels, weights=None):
    """Processes a single batch and returns the outputs and loss."""

    with torch.autocast(device_type="cuda", enabled=True):
        ensemble_outputs = []
        outputs_total = 0
        for idx, model in enumerate(list_slrt_model):
            model.eval()  # optional: ensure in eval mode
            outputs = model(inputs, masks)
            if weights is not None:
                outputs_total += outputs * weights[idx]
            else:
                ensemble_outputs.append(outputs)

        if weights is not None:
            outputs = outputs_total
        else:
            outputs = torch.stack(ensemble_outputs).mean(dim=0)  # [B, C] promedio
        loss = criterion(outputs, labels)
    return outputs, loss


def evaluate(
    list_slrt_model,
    dataloader,
    criterion,
    device,
    epoch=0,
    args=None,
    prefix="val",
    flag_permutation=False,
    use_windows=True,
    weights=None,
):
    """Runs one full evaluation epoch, computing loss and accuracy."""

    pred_correct, pred_top_5, pred_all = 0, 0, 0
    running_loss = 0.0
    stats = {i: [0, 0, 0] for i in range(2800)}

    labels_original, labels_predicted = [], []
    first_batch_inputs, first_batch_labels = None, None
    perm_stats_dict = {}
    perm_stats = []

    with torch.no_grad():
        with tqdm.tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"{prefix} Epoch {epoch + 1}:",
            bar_format="{desc:<18.23}{percentage:3.0f}%|{bar:20}{r_bar}",
        ) as tepoch:
            for i, data in enumerate(tepoch):
                inputs_total, masks_total, labels_total, videos_name_total, _ = data

                if i == 0:
                    first_batch_inputs, first_batch_labels = (
                        inputs_total,
                        videos_name_total,
                    )
                    first_batch_inputs = [
                        first_batch_inputs[i][~masks_total[i]]
                        for i in range(len(first_batch_inputs))
                    ]
                    # first_batch_labels = first_batch_labels.tolist()

                # print_input_info(i, epoch, inputs_total)
                inputs_total = inputs_total.to(device)
                masks_total = masks_total.to(device)
                labels_total = labels_total.to(device)

                masks_total = masks_total.to(torch.bool)

                outputs, loss = process_instance(
                    list_slrt_model,
                    criterion,
                    inputs_total,
                    masks_total,
                    labels_total,
                    weights=weights,
                )
                running_loss += loss.item()

                # --- PREDICTION SECTION (ahora batcheado) ---
                probs = torch.nn.functional.softmax(
                    outputs, dim=1
                )  # [batch, num_classes]
                preds_top1 = torch.argmax(probs, dim=1)  # [batch]
                preds_top5 = torch.topk(probs, k=5, dim=1).indices  # [batch, 5]

                labels_total = labels_total.squeeze().to(preds_top1.device)  # [batch]

                for idx in range(len(preds_top1)):
                    label_predicted = int(preds_top1[idx])
                    label_original = int(labels_total[idx])

                    # --- Update metrics ---
                    labels_predicted.append(label_predicted)
                    labels_original.append(label_original)

                    if label_predicted == label_original:
                        stats[label_original][0] += 1
                        pred_correct += 1

                    if label_original in preds_top5[idx].tolist():
                        stats[label_original][1] += 1
                        pred_top_5 += 1

                    stats[label_original][2] += 1
                    pred_all += 1

                # tqdm metrics
                tepoch.set_postfix(
                    m_loss=running_loss / pred_all, m_acc=pred_correct / pred_all
                )

                if flag_permutation:

                    perm_stats = test_metrics.permutate_metrics(
                        list_slrt_model,
                        inputs_total,
                        masks_total,
                        probs,
                        preds_top1,
                        prefix,
                        perm_stats,
                        use_windows,
                        weights=weights,
                    )

    # Compute final loss and accuracy
    pred_all = max(1, pred_all)  # Avoid division by zero
    val_loss = None if running_loss == 0 else running_loss / pred_all

    # Normalize permutation stats at specific epochs
    if flag_permutation:
        perm_stats_dict = test_metrics.normalize_permutation_stats(perm_stats, pred_all)

    val_acc = f1_score(
        labels_original, labels_predicted, average="micro", zero_division=0
    )

    return (
        val_acc,
        val_loss,
        (pred_top_5 / pred_all),
        stats,
        first_batch_inputs,
        first_batch_labels,
        perm_stats_dict,
    )
