import torch.nn.utils as nn_utils
import tqdm
import torch.nn.functional as F
from sklearn.metrics import f1_score
import numpy as np
import torch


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


def mixup_inputs_old(inputs, labels, alpha=0.4):
    """Aplica Mixup clásico sobre inputs y labels (antes del modelo)."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = inputs.size(0)
    index = torch.randperm(batch_size).to(inputs.device)

    mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
    labels_a, labels_b = labels, labels[index]
    # print("Ga")
    return mixed_inputs, labels_a, labels_b, lam


def mixup_inputs(inputs, labels, num_classes, alpha=0.4):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = inputs.size(0)
    index = torch.randperm(batch_size).to(inputs.device)

    inputs.min().item()
    inputs.max().item()
    # print()
    # print(f"Inputs before mixup min: {x1_min:.4f}, max: {x1_max:.4f}")

    mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
    labels_onehot = F.one_hot(labels, num_classes).float()
    mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[index]

    mixed_inputs.min().item()
    mixed_inputs.max().item()
    # print(f"Mixed before mixup min: {x1_min:.4f}, max: {x1_max:.4f}")

    return mixed_inputs, mixed_labels


def process_instance(
    model,
    criterion,
    inputs,
    masks,
    labels,
    use_mixup=False,
    alpha=0.4,
    num_classes=None,
):
    """Processes a single batch and returns the outputs and loss."""

    with torch.autocast(device_type="cuda", enabled=True):
        if use_mixup:
            inputs, mixed_labels = mixup_inputs(inputs, labels, num_classes, alpha)
            outputs = model(inputs, masks)
            loss = criterion(outputs, mixed_labels)  # soft-labels en float
        else:
            outputs = model(inputs, masks)
            loss = criterion(outputs, labels)

    return outputs, loss


def update_optimizer(model, optimizer, grad_scaler, clip_grad_max_norm, lr_scheduler):
    """Performs gradient update with AMP, including gradient clipping."""
    if grad_scaler:
        grad_scaler.unscale_(optimizer)  # Unscale gradients before clipping

    nn_utils.clip_grad_norm_(model.parameters(), clip_grad_max_norm)

    if grad_scaler:
        grad_scaler.step(optimizer)  # Step and automatically handle NaN/infs
        grad_scaler.update()  # Update scaling factor
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)  # Always reset gradients
    if lr_scheduler:
        lr_scheduler.step()


def train_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    clip_grad_max_norm=0.5,
    epoch=0,
    args=None,
    grad_scaler=None,
    lr_scheduler=None,
):
    """Runs one full training epoch with optimized performance."""

    accumulated_loss, running_loss = 0, 0
    pred_correct, pred_top_5, pred_all = 0, 0, 0
    stats = {i: [0, 0, 0] for i in range(2800)}

    labels_original, labels_predicted = [], []
    optimizer.zero_grad(set_to_none=True)

    first_batch_inputs, first_batch_labels = None, None

    with tqdm.tqdm(
        dataloader,
        total=len(dataloader),
        desc=f"Train Epoch {epoch + 1}:",
        bar_format="{desc:<18.23}{percentage:3.0f}%|{bar:20}{r_bar}",
    ) as tepoch:
        for i, data in enumerate(tepoch):
            inputs_total, masks_total, labels_total, videos_name_total, _ = data

            if i == 0:
                first_batch_inputs, first_batch_labels = inputs_total, videos_name_total
                first_batch_inputs = [
                    first_batch_inputs[i][~masks_total[i]]
                    for i in range(len(first_batch_inputs))
                ]
                # first_batch_labels = first_batch_labels.tolist()
            # print_input_info(i, epoch, inputs_total)
            inputs_total = inputs_total.to(device)
            masks_total = masks_total.to(device)
            labels_total = labels_total.to(device)

            use_mixup = args.use_mixup and (epoch >= 10) and (np.random.rand() < 0.3)
            outputs, loss = process_instance(
                model,
                criterion,
                inputs_total,
                masks_total,
                labels_total,
                use_mixup=use_mixup,
                alpha=args.mixup_alpha,
                num_classes=args.num_classes,
            )
            if grad_scaler:
                grad_scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += loss.item()
            update_optimizer(
                model, optimizer, grad_scaler, clip_grad_max_norm, lr_scheduler
            )

            # --- PREDICTION SECTION (ahora batcheado) ---
            probs = torch.nn.functional.softmax(outputs, dim=1)  # [batch, num_classes]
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

    pred_all = max(1, pred_all)  # Avoid division by zero
    train_loss = None if running_loss == 0 else running_loss / pred_all
    torch.cuda.empty_cache()  # Free memory

    train_acc = f1_score(
        labels_original, labels_predicted, average="micro", zero_division=0
    )

    return (
        train_acc,
        train_loss,
        (pred_top_5 / pred_all),
        stats,
        first_batch_inputs,
        first_batch_labels,
    )
