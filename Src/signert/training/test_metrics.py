import torch


def process_instance(list_slrt_model, inputs, masks, weights=None):
    """Processes a single batch and returns the outputs and loss."""

    with torch.autocast(device_type="cuda", enabled=True):
        with torch.no_grad():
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
    return outputs


def permutate_metrics(
    list_slrt_model,
    inputs_total,
    masks_total,
    probs,
    preds_top1,
    prefix,
    perm_stats,
    use_windows,
    weights=None,
):
    conf_original_batch = torch.max(probs, dim=1)[0]

    output = process_instance(
        list_slrt_model, inputs_total, masks_total, weights=weights
    )
    pred_label_full = torch.argmax(output, dim=1)
    mismatch = pred_label_full != preds_top1
    # print("Pred vs Original mismatch:", mismatch.sum().item(), "de", len(mismatch))

    for thresh_sim in [1e-1, 1e-2]:
        stats_1 = evaluate_flip_batch_masked(
            list_slrt_model,
            inputs_total,
            masks_total,
            conf_original_batch,
            preds_top1,
            thresh_sim=thresh_sim,  # 1.00,
            prefix=prefix,
            weights=weights,
        )
        perm_stats.append(stats_1)

    if use_windows:

        for window_size in [1]:  # ,5,10]: # -1 (all frames)
            stats_ = evaluate_frame_window_consistency_batch_fast(
                list_slrt_model,
                inputs_total,
                masks_total,
                conf_original_batch,
                preds_top1,
                thresh_sim_list=[1e-2],  # 1e-1,1e-2,1e-3, 1],
                window_size=window_size,
                prefix=prefix,
                weights=weights,
            )
            perm_stats.extend(stats_)

    return perm_stats


def normalize_permutation_stats(perm_stats, pred_all):
    """Normalizes permutation statistics after evaluation."""
    print("Normalizing permutation statistics...")
    perm_stats_dict = {}
    for value, cnt, name in perm_stats:
        if name in perm_stats_dict.keys():
            perm_stats_dict[name][0] += value
            perm_stats_dict[name][1] += cnt
        else:
            perm_stats_dict[name] = [value, cnt]

    perm_stats_dict_norm = {}
    list_names = list(perm_stats_dict.keys())
    perm_stats_dict_norm = {}
    for name in list_names:
        perm_stats_dict_norm[name + "_list"] = perm_stats_dict[name]
        perm_stats_dict_norm[name + "_list"].append(
            perm_stats_dict[name][0] / perm_stats_dict[name][1]
        )
        perm_stats_dict_norm[name] = perm_stats_dict[name][0] / perm_stats_dict[name][1]
    return perm_stats_dict_norm


def evaluate_flip_batch_masked(
    list_slrt_model,
    input_tensor_batch,
    mask_batch,
    conf_original_batch,
    pred_label_original_batch,
    thresh_sim=0.1,
    prefix="",
    weights=None,
):
    """
    input_tensor_batch: [B, T, D]  - input keypoints
    mask_batch:         [B, T]     - 1 for valid frame, 0 for padded frame
    conf_original_batch:       [B] - original confidence
    pred_label_original_batch: [B] - original predictions
    """
    B, T, D = input_tensor_batch.shape

    tensor_invertido = torch.flip(input_tensor_batch, [1])  # [B, T, D]
    mask_invertido = torch.flip(mask_batch, [1])  # [B, T]
    mask_invertido = mask_invertido.to(torch.bool)
    # print(mask_invertido)
    output_ensemble = process_instance(
        list_slrt_model, tensor_invertido, mask_invertido, weights=weights
    )
    pred_label_flip = torch.argmax(output_ensemble, dim=1)  # [B]
    conf_flip = (
        torch.nn.functional.softmax(output_ensemble, dim=1).max(dim=1).values
    )  # [B]

    # print(conf_flip - conf_original_batch)
    # === Comparar resultados ===
    matches = (pred_label_flip == pred_label_original_batch) & (
        torch.abs(conf_flip - conf_original_batch) <= thresh_sim
    )
    count = matches.sum().item()

    v = [count, B, f"{prefix}_TDS_th_{thresh_sim:.2f}_ones_over_all"]
    return v


def evaluate_frame_window_consistency_batch_fast(
    list_slrt_model,
    input_tensor_batch,  # [B, T, D]
    mask_batch,  # [B, T] (1 = padding, 0 = válido)
    conf_original_batch,  # [B]
    pred_label_original_batch,  # [B]
    thresh_sim_list=[1e-3, 1],
    window_size=1,
    prefix="",
    weights=None,
):
    B, T, D = input_tensor_batch.shape
    device = input_tensor_batch.device
    stats_by_thresh = []

    X_windows = []
    mask_windows = []

    B_indices = []

    window_size_real = str(window_size)
    if window_size == -1 and window_size > T:
        window_size = T

    for start in range(T - window_size + 1):
        end = start + window_size
        window = input_tensor_batch[:, start:end, :]  # [B, W, D]
        window_mask = mask_batch[:, start:end]  # [B, W]

        # Detectar muestras cuya ventana completa es válida
        valid = (window_mask == 0).sum(dim=1) > 0  # [B]

        if valid.any():
            # print(window.shape,valid.shape,window[valid].shape)
            X_windows.append(window[valid])  # [B_valid, W, D]
            mask_windows.append(window_mask[valid])  # [B_valid, W, D]
            B_idx = torch.arange(B, device=device)[valid]
            B_indices.append(B_idx)

    if len(X_windows) == 0:
        # Ninguna ventana válida
        return [
            (0, B, f"{prefix}_CSIS_th_{thresh_sim:.2f}_ws_{window_size_real}")
            for thresh_sim in thresh_sim_list
        ]

    # Stack global
    X_stack = torch.cat(X_windows, dim=0)  # [N_valid, W, D]
    mask_stack = torch.cat(mask_windows, dim=0)  # [N_valid, W, D]
    B_stack = torch.cat(B_indices, dim=0)  # [N_valid]

    B2, T2, D2 = X_stack.shape
    # print("B,   T,  D:",B, T, D, "B2, T2, D2:",B2, T2, D2)
    output = process_instance(list_slrt_model, X_stack, mask_stack, weights=weights)

    conf_window = torch.nn.functional.softmax(output, dim=1)  # [batch, num_classes]
    pred_window = torch.argmax(conf_window, dim=1)  # [batch]
    conf_window = torch.max(conf_window, dim=1)[0]

    # Inicializar flags por muestra original
    passed_by_thresh = {
        thresh_sim: torch.zeros((B, 2), dtype=torch.int, device=device)
        for thresh_sim in thresh_sim_list
    }  # #

    # Verificar condiciones por ventana
    total_idx = len(X_stack)
    for i in range(len(X_stack)):
        b_idx = B_stack[i]
        for idx, thresh_sim in enumerate(thresh_sim_list):
            match = (pred_window[i] == pred_label_original_batch[b_idx]) and (
                abs(conf_window[i] - conf_original_batch[b_idx]) <= thresh_sim
            )
            if match:
                passed_by_thresh[thresh_sim][b_idx][0] = 1
                passed_by_thresh[thresh_sim][b_idx][1] += 1
            else:
                if window_size_real == "-1":
                    print(
                        "pred_window:",
                        pred_window[i],
                        "pred_label_original_batch:",
                        pred_label_original_batch[b_idx],
                        "conf_window:",
                        conf_window[i],
                        "conf_original_batch:",
                        conf_original_batch[b_idx],
                        "thresh_sim:",
                        thresh_sim,
                    )

    # Preparar resultados
    for thresh_sim in thresh_sim_list:
        count1 = passed_by_thresh[thresh_sim][:, 0].sum().item()
        count2 = passed_by_thresh[thresh_sim][:, 1].sum().item()
        stats_by_thresh.append(
            (count1, B, f"{prefix}_CSIS_th_{thresh_sim:.2f}_ws_{window_size_real}")
        )
        stats_by_thresh.append(
            (
                count2,
                total_idx,
                f"{prefix}_CSIS_th_{thresh_sim:.2f}_ws_{window_size_real}_ones_over_all",
            )
        )

    return stats_by_thresh
