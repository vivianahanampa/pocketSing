import torch


def masked_mean(x, padding_mask=None, keepdim=False):
    """
    Mean over the time axis of [B, T, D], excluding padded positions.

    padding_mask is the [B, T] bool tensor the encoder already receives, True at
    padded positions. Padding is not neutral in this pipeline: collate pads with
    PAD_IDX = 0 (data_loader_factory.py:50) and the dataset has already
    subtracted 0.5 from every real coordinate (dataset.py:199), so a padded
    frame is a pose sitting at the body centre rather than an absent one.
    Averaging those frames in makes the result a function of the longest clip in
    the batch instead of the clip itself, which is why the same clip scores
    differently depending on who it was batched with.

    With padding_mask=None this is a plain mean, which is what an unpadded
    single clip needs.
    """
    if padding_mask is None:
        return x.mean(dim=1, keepdim=keepdim)

    valid = (~padding_mask).unsqueeze(-1).to(x.dtype)  # [B, T, 1]
    total = (x * valid).sum(dim=1, keepdim=keepdim)
    # collate keeps position 0 valid for an all-zero clip, so the count is
    # already >= 1; clamp anyway so a hand-built mask can never divide by zero.
    count = valid.sum(dim=1, keepdim=keepdim).clamp(min=1.0)
    return total / count
