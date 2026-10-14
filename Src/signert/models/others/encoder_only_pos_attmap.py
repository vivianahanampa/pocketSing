import torch
import torch.nn as nn
from .utils.sinusoidal_pos_enc import PositionalEncoding
from .utils.pooling import masked_mean


class EncoderOnlyPosAttmap(nn.Module):

    def __init__(
        self,
        num_classes,
        hidden_dim=108,
        num_heads=9,
        num_layers=6,
        dim_feedforward=64,
        dropout=0.3,
        norm_first=True,
        batch_first=True,
        mask_padding=True,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        # See masked_mean(). False restores the pre-fix behaviour.
        self.mask_padding = mask_padding

        self.positional_encoder = PositionalEncoding(hidden_dim)

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                norm_first=norm_first,
                batch_first=batch_first,
            ),
            num_layers=num_layers,
        )

        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)

        self.importance_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.keypoint_attention_map = None

    def _log_keypoint_attention_map(self, keypoint_attention_map):
        with torch.no_grad():
            if self.keypoint_attention_map is not None:
                self.keypoint_attention_map = torch.max(
                    self.keypoint_attention_map,
                    keypoint_attention_map.amax(dim=0, keepdim=True),
                )
            else:
                self.keypoint_attention_map = keypoint_attention_map.amax(
                    dim=0, keepdim=True
                )

    def apply_keypoint_attention_map(self, x, padding_mask=None):
        """
        Applies attention-based importance weighting to features.

        The average pose the gate reads must be over the clip, not over the
        batch's padded length; masked_mean() explains why.
        """
        pooled = masked_mean(
            x, padding_mask if self.mask_padding else None, keepdim=True
        )
        mask = self.importance_predictor(pooled)
        self._log_keypoint_attention_map(mask)
        return x * mask

    def apply_positional_encoding(self, x):
        return self.positional_encoder(x)

    def forward(self, x, padding_mask=None):
        x = self.dropout_p(x)
        x = self.apply_keypoint_attention_map(x, padding_mask)
        x = self.apply_positional_encoding(x)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        # Padded positions still produce encoder outputs; they are not part of
        # the clip and must stay out of the readout average.
        x = masked_mean(x, padding_mask if self.mask_padding else None)
        return self.linear_class(x)


if __name__ == "__main__":
    pass
