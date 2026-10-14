import torch
import torch.nn as nn
from Src.signert.models.others.utils.sinusoidal_pos_enc import PositionalEncoding
from Src.signert.models.others.utils.pooling import masked_mean


class SignERT(nn.Module):
    """
    SignERT:  sign language recognition model using skeleton data only.
    """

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
        gate_mode="mlp",
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        # gate_mode="static": one learned vector shared by every clip (SiLT-style
        # control for the ablation); "mlp": the per-clip gate of the paper.
        self.gate_mode = gate_mode
        if gate_mode == "static":
            self.gate_vector = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        # mask_padding=False restores the pre-fix behaviour, where the gate
        # averaged padded frames too. Only needed to reproduce checkpoints
        # trained before the fix; see masked_mean().
        self.mask_padding = mask_padding

        self.positional_encoder = PositionalEncoding(hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))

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

        if gate_mode == "mlp":
            self.importance_predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )

        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)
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

    def apply_positional_encoding(self, x):
        return self.positional_encoder(x)

    def apply_keypoint_attention_map(self, x, padding_mask=None):
        """
        Applies attention-based importance weighting to features.

        The gate reads the clip's average pose, so the average has to be over
        the clip and not over the batch's padded length -- otherwise the same
        clip gets different gate values depending on which clips it shares a
        batch with. masked_mean() explains why padding is not neutral here.
        """
        if self.gate_mode == "static":
            mask = torch.sigmoid(self.gate_vector).expand(x.size(0), 1, -1)
        else:
            pooled = masked_mean(
                x, padding_mask if self.mask_padding else None, keepdim=True
            )
            mask = self.importance_predictor(pooled)
        self._log_keypoint_attention_map(mask)
        return x * mask

    def forward(self, x, padding_mask=None):
        batch_size, seq_len, feat_dim = x.size()

        x = self.dropout_p(x)
        # padding_mask here is still the pre-CLS one, which is what the gate
        # needs: CLS is prepended below, after the gate has been applied.
        x = self.apply_keypoint_attention_map(x, padding_mask)
        x = self.apply_positional_encoding(x)

        cls_tokens = self.cls_token.expand(batch_size, 1, feat_dim)  # 👈 dim=1
        x = torch.cat([cls_tokens, x], dim=1)

        if padding_mask is not None:
            cls_padding = torch.zeros(
                (batch_size, 1), dtype=torch.bool, device=x.device
            )
            padding_mask = torch.cat([cls_padding, padding_mask], dim=1)

        x = self.encoder(x, src_key_padding_mask=padding_mask)
        x_cls = x[:, 0, :]
        return self.linear_class(x_cls)


if __name__ == "__main__":
    pass
