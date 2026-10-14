import torch
import torch.nn as nn
from .utils.sinusoidal_pos_enc import PositionalEncoding


class CLSOnlyPos(nn.Module):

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
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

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

        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)

    def apply_positional_encoding(self, x):
        return self.positional_encoder(x)

    def forward(self, x, padding_mask=None):
        batch_size, seq_len, feat_dim = x.size()

        x = self.dropout_p(x)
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
