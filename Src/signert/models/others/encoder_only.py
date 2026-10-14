import torch.nn as nn

from .utils.pooling import masked_mean


class EncoderOnly(nn.Module):
    """
    SignERT_nocls_noimport:  sign language recognition model using skeleton data only.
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
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        # See masked_mean(). False restores the pre-fix behaviour.
        self.mask_padding = mask_padding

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

    def forward(self, x, padding_mask=None):
        x = self.dropout_p(x)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        # Padded positions still produce encoder outputs; they are not part of
        # the clip and must stay out of the readout average.
        x = masked_mean(x, padding_mask if self.mask_padding else None)
        return self.linear_class(x)


if __name__ == "__main__":
    pass
