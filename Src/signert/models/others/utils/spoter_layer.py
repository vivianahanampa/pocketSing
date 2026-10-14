import copy
import torch
import torch.nn as nn
from typing import Optional


class DummySelfAttn:
    def __init__(self, batch_first: bool):
        self.batch_first = batch_first


def _get_clones(mod, n):
    return nn.ModuleList([copy.deepcopy(mod) for _ in range(n)])


class SPOTERTransformerDecoderLayerBase(nn.TransformerDecoderLayer):
    """
    Edited TransformerDecoderLayer implementation omitting the redundant self-attention operation as opposed to the
    standard implementation.
    """

    def __init__(
        self, d_model, nhead, dim_feedforward, dropout, activation, batch_first
    ):
        super(SPOTERTransformerDecoderLayerBase, self).__init__(
            d_model, nhead, dim_feedforward, dropout, activation, batch_first
        )

        self.multihead_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first
        )
        del self.self_attn
        # This atribute is added to maintain compatibility with the original TransformerDecoderLayer interface and latest torch versions.
        # It is not used in the forward method.
        object.__setattr__(self, "self_attn", DummySelfAttn(batch_first))

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_is_causal=None,
        memory_is_causal=None,
    ) -> torch.Tensor:

        tgt = tgt + self.dropout1(tgt)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(
            tgt,
            memory,
            memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt
