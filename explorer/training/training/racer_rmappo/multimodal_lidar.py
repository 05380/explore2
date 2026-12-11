"""Small attention modules over acquired frames and compressed modalities.

Temporal attention sees only frames already acquired; the recurrent GRU still
provides memory across control steps. No truth-map or critic input is accepted.
"""
import torch
from torch import nn


def encoder(width, heads, layers):
    layer = nn.TransformerEncoderLayer(width, heads, 2*width, dropout=0.,
        activation='gelu', batch_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class LidarFrameAttention(nn.Module):
    def __init__(self, width=128, heads=4):
        super().__init__()
        self.metadata = nn.Sequential(nn.Linear(8, width), nn.LayerNorm(width), nn.ELU())
        self.query = nn.Parameter(torch.zeros(1, 1, width))
        self.attention = encoder(width, heads, 1)

    def forward(self, frames, metadata, available):
        leading, count, width = frames.shape[:-2], frames.shape[-2], frames.shape[-1]
        tokens = frames + self.metadata(metadata)
        tokens = tokens.reshape(-1, count, width)
        valid = available.reshape(-1, count).bool()
        # Invalid frames can contain arbitrary reset padding. They cannot
        # affect keys/values; the always-valid query handles an empty history.
        tokens = torch.cat((self.query.expand(len(tokens), -1, -1), tokens), 1)
        padding = torch.cat((torch.zeros(len(tokens), 1, dtype=torch.bool, device=tokens.device), ~valid), 1)
        return self.attention(tokens, src_key_padding_mask=padding)[:, 0].reshape(*leading, width)


class ModalityAttention(nn.Module):
    def __init__(self, hidden_size, width=128, heads=4, layers=2, modalities=5):
        super().__init__()
        self.modality = nn.Parameter(torch.empty(1, modalities, width))
        nn.init.normal_(self.modality, std=.02)
        self.query = nn.Parameter(torch.zeros(1, 1, width))
        self.attention = encoder(width, heads, layers)
        self.output = nn.Sequential(nn.Linear(width, hidden_size), nn.LayerNorm(hidden_size), nn.ELU())

    def forward(self, features):
        tokens = torch.stack(features, -2)
        leading = tokens.shape[:-2]
        tokens = tokens.reshape(-1, self.modality.shape[1], tokens.shape[-1]) + self.modality
        tokens = torch.cat((self.query.expand(len(tokens), -1, -1), tokens), 1)
        return self.output(self.attention(tokens)[:, 0]).reshape(*leading, -1)
