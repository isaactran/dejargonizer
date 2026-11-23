import torch
from torch import nn
from src import config


class Decoder(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=config.batch_first,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=config.num_decoder_layers
        )

    def forward(
        self,
        tgt_tokens,
        memory,
        tgt_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        T = tgt_tokens.shape[1]
        if T > config.max_seq_len:
            raise ValueError(
                f"Target length {T} exceeds max_seq_len {config.max_seq_len}"
            )
        positions = torch.arange(T, device=tgt_tokens.device)
        x = self.token_embedding(tgt_tokens) + self.position_embedding(positions)
        x = self.dropout(x)

        return self.transformer_decoder(
            x,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
