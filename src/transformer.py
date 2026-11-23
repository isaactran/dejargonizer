import torch
from torch import nn

from src import config


def make_causal_mask(size, device=None):
    return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, pad_id, encoder, decoder):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = encoder
        self.decoder = decoder
        self.output_projection = nn.Linear(config.d_model, vocab_size)

    def forward(self, src_tokens, tgt_input_tokens):
        src_key_padding_mask = src_tokens == self.pad_id
        tgt_key_padding_mask = tgt_input_tokens == self.pad_id
        tgt_mask = make_causal_mask(tgt_input_tokens.shape[1], device=tgt_input_tokens.device)

        memory = self.encoder(src_tokens, src_key_padding_mask=src_key_padding_mask)

        # The decoder must skip source PAD too, so memory uses the source padding mask.
        hidden_states = self.decoder(
            tgt_input_tokens,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )

        logits = self.output_projection(hidden_states)
        return logits
