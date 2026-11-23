import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 64,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len

        # 1. Token embedding: converts token IDs into 128-dim vectors
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # 2. Positional embedding: learns a 128-dim vector for each position (0..63)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        # 3. Transformer encoder layers (self-attention + feed-forward)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
        )

    def forward(
        self,
        src_tokens: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            src_tokens: [B, S] integer token IDs (torch.long)
            src_key_padding_mask: [B, S] bool tensor, True where PAD (blocked)
        Returns:
            memory: [B, S, 128] float tensor of contextual representations
        """
        batch_size, seq_len = src_tokens.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_seq_len ({self.max_seq_len})."
            )

        # Create position indices [0, 1, ..., S-1] on the same device as src_tokens
        positions = torch.arange(seq_len, device=src_tokens.device).unsqueeze(0)
        positions = positions.expand(batch_size, seq_len)

        # Combine token identity + token position
        x = self.token_embedding(src_tokens) + self.position_embedding(positions)
        x = self.dropout(x)

        # Run through the 2 stacked Transformer layers
        memory = self.transformer_encoder(
            x,
            src_key_padding_mask=src_key_padding_mask,
        )
        return memory