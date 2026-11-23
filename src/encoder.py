import torch
import torch.nn as nn

from src import config


class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = config.d_model,
        nhead: int = config.nhead,
        num_encoder_layers: int = config.num_encoder_layers,
        dim_feedforward: int = config.dim_feedforward,
        dropout: float = config.dropout,
        max_seq_len: int = config.max_seq_len,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len

        # A lookup table that maps every word ID in the vocabulary to a 128-number vector
        # Turning random ID into 128-number vectors lets the neural network learn 
        # relationships and similarities between words during training.
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # A second lookup table that creates a 128-number vector for every possible position in a sentence, 
        # from position 0 up to 63
        # instead of looking at words one by one, look at the whole sentence and find similarities
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # A regularization layer (dropout=0.1) that randomly turns off 10% of the numbers during training.
        # prevents the model from memorizing exact training sentences and forces it to learn general patterns.
        self.dropout = nn.Dropout(dropout)

        # Transformer encoder layers (self-attention + feed-forward)
        # This is where self-attention happens—every word in the sentence 
        # compares itself with every other word to understand context
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=config.batch_first,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
        )

    # check length
    # generate position numbers so we know the position of each token (word)
    # Combine word meaning + word order
    # Run self-attention and ignore padding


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