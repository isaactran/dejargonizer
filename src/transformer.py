from torch import nn

from src import config


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.output_projection = nn.Linear(config.d_model, vocab_size)

    def forward(self, src_tokens, tgt_input_tokens):
        raise NotImplementedError("We will connect Encoder and Decoder in Task 4")
