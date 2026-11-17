import torch

from src import config
from src.transformer import Seq2SeqTransformer


def test_output_projection_shape():
    vocab_size = 2000
    model = Seq2SeqTransformer(vocab_size)

    hidden_states = torch.randn(2, 6, config.d_model)
    logits = model.output_projection(hidden_states)

    assert logits.shape == (2, 6, vocab_size)
