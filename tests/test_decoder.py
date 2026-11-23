import torch
from src import config
from src.decoder import Decoder


def make_mask(T):
    return torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)


def test_mask():
    expected = torch.tensor(
        [
            [False, True, True, True],
            [False, False, True, True],
            [False, False, False, True],
            [False, False, False, False],
        ]
    )
    assert torch.equal(make_mask(4), expected)


def test_decoder_output_shape():
    vocab_size = 2000
    model = Decoder(vocab_size)

    tgt_tokens = torch.randint(0, vocab_size, (2, 6))
    memory = torch.randn(2, 10, config.d_model)
    out = model(tgt_tokens, memory)

    assert out.shape == (2, 6, config.d_model)
