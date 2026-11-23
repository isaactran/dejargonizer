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


def make_inputs(vocab_size=2000):
    tgt_tokens = torch.randint(0, vocab_size, (2, 6))
    memory = torch.randn(2, 10, config.d_model)
    return tgt_tokens, memory


def test_future_tokens_do_not_change_earlier_outputs():
    model = Decoder(2000).eval()
    tgt, memory = make_inputs()
    changed = tgt.clone()
    changed[:, 4] = (changed[:, 4] + 1) % 2000

    out1 = model(tgt, memory, tgt_mask=make_mask(6))
    out2 = model(changed, memory, tgt_mask=make_mask(6))

    assert torch.allclose(out1[:, :4], out2[:, :4], atol=1e-5)
    assert not torch.allclose(out1[:, 4:], out2[:, 4:], atol=1e-5)


def test_padding_is_ignored():
    model = Decoder(2000).eval()
    tgt, memory = make_inputs()
    tgt_pad = torch.zeros(2, 6, dtype=torch.bool)
    tgt_pad[:, 1] = True
    memory_pad = torch.zeros(2, 10, dtype=torch.bool)
    memory_pad[:, 7:] = True

    changed_tgt = tgt.clone()
    changed_tgt[:, 1] = (changed_tgt[:, 1] + 1) % 2000
    changed_memory = memory.clone()
    changed_memory[:, 7:] = torch.randn(2, 3, config.d_model)

    masks = {
        "tgt_mask": make_mask(6),
        "tgt_key_padding_mask": tgt_pad,
        "memory_key_padding_mask": memory_pad,
    }
    out1 = model(tgt, memory, **masks)
    out2 = model(changed_tgt, memory, **masks)
    out3 = model(tgt, changed_memory, **masks)

    real = [0, 2, 3, 4, 5]
    assert torch.isfinite(out1).all()
    assert torch.allclose(out1[:, real], out2[:, real], atol=1e-5)
    assert torch.allclose(out1, out3, atol=1e-5)
