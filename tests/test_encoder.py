import torch
from src.encoder import Encoder


def test_encoder_output_shapes():
    vocab_size = 2000
    encoder = Encoder(vocab_size=vocab_size)

    # Test shape [2, 10] -> [2, 10, 128]
    src_a = torch.randint(0, vocab_size, (2, 10), dtype=torch.long)
    out_a = encoder(src_a)
    assert out_a.shape == (2, 10, 128)
    assert torch.isfinite(out_a).all()

    # Test shape [1, 5] -> [1, 5, 128]
    src_b = torch.randint(0, vocab_size, (1, 5), dtype=torch.long)
    out_b = encoder(src_b)
    assert out_b.shape == (1, 5, 128)
    assert torch.isfinite(out_b).all()


def test_encoder_with_padding_mask():
    vocab_size = 2000
    encoder = Encoder(vocab_size=vocab_size)

    src = torch.randint(0, vocab_size, (2, 10), dtype=torch.long)
    # True = PAD (blocked), False = real token (allowed)
    pad_mask = torch.zeros((2, 10), dtype=torch.bool)
    pad_mask[0, 7:] = True  # Last 3 tokens of sentence 1 are PAD
    pad_mask[1, 5:] = True  # Last 5 tokens of sentence 2 are PAD

    memory = encoder(src, src_key_padding_mask=pad_mask)
    assert memory.shape == (2, 10, 128)
    assert torch.isfinite(memory).all()


def test_encoder_backward_pass():
    vocab_size = 2000
    encoder = Encoder(vocab_size=vocab_size)

    src = torch.randint(0, vocab_size, (2, 10), dtype=torch.long)
    memory = encoder(src)

    # Tiny dummy loss to verify gradients flow through the encoder
    loss = memory.sum()
    loss.backward()

    assert encoder.token_embedding.weight.grad is not None
    assert encoder.position_embedding.weight.grad is not None
    assert torch.isfinite(encoder.token_embedding.weight.grad).all()