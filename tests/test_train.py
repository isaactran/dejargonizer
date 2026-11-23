import math

import torch

from src.decoder import Decoder
from src.encoder import Encoder
from src.train import compute_loss, shift_target, train_step
from src.transformer import Seq2SeqTransformer

PAD_ID = 0
BOS_ID = 2
EOS_ID = 3
VOCAB_SIZE = 50


def make_model():
    return Seq2SeqTransformer(VOCAB_SIZE, PAD_ID, Encoder(VOCAB_SIZE), Decoder(VOCAB_SIZE))


def make_batch():
    src_tokens = torch.tensor(
        [
            [10, 11, 12, 13, EOS_ID],
            [14, 15, EOS_ID, PAD_ID, PAD_ID],
        ]
    )
    tgt_tokens = torch.tensor(
        [
            [BOS_ID, 20, 21, 22, EOS_ID],
            [BOS_ID, 23, EOS_ID, PAD_ID, PAD_ID],
        ]
    )
    return src_tokens, tgt_tokens


def test_shift_target():
    # BOS the server is slow EOS
    tgt_tokens = torch.tensor([[BOS_ID, 20, 21, 22, 23, EOS_ID]])

    tgt_input_tokens, tgt_output_tokens = shift_target(tgt_tokens)

    assert tgt_input_tokens.tolist() == [[BOS_ID, 20, 21, 22, 23]]
    assert tgt_output_tokens.tolist() == [[20, 21, 22, 23, EOS_ID]]


def test_compute_loss_ignores_pad():
    tgt_output_tokens = torch.tensor([[5, 6, PAD_ID]])
    logits = torch.randn(1, 3, VOCAB_SIZE)
    changed_logits = logits.clone()
    changed_logits[0, 2] = torch.randn(VOCAB_SIZE)

    loss = compute_loss(logits, tgt_output_tokens, PAD_ID)
    changed_loss = compute_loss(changed_logits, tgt_output_tokens, PAD_ID)

    assert torch.isclose(loss, changed_loss)


def test_compute_loss_is_small_for_correct_guesses():
    tgt_output_tokens = torch.tensor([[5, 6, 7]])
    confident_logits = torch.full((1, 3, VOCAB_SIZE), -10.0)
    confident_logits[0, 0, 5] = 10.0
    confident_logits[0, 1, 6] = 10.0
    confident_logits[0, 2, 7] = 10.0

    loss = compute_loss(confident_logits, tgt_output_tokens, PAD_ID)

    assert loss.item() < 0.01


def test_train_step_updates_weights():
    torch.manual_seed(0)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    src_tokens, tgt_tokens = make_batch()
    weights_before = model.output_projection.weight.detach().clone()

    loss = train_step(model, optimizer, src_tokens, tgt_tokens, PAD_ID)

    assert math.isfinite(loss)
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    assert not torch.equal(weights_before, model.output_projection.weight)
