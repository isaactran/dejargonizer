import torch
from torch import nn

from src import config
from src.decoder import Decoder
from src.encoder import Encoder
from src.transformer import Seq2SeqTransformer, make_causal_mask

PAD_ID = 0
VOCAB_SIZE = 2000


class MockEncoder(nn.Module):
    def forward(self, src_tokens, src_key_padding_mask=None):
        self.received_src_key_padding_mask = src_key_padding_mask
        batch_size, src_len = src_tokens.shape
        return torch.randn(batch_size, src_len, config.d_model)


class MockDecoder(nn.Module):
    def forward(
        self,
        tgt_tokens,
        memory,
        tgt_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        self.received_memory = memory
        self.received_tgt_mask = tgt_mask
        self.received_tgt_key_padding_mask = tgt_key_padding_mask
        self.received_memory_key_padding_mask = memory_key_padding_mask
        batch_size, tgt_len = tgt_tokens.shape
        return torch.randn(batch_size, tgt_len, config.d_model)


def make_model():
    return Seq2SeqTransformer(VOCAB_SIZE, PAD_ID, MockEncoder(), MockDecoder())


def test_output_projection_shape():
    model = make_model()

    hidden_states = torch.randn(2, 6, config.d_model)
    logits = model.output_projection(hidden_states)

    assert logits.shape == (2, 6, VOCAB_SIZE)


def test_make_causal_mask():
    expected = torch.tensor(
        [
            [False, True, True, True],
            [False, False, True, True],
            [False, False, False, True],
            [False, False, False, False],
        ]
    )

    assert torch.equal(make_causal_mask(4), expected)


def test_forward_shape_with_mocks():
    model = make_model()
    src_tokens = torch.randint(1, VOCAB_SIZE, (2, 10))
    tgt_input_tokens = torch.randint(1, VOCAB_SIZE, (2, 6))

    logits = model(src_tokens, tgt_input_tokens)

    assert logits.shape == (2, 6, VOCAB_SIZE)


def test_forward_builds_and_passes_masks():
    model = make_model()
    src_tokens = torch.tensor(
        [
            [5, 6, 7, 3],
            [8, 3, PAD_ID, PAD_ID],
        ]
    )
    tgt_input_tokens = torch.tensor(
        [
            [2, 9, 10],
            [2, 11, PAD_ID],
        ]
    )

    model(src_tokens, tgt_input_tokens)

    expected_src_padding = torch.tensor(
        [
            [False, False, False, False],
            [False, False, True, True],
        ]
    )
    expected_tgt_padding = torch.tensor(
        [
            [False, False, False],
            [False, False, True],
        ]
    )
    assert torch.equal(model.encoder.received_src_key_padding_mask, expected_src_padding)
    assert torch.equal(model.decoder.received_memory_key_padding_mask, expected_src_padding)
    assert torch.equal(model.decoder.received_tgt_key_padding_mask, expected_tgt_padding)
    assert torch.equal(model.decoder.received_tgt_mask, make_causal_mask(3))
    assert model.decoder.received_memory.shape == (2, 4, config.d_model)


def test_forward_with_real_encoder_and_decoder():
    model = Seq2SeqTransformer(VOCAB_SIZE, PAD_ID, Encoder(VOCAB_SIZE), Decoder(VOCAB_SIZE))
    src_tokens = torch.randint(1, VOCAB_SIZE, (2, 10))
    tgt_input_tokens = torch.randint(1, VOCAB_SIZE, (2, 6))
    src_tokens[1, 7:] = PAD_ID
    tgt_input_tokens[1, 4:] = PAD_ID

    logits = model(src_tokens, tgt_input_tokens)

    assert logits.shape == (2, 6, VOCAB_SIZE)
    assert torch.isfinite(logits).all()
