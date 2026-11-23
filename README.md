# dejargonizer
Turn your jargon into simple English.

This repository contains a small Transformer encoder-decoder, trained from scratch in PyTorch, that rewrites technical English sentences as plain English. It does not use a pretrained model or a language model API. It is one half of a comparison: the other half of the team (Lucas and Nathan) fine-tunes a pretrained T5-small model on the same data.

## Status

- The encoder, decoder and full model are connected, and a forward and backward pass works.
- The model can memorize 10 practice pairs (see `results/ten_pairs_experiment.txt`).
- Training on the real dataset has not started yet. The sentence pairs are still being prepared.
- A command-line translator and saving/loading trained models are not done yet.

## Setup

Requires Python 3.11 or newer.

```
python -m pip install -r requirements.txt
```

## Running the tests

Run from the main project folder:

```
python -m pytest -v
```

## Running the 10-pair experiment

This trains the model on the 10 pairs in `data/ten_pairs.jsonl` for 300 steps, then checks whether it can reproduce them. The losses and outputs are saved to `results/ten_pairs_experiment.txt`.

```
python -m src.train
```

## Data format

Sentence pairs are stored as JSONL files, one pair per line:

```
{"source": "The server is experiencing elevated latency.", "target": "The server is responding more slowly than usual."}
```

`source` is the technical sentence and `target` is the plain English version. The real data will be split into `data/train.jsonl`, `data/validation.jsonl` and `data/test.jsonl`. The test file is never used for training.

The pairs in `data/ten_pairs.jsonl` were written by hand for testing only.

## Project structure

| File | Purpose |
|---|---|
| `src/config.py` | Shared model settings (sizes, layers, dropout, max length, learning rate) |
| `src/tokenizer_utils.py` | Trains and loads the SentencePiece tokenizer and reads its special token ids |
| `src/dataset.py` | Reads JSONL pairs, adds BOS/EOS tokens and pads sentences into batches |
| `src/encoder.py` | Encoder: turns source token ids into contextual vectors |
| `src/decoder.py` | Decoder: uses the encoder output and earlier target tokens to predict the next token |
| `src/transformer.py` | `Seq2SeqTransformer`: builds the masks, connects encoder and decoder, outputs a score for every vocabulary token |
| `src/train.py` | Target shifting, loss, training step and the 10-pair experiment |
| `src/translate.py` | Greedy decoding: generates an output sentence one token at a time |
| `tests/` | Unit tests for each file |
| `data/` | Sentence pair files |
| `results/` | Saved experiment results |

## Model settings

| Setting | Value |
|---|---|
| Hidden size (`d_model`) | 128 |
| Attention heads | 4 |
| Encoder layers | 2 |
| Decoder layers | 2 |
| Feed-forward size | 512 |
| Dropout | 0.1 |
| Maximum sequence length | 64 tokens |
| Learning rate (AdamW) | 0.001 |

### Built By
- Arielle Tetelbaum
- Sam Deitz
- Isaac Tran
