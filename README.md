# dejargonizer
Turn your jargon into simple English.

This repository contains a small Transformer encoder-decoder, trained from scratch in PyTorch, that rewrites technical English sentences as plain English. It does not use a pretrained model or a language model API. It is one half of a comparison: the other half of the team (Lucas and Nathan) fine-tunes a pretrained T5-small model on the same data.

## Status

- The encoder, decoder and full model are connected, and a forward and backward pass works.
- The model can memorize 10 practice pairs (see `results/ten_pairs_experiment.txt`).
- The first sentence pairs are split into train, validation and test files, with a tokenizer trained on the train split. A larger dataset is still to come.
- Training on the real dataset, saving/loading trained models, a command-line translator and an evaluation script are ready.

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
python -m src.train ten-pairs
```

## Training on the real dataset

This trains on `data/train.jsonl` and checks the loss on `data/validation.jsonl` after every epoch. Training stops early if the validation loss does not improve for 5 epochs. The best model is saved to `checkpoints/dejargonizer/` and the loss per epoch to `results/dejargonizer_log.csv`.

```
python -m src.train train
```

To simplify a sentence with the trained model:

```
python -m src.translate --checkpoint_dir checkpoints/dejargonizer "The server is experiencing elevated latency."
```

To score the trained model on the validation pairs:

```
python -m src.evaluate data/validation.jsonl --checkpoint_dir checkpoints/dejargonizer
```

## Preparing the data

This cleans `data/raw_pairs.jsonl`, splits it into train, validation and test files, and trains the tokenizer on the train split:

```
python -m scripts.prepare_data
```

## Data format

Sentence pairs are stored as JSONL files, one pair per line:

```
{"source": "The server is experiencing elevated latency.", "target": "The server is responding more slowly than usual."}
```

`source` is the technical sentence and `target` is the plain English version. The real data is split into `data/train.jsonl`, `data/validation.jsonl` and `data/test.jsonl`. The test file is never used for training.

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
| `src/train.py` | Target shifting, loss, training loop with early stopping and the 10-pair experiment |
| `src/checkpoint.py` | Saves and loads a trained model with its tokenizer and settings |
| `src/translate.py` | Greedy decoding: generates an output sentence one token at a time |
| `src/evaluate.py` | Scores a trained model with chrF, BLEU, readability and optional BERTScore |
| `scripts/prepare_data.py` | Cleans the raw pairs, splits them and trains the tokenizer |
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
