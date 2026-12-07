# dejargonizer
Turn your jargon into simple English.

This repository contains a small Transformer encoder-decoder, trained from scratch in PyTorch, that rewrites technical English sentences as plain English. It does not use a pretrained model or a language model API. It is one half of a comparison: the other half of the team (Lucas and Nathaniel) fine-tunes pretrained T5-small and T5-tiny models in [dejargonizer-pretrained](https://github.com/samdeitz/dejargonizer-pretrained). The two halves use different datasets: this model is trained on short sentences that fit its 64-token limit, while the T5 models are trained on longer abstract chunks.

## Results

The trained model is included in `checkpoints/dejargonizer/`, so it can be used and evaluated without retraining. It is the checkpoint from epoch 22, which had the lowest validation loss (2.816); training stopped early at epoch 27.

Scores on the 6,814 test pairs (`data/test.jsonl`), averaged per pair:

| Metric | Original text | Reference | Copy input | Model |
|---|---|---|---|---|
| Flesch Reading Ease (higher = easier) | 30.42 | 47.05 | | 50.50 |
| Dale-Chall (lower = easier) | 12.17 | 11.88 | | 11.44 |
| chrF | | | 45.42 | 36.99 |
| BLEU | | | 19.69 | 16.12 |
| BERTScore F1 | | | 0.588 | 0.483 |

"Copy input" scores the unchanged source sentence against the reference, as a baseline.

| File | Contents |
|---|---|
| `results/evaluation_test_summary.txt` | The scores above, plus the five worst predictions by chrF |
| `results/evaluation_test_predictions.csv` | Every test sentence with its reference, the model's output and its scores |
| `results/dejargonizer_log.csv` | Training and validation loss for each epoch of the final training run |
| `results/training_log.csv` | Loss log from an earlier, shorter training run, kept for reference |
| `results/ten_pairs_experiment.txt` | The 10-pair memorization check (10/10 exact matches) |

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

Leave out the sentence to type sentences one at a time; press Enter on an empty line to stop.

## Evaluating the trained model

This scores the model on the test pairs with chrF, BLEU, Flesch Reading Ease and Dale-Chall, and compares it with copying the input unchanged. It writes `results/evaluation_test_summary.txt` and `results/evaluation_test_predictions.csv`. On a laptop CPU it takes about 12 minutes.

```
python -m src.evaluate data/test.jsonl --checkpoint_dir checkpoints/dejargonizer
```

Add `--bertscore` to also compute BERTScore. This downloads a large language model the first time it runs and takes about 45 minutes on a CPU in total. Add `--limit 100` to score only the first 100 pairs for a quick check.

```
python -m src.evaluate data/test.jsonl --checkpoint_dir checkpoints/dejargonizer --bertscore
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

`source` is the technical sentence and `target` is the plain English version.

`data/raw_pairs.jsonl` holds 68,148 pairs made from sentences in computer science arXiv abstracts, with the plain English versions written by a large language model. Each technical sentence has several reworded versions, and some sentences that were already plain are paired with themselves so the model learns to leave them unchanged. `scripts/prepare_data.py` keeps all versions of a sentence in the same split and produces `data/train.jsonl` (54,514 pairs), `data/validation.jsonl` (6,814) and `data/test.jsonl` (6,814). The tokenizer is trained on the train split only, and the test file is never used for training or for choosing the checkpoint.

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
| `checkpoints/dejargonizer/` | The trained model and its tokenizer (retraining overwrites them) |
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
