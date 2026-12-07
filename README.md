# Hate speech detection with emoji

A small experiment: fine-tune `microsoft/deberta-base` to classify hateful text, including text that carries its meaning through emoji, using the tokenized HatemojiBuild data in `data/tokenized/`.

## Layout

| File | Purpose |
|---|---|
| `src/prepare_data.py` | Fine-tunes the model with accuracy and F1 evaluation (despite its name) |
| `src/models/train_model.py` | Earlier training script without metrics |
| `src/infer.py` | Classifies a line of text with the saved model |

## Run

```bash
python -m pip install -r src/requirements.txt
python src/prepare_data.py
python src/infer.py
```

## Status and limitations

- Learning project; no trained weights or evaluation results are published, so no performance claim is made.
- The pinned dependency versions date from 2021 and have not been re-verified on current Python releases.
- No automated tests.
