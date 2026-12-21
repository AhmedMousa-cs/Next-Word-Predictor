# Next-Word-Predictor

Next-word prediction with a **Bidirectional LSTM** trained on the text of *Moby-Dick*,
implemented in a single Jupyter/Colab notebook with a **Gradio** playground that shows the
**top-5 next-word predictions** (with probabilities) at every generation step.

## Saved run results

All numbers below come from the preserved notebook outputs (`Next_word_predictor.ipynb`):

| Stage | Result |
|---|---|
| Corpus | 1,189,936 characters cleaned from *Moby-Dick* (lowercased, whitespace collapsed) |
| Sentences | 7,112 (split on `.`, keeping sentences longer than 10 characters) |
| Vocabulary | 3,001 tokens: 2,999 most frequent words + `<OOV>` at index 3000 (+ padding `0`) |
| Sequences | 111,107 sequences of up to 20 tokens → `X` shape `(111107, 19)`, `y` shape `(111107,)` |
| Split | Sequential 90 / 10 → 99,996 training and 11,111 validation samples |
| Training | Up to 30 epochs, batch size 256; early stopping triggered at epoch 15, best weights restored from epoch 10 |
| Validation loss | 5.4452 |
| Validation accuracy | 16.23 % |
| Validation top-5 accuracy | 31.78 % |
| Environment | TensorFlow 2.19.0, `mixed_float16` global policy |

The modest accuracy is expected for a 3,000-word vocabulary with at most 19 tokens of
context; the notebook is a compact demo of the full NLP pipeline rather than a tuned
language model.

## Notebook walkthrough

1. **Imports & setup** — sequence/tokenizer utilities, Keras layers and callbacks, Gradio,
   fixed seeds (42) and mixed-precision setup.
2. **Data preprocessing** — loads `Novel - Moby-Dick By Herman Melville.txt` from Colab's
   `/content/` folder, strips extra whitespace, lowercases, and splits into sentences.
3. **Tokenization** — Keras `Tokenizer` with `<OOV>`, limited to the 3,000 most common tokens
   (plus padding).
4. **Sequence creation** — builds cumulative n-gram sequences (`create_sequences`),
   pre-pads them to length 20, and separates the last token as the label.
5. **Train / validation split** — the final 10 % of sequences are held out for validation.
6. **Model** —
   `Embedding(3001, 100) → Dropout(0.2) → Bidirectional(LSTM(128)) → Dropout(0.3) → Dense(100, relu) → Dropout(0.3) → Dense(3001, softmax)`.
7. **Compile & training** — sparse categorical cross-entropy, Adam (lr `0.003`), accuracy and
   top-5 accuracy metrics, `EarlyStopping` and `ReduceLROnPlateau`.
8. **Save artifacts** — writes `best_model.keras`, `tokenizer.pickle` and `config.pickle`
   (these generated files are not committed).
9. **Evaluation & plots** — validation loss / accuracy / top-5 accuracy and training curves.
10. **Generation** — `predict_next_words_with_top5` samples the next word from a
    temperature-scaled distribution, skips `<OOV>` / punctuation / newline tokens, and
    records the top-5 candidates and their probabilities at each step.
11. **Gradio playground** — seed text (with quick seeds "Call me Ishmael", "The White Whale",
    "Captain Ahab"), number of words (1–30), temperature (0.1–2.0) and top-k (1–20); displays
    the generated text and top-5 per step.

## How to run

### Google Colab (recommended)

1. Open `Next_word_predictor.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Download *Moby-Dick* (public domain) from [Project Gutenberg #2701](https://www.gutenberg.org/ebooks/2701)
   and upload the text file to the Colab runtime as
   `/content/Novel - Moby-Dick By Herman Melville.txt`
   (or edit that path inside the data-preprocessing cell).
3. Select **Runtime → Run all**. In the saved run each epoch took roughly 4–5 minutes, so
   training the full model takes about an hour unless early stopping kicks in.
4. The final cell launches the Gradio app with `share=True`, which prints a temporary public
   link (change to `share=False` for local use).

### Locally

```bash
pip install -r requirements.txt
jupyter notebook Next_word_predictor.ipynb
```

Update the dataset path (the notebook uses the Colab path `/content/...`) before running the
data cell. Trained artifacts are written to the current working directory.

## Repository structure

```
Next_word_predictor.ipynb   # full training + evaluation + generation + Gradio UI
requirements.txt            # TensorFlow, NumPy, Matplotlib, Gradio
README.md
.gitignore
```

## Notes

- The dataset, trained weights and tokenizer are **not** included; the notebook regenerates
  them. Cell outputs from the original run are preserved.
- One minimal fix was applied to the uploaded copy: a stray leading `+` was removed from the
  first line of the first code cell (a copy/paste artifact that caused a `SyntaxError`).
  All other source cells are unchanged.
- Generation is stochastic: the saved run, seeded with `"call me"`, produced
  `"call me it is a little and"` for 10 requested words (the OOV guard skips tokens it cannot
  emit).

## Acknowledgements

- *Moby-Dick* by Herman Melville — public domain, via Project Gutenberg.
- [TensorFlow / Keras](https://www.tensorflow.org/) and [Gradio](https://www.gradio.app/).
