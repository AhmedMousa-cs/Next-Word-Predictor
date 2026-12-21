# Next-Word-Predictor

Next-word prediction with a **Bidirectional LSTM** trained on the text of *Moby-Dick*,
implemented in a single Jupyter/Colab notebook with a **Gradio** playground that shows the
**top-5 next-word predictions** (with probabilities) at every generation step.

The dataset is included in the repository, so the notebook runs out of the box.

## Dataset

- **File:** [`data/Novel - Moby-Dick By Herman Melville.txt`](data/Novel%20-%20Moby-Dick%20By%20Herman%20Melville.txt)
- **Source:** [Project Gutenberg eBook #2701](https://www.gutenberg.org/ebooks/2701) —
  the official UTF-8 text (`https://www.gutenberg.org/cache/epub/2701/pg2701.txt`), 1,276,315 bytes
  (SHA-256 `b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d`).
- **License:** *Moby-Dick* by Herman Melville (1851) is in the public domain; the downloaded
  file keeps the original Project Gutenberg header and license.
- **How the notebook uses it:** `load_and_clean_text` strips the Project Gutenberg
  header/footer and the title-page/front matter, keeping the novel body from
  `CHAPTER 1. Loomings.` to the final line (`... only found another orphan.`), then lowercases
  and collapses whitespace. On the included file this yields **1,188,994 characters** and
  **7,142 sentences**.

## Saved run results

Numbers below come from the preserved notebook outputs (`Next_word_predictor.ipynb`), which
were produced from a near-identical copy of the novel. A fresh run on the included
Project Gutenberg file reproduces the same pipeline with almost the same corpus size, so the
sequence counts and metrics shift only slightly.

| Stage | Result |
|---|---|
| Corpus | 1,189,936 characters cleaned from *Moby-Dick* in the saved run (1,188,994 with the included file) |
| Sentences | 7,112 in the saved run (7,142 with the included file; split on `.`, keeping sentences longer than 10 characters) |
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
2. **Data preprocessing** — finds the included Moby-Dick file (repo root, `data/`, or the
   Colab `/content/` paths), strips the Project Gutenberg wrapper and front matter, lowercases,
   and splits into sentences.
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

1. Clone or upload this repository to Colab (or open `Next_word_predictor.ipynb` from Colab
   after copying the repo folder there). The dataset is already inside the repo.
2. Select **Runtime → Run all**. In the saved run each epoch took roughly 4–5 minutes, so
   training the full model takes about an hour unless early stopping kicks in.
3. The final cell launches the Gradio app with `share=True`, which prints a temporary public
   link (change to `share=False` for local use).

### Locally

```bash
pip install -r requirements.txt
jupyter notebook Next_word_predictor.ipynb
```

Run the notebook with the repository root as the working directory; the data cell looks for the
text file next to the notebook and under `data/`. Trained artifacts are written to the current
working directory.

## Repository structure

```
Next_word_predictor.ipynb                          # training + evaluation + generation + Gradio UI
data/Novel - Moby-Dick By Herman Melville.txt      # Project Gutenberg #2701 text (public domain)
requirements.txt                                   # TensorFlow, NumPy, Matplotlib, Gradio
.gitattributes                                     # keeps the dataset byte-for-byte (no LF conversion)
README.md
.gitignore
```

## Notes

- The dataset **is included** under `data/`. Trained weights and tokenizer/config pickles are
  **not** included; the notebook regenerates them. Cell outputs from the original run are
  preserved.
- Changes applied to the uploaded notebook copy:
  - removed a stray leading `+` from the first line of the first code cell (a copy/paste
    artifact that caused a `SyntaxError`);
  - the data cell now locates the bundled dataset (repo root / `data/`, plus Colab paths) and
    trims the Project Gutenberg header/footer and front matter before cleaning.
- Generation is stochastic: the saved run, seeded with `"call me"`, produced
  `"call me it is a little and"` for 10 requested words (the OOV guard skips tokens it cannot
  emit).

## Acknowledgements

- *Moby-Dick* by Herman Melville — public domain, text from
  [Project Gutenberg #2701](https://www.gutenberg.org/ebooks/2701).
- [TensorFlow / Keras](https://www.tensorflow.org/) and [Gradio](https://www.gradio.app/).
