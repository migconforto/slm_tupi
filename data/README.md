# Data

**English** · [Português](README.pt-BR.md)

| File | Description |
|---|---|
| `dataset_sintetico_aumentado.json` | **SFT training set.** Historical sentences with Gemini's translation as the label (`fonte = "gemini"`) + synthetic pairs generated from *templates* (`fonte = "sintetico"`). Built by `script/build_datasets.py`. |
| `dataset_historico.json` | Historical sentences with the human translation (gold standard). It is the evaluation reference for the historical sentences. Built by `script/build_datasets.py`. |
| `gemini-output_dataset.json` | Raw source of the historical sentences: gold-standard reference (`output`) and Gemini's translation (`output_gemini`). |
| `dataset_augmented.json` | Raw source of the synthetic pairs (records without `instruction`). In the historical records, `output` is the human translation, so it is not used directly in training. |

## Format

Each record is a JSON object with at least:

```json
{ "id": "sint_0001", "input": "ixé kunhã", "output": "Eu sou mulher", "fonte": "sintetico" }
```

The `id` of the historical sentences (`hist_XXXX`) is the same in both generated files, which links Gemini's label to the human translation.

## Generation and split

```bash
python script/build_datasets.py
```

The script removes empty pairs and repeated Tupi sentences (compared after normalizing case, punctuation and apostrophes), including across the historical and synthetic parts.

Each seed (13, 42, 51, 76 and 99) has its own 70/30 training/test split of `dataset_sintetico_aumentado.json`, stored in `splits/seed<N>_train_ids.json` and `splits/seed<N>_val_ids.json`. Before training, `experiments/exp01_hparams/sft_exp01.ipynb` checks the SHA-256 hash of the test ids, and the split actually used is saved in the run folder (`train_dataset.json` and `test_dataset.json`, next to the *checkpoints*). In the test set, the `Referência` column holds the human translation for the historical sentences and the *template* label for the synthetic ones. The exploratory configuration (`notebooks/sft.ipynb`) used a single split, with seed 13.
