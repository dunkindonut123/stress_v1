# AffectNet Facial Expression Classification

This project trains an EfficientNet-B0 classifier on five expression classes from
the AffectNet YOLO-format dataset. The model's class-index order is:

| Model index | Expression | Original YOLO ID |
|---:|---|---:|
| 0 | anger | 0 |
| 1 | sadness | 6 |
| 2 | fear | 3 |
| 3 | happiness | 4 |
| 4 | neutrality | 5 |

Other YOLO classes are excluded. The model flags anger, fear, and sadness as
stress-related predictions.

## Experiment status

- **Baseline (Stage 7):** training completed for 30 epochs. The recorded best
  checkpoint is epoch 29, with validation macro recall `0.7572`; accumulated
  training time was `01:12:27`.
- **Baseline evaluation (Stage 8):** evaluation code is included. Run it to
  produce held-out test metrics; test results are not reported here.
- **E2 (Stage 9):** the separate notebook and runner are prepared. E2 replaces
  the weighted training sampler with ordinary shuffled batches while retaining
  the class-weighted loss. Training and test evaluation have not been run.
- **E3 and E4:** specified experiment variants, but not implemented in the
  current files.

The fixed baseline setup uses seed 42, batch size 32, 224x224 inputs, ImageNet
normalization, Adam, backbone/head learning rates `1e-5`/`2e-4`, weight decay
`1e-4`, a three-epoch linear warm-up from one-third of the base learning rate
followed by cosine decay to 10%, gradient clipping at 1.0, and early stopping
after five epochs without validation macro-recall improvement (maximum 30
epochs). AMP is disabled. The loss is cross-entropy with the Stage 5 class
weights.

## Project files

- `test.ipynb` — baseline workflow, including data preparation, Stage 5
  datasets/loaders, Stage 6 model verification, Stage 7 training, and Stage 8
  test evaluation.
- `E2_experiment.ipynb` — separate copy for E2; it leaves the baseline notebook
  untouched and adds the Stage 9 E2 run.
- `model.py` — EfficientNet-B0 model, class mapping, prediction helper,
  parameter-group builder, and parameter counter.
- `stage8_baseline_eval.py` — helper imported by the Stage 8 notebook cell to
  evaluate the baseline checkpoint, save its confusion matrix, and upsert the
  baseline row in `results.csv`.
- `stage9_e2_experiment.py` — helper imported by the E2 notebook cell. It checks
  the configuration diff, trains/resumes E2, evaluates its best checkpoint,
  saves outputs, and upserts the E2 results row.
- `.gitignore` — excludes the local dataset/output directories and the dlib
  predictor file.

## Running locally

These notebooks are configured for local execution, not Google Colab. They
refuse to read or write paths under `/content`.

Set `AFFECTNET_PROJECT_ROOT` to the local project-output directory if you do not
want to use the default `Path.cwd() / "AffectNet_Expression_Project"`. Set
`AFFECTNET_DATA_ROOT` when relative image paths in `final_dataset.csv` need to
be resolved against the dataset root. Stage 5 reads `final_dataset.csv` from
`AFFECTNET_PROJECT_ROOT`.

Use a Python environment with PyTorch, torchvision, Pillow, NumPy, pandas,
scikit-learn, matplotlib, dlib, and imagehash installed. Stage 6 loads
torchvision's `EfficientNet_B0_Weights.IMAGENET1K_V1`; the first run may need to
download those weights.

For Stages 5–10, start a fresh kernel before a stage sequence and run dependent
stages in that same kernel so their in-memory datasets, loaders, and model
configuration are available. In the E2 notebook, run its Stage 5 and Stage 7
prerequisites before Stage 9. The baseline checkpoint is used to verify the
E2 configuration; the Stage 7 setup can resume from the saved baseline
checkpoint.

## Generated outputs

Generated data, checkpoints, logs, plots, and result tables are written under
`AFFECTNET_PROJECT_ROOT` and are intentionally excluded from Git:

```text
AffectNet_Expression_Project/
├── final_dataset.csv
├── baseline/
│   ├── baseline_best.pt
│   ├── baseline_last.pt
│   ├── baseline_metrics.csv
│   └── baseline_confusion_matrix.png
├── E2/
│   ├── E2_best.pt
│   ├── E2_last.pt
│   ├── E2_metrics.csv
│   └── E2_confusion_matrix.png
└── results.csv
```

`results.csv` contains one row per run ID; rerunning baseline or E2 replaces
that run's row rather than adding a duplicate. The raw YOLO dataset,
`shape_predictor_68_face_landmarks.dat`, Python bytecode caches, and notebook
checkpoints should also remain untracked.
