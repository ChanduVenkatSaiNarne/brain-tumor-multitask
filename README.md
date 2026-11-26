# Brain tumour segmentation and classification on MRI

One PyTorch model looks at a single contrast-enhanced MRI slice, outlines the tumour, and says which type it is: meningioma, glioma or pituitary. Everything is evaluated on patients the model never saw.

This is a research and teaching project. It has not been validated for clinical use.

The full write-up is in [docs/brain-tumor-multitask_paper.pdf](docs/brain-tumor-multitask_paper.pdf) (also as [Word](docs/brain-tumor-multitask_paper.docx)). Every experiment, including the ones that did not work, is recorded in [RESEARCH_LOG.md](RESEARCH_LOG.md), and the raw outputs are in [results/](results/).

## Results so far

Both versions were tested on the same 35 held-out patients (454 slices).

| Metric | v1: U-Net from scratch | v2: U-Net++ on EfficientNet-B3 |
|---|---|---|
| Tumour outline, Dice (mean ± SD) | 0.740 ± 0.294 | 0.811 ± 0.232 |
| Dice, meningioma | 0.858 | 0.913 |
| Dice, glioma | 0.590 | 0.707 |
| Dice, pituitary | 0.875 | 0.895 |
| Tumour-type accuracy | 93.8% | 95.2% |
| Macro-F1 | 0.923 | 0.938 |
| Parameters | 7.83 M | 13.63 M |

v2 confusion matrix (rows are the true type, columns the predicted type):

| | Meningioma | Glioma | Pituitary | Recall |
|---|---|---|---|---|
| Meningioma | 71 | 10 | 2 | 0.855 |
| Glioma | 9 | 200 | 1 | 0.952 |
| Pituitary | 0 | 0 | 161 | 1.000 |
| Precision | 0.888 | 0.952 | 0.982 | |

Glioma outlines improved the most (+0.12 Dice). Gliomas grow into the surrounding brain, so their edges are hard to see, and the pretrained encoder and stronger augmentation helped most there. Every pituitary slice is now typed correctly. Most of the remaining errors are meningiomas and gliomas mistaken for each other (19 of 22).

These numbers come from one split of 35 patients, so a difference of one or two points in accuracy is within the noise. The 5-fold cross-validation described below will give a firmer estimate.

![Pipeline, architecture, training, inference and results](docs/figure1.png)

The same six test slices predicted by v1 (top block) and v2 (bottom block). Green is the expert outline, red is the model:

![Example predictions, v1 vs v2](docs/figure3_predictions.png)

## How the models work

Both models share one encoder between two outputs: a tumour mask and a tumour type. You pick the model with `--arch`.

v2 (the default, `--arch unetplusplus --encoder efficientnet-b3`):

| Part | Details |
|---|---|
| Input | One 256 × 256 slice, scaled to its 0.5–99.5 percentile range, then normalised with ImageNet statistics |
| Encoder | EfficientNet-B3 pretrained on ImageNet, with its first layer adapted to one channel |
| Mask decoder | U-Net++, whose nested skip connections help with fine edges, ending in a 1 × 1 convolution |
| Type head | Global average pooling on the deepest encoder features, dropout 0.4, then a linear layer to 3 classes |
| Mask loss | Binary cross-entropy plus soft Dice computed per slice, which is how the test Dice is measured |
| Type loss | Cross-entropy with class weights (meningioma is the smallest class) and label smoothing of 0.05, weighted 0.5 |
| Prediction | Each slice is predicted as is and mirrored, the two are averaged, and only the largest tumour region is kept |

v1 (the baseline, `--arch unet`) is a four-level U-Net trained from scratch: convolution blocks of 32 to 256 channels with max-pooling, a 512-channel bottleneck with dropout 0.3, a matching decoder, and a small classification head (pooling, 128 units, dropout 0.4, 3 classes). It has 7.83 M parameters.

## Data

The models use Jun Cheng's [Figshare brain tumour dataset](https://doi.org/10.6084/m9.figshare.1512427) (CC BY 4.0): 3,064 T1-weighted contrast-enhanced slices from 233 patients. Each slice has a tumour outline drawn by a radiologist, the tumour type and an anonymised patient ID. There are 708 meningioma, 1,426 glioma and 930 pituitary slices. Every slice contains a tumour, so there is no "no tumour" class.

Unzip the download anywhere. The loader searches subfolders and skips `cvind.mat`. To use your own data, provide an image folder, a mask folder with matching filenames, and a `labels.csv` with the columns `filename,label,patient_id`.

## Training settings (v2)

| Setting | Value |
|---|---|
| Split | 70 / 15 / 15 by patient, so no patient appears in more than one part (v1 used the same split) |
| Optimiser | AdamW, one-cycle learning rate peaking at 3e-4, weight decay 1e-4, gradient clipping |
| Epochs | Up to 80, stopping early after 20 epochs without improvement |
| Model selection | The epoch with the best average of validation Dice and validation accuracy |
| Batch size | 16 |
| Augmentation | Flips, rotation up to 15°, zoom 0.85–1.15, shifts up to 8%, gamma, brightness, contrast and light noise |
| Precision | Mixed precision on GPU |
| Seed | 42 |

v1 used Adam at 1e-4, batch size 8, only flips and brightness/contrast changes, and kept the epoch with the lowest validation loss.

## Cross-validation and the leakage experiment

Many papers on this dataset split the data by slice, which lets neighbouring slices of the same patient end up in both training and test. `cv_tumor.py` measures how much that inflates the scores:

| Protocol | What it does |
|---|---|
| `--split patient` | 5 folds, with all slices of a patient kept in one fold. This is the honest estimate, reported as mean ± SD. |
| `--split slice` | 5 folds with slices shuffled one by one, so most test patients also appear in training. This reproduces the common protocol. |

Folds are balanced by tumour type. Each finished fold is saved, so rerunning the command after a Colab disconnect picks up where it stopped.

```bash
python cv_tumor.py --figshare-dir DATA --out cv --split both --epochs 40
python cv_tumor.py --out cv --summary-only        # writes cv/cv_summary.json and cv/cv_summary.csv
```

The results will be added here and to the research log once all folds have run.

## Running it

In Google Colab, open `colab_train_tumor.ipynb` (*File → Open notebook → GitHub*), choose a GPU runtime and run the cells in order. Section 10 runs the cross-validation.

On Windows with VS Code:

1. Clone the repo and open the folder. Install the recommended extensions when asked.
2. Run the setup once in a terminal. It creates `.venv`, installs PyTorch with GPU support and checks that the GPU is found.
   ```powershell
   powershell -ExecutionPolicy Bypass -File setup_windows.ps1
   ```
3. Select `.venv` as the Python interpreter.
4. In Run and Debug, start "Quick test (2 epochs)" first, then "Full training". Use the "batch 4" configuration if the GPU runs out of memory.

The VS Code configurations expect the data in `Downloads\1512427`; change the path in `.vscode/launch.json` if yours is elsewhere. From a terminal:

```powershell
python train_tumor.py --figshare-dir "$HOME\Downloads\1512427" --out test_run --epochs 2
python train_tumor.py --figshare-dir "$HOME\Downloads\1512427" --out models
```

Each run writes three files to `--out`:

- `unet_tumor_multitask_best.pt`: the selected model, with its architecture and class names
- `history_tumor.csv`: loss, Dice and accuracy for every epoch
- `test_results_tumor.json`: test Dice (overall and per type), accuracy, macro-F1, the confusion matrix and the test patient IDs

## Files

| File | Purpose |
|---|---|
| `model.py` | v1 and v2 models, checkpoint loading, prediction with flip averaging |
| `data_utils.py` | Data loading, patient-level and k-fold splits, metrics |
| `train_tumor.py` | Training and test evaluation |
| `cv_tumor.py` | 5-fold cross-validation and the leakage experiment |
| `colab_train_tumor.ipynb` | The whole workflow in Google Colab |
| `setup_windows.ps1` | One-time Windows setup |
| `.vscode/` | VS Code run configurations |
| `docs/` | The paper and its figures |
| `results/` | Raw outputs from every run |
| `RESEARCH_LOG.md` | What was tried, what happened and what came next |

## Citation

Cheng, J. (2017). *Brain tumor dataset*. Figshare. https://doi.org/10.6084/m9.figshare.1512427

Cheng, J. et al. (2015). Enhanced performance of brain tumor classification via tumor region augmentation and partition. *PLoS ONE* 10(10): e0140381.
