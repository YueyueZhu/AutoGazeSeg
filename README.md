<div align="center">

# 👁️ AutoGazeSeg

### Advancing Gaze-Supervised Medical Image Segmentation with Automatic Pseudo-Mask Generation and Calibration

**Automatic pseudo masks · Prototype-guided calibration · Four medical benchmarks**

</div>

The [Technical Supplement (PDF)](Technical%20Supplement.pdf) contains the supplementary material for this paper.

---

## ✨ Highlights

| 🎯 Automatic supervision | 🧩 Prototype calibration | 🔁 Reproducible workflow |
|:---:|:---:|:---:|
| Generates two pseudo masks from gaze maps and SAM | Refines uncertain pixels using image features and appearance | Trains and tests each dataset with one script |

- ✅ Kvasir-SEG, NCI-ISBI, ISIC, and BraTS 2019 are supported.
- ✅ Fixed splits, gaze fixation CSVs where available, and structured descriptions are included.
- ✅ Data paths, output folders, GPU, and random seed can be changed.

## 🧠 Method Overview

![AutoGazeSeg framework](assets/framework.png)

## 🗂️ Dataset Scripts

Each entry script trains one dataset and then evaluates its saved checkpoint.

| Dataset | Image type | Entry script |
|---|---|---|
| 🩺 Kvasir-SEG | Endoscopic images | `train_test_kvasir.sh` |
| 🧬 NCI-ISBI | Prostate MR images | `train_test_nci.sh` |
| 🔬 ISIC | Dermoscopic images | `train_test_isic.sh` |
| 🧠 BraTS 2019 | Brain MR images | `train_test_brats2019.sh` |

## ⚙️ Installation

Use **Python 3.10+** and an **NVIDIA GPU**. Run all commands from the AutoGazeSeg folder.

1. Create and activate an environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install CUDA-enabled PyTorch and TorchVision by following the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

3. Install all dependencies for training, evaluation, embedding generation, and pseudo-mask generation:

```bash
pip install -r requirements.txt
```

## 🧱 Data Preparation

Follow these steps for the dataset you want to use.

### 1. Download the Data

| Dataset | Download and preparation |
|---|---|
| Kvasir-SEG | Download [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/). Follow [GazeMedSeg](https://github.com/med-air/GazeMedSeg) to generate gaze heatmaps and CRF maps. |
| NCI-ISBI | Download the [training and test data](https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/), then follow [GazeMedSeg](https://github.com/med-air/GazeMedSeg) for slice preprocessing and gaze/CRF generation. |
| ISIC | Use the [FGI data download](https://drive.google.com/drive/folders/1vdB6vAPb2scsa4BXRyolGKro0DiAxgKc?usp=drive_link) and follow its [data instructions](https://github.com/jingkunchen/FGI#datasets). |
| BraTS 2019 | Download the [prepared data](https://drive.google.com/file/d/1anFdPNeUbU-rtMFCRQ0qiHoX0L5QBpI2/view?usp=drive_link), which include `images`, `masks`, and `gaze`. |

For Kvasir-SEG and NCI-ISBI, you can also use the [GazeMedSeg preprocessed data](https://drive.google.com/drive/folders/1XjgQ27R8zT8ymOTXohgl8HXntPEUbIXj?usp=sharing). If preparing them yourself, use its [NCI slice notebook](https://github.com/med-air/GazeMedSeg/blob/main/notebooks/preprocess/process_nci-isbi.ipynb) and [gaze/CRF notebooks](https://github.com/med-air/GazeMedSeg/tree/main/notebooks/gaze_annotation).

The paper uses these splits:

| Dataset | Training split | Test split |
|---|---:|---:|
| Kvasir-SEG | 900 images | 100 images |
| NCI-ISBI | 60 volumes / 789 retained slices | 10 volumes / 117 retained slices |
| ISIC | 800 images | 200 images |
| BraTS 2019 | 4,495 slices | 878 slices |

### 2. Arrange the Files and Copy the Splits

Create a folder for your dataset under `data/` and arrange its files as follows:

```text
data/
└── <dataset>/
    ├── train.txt
    ├── test.txt
    ├── images/
    ├── masks/
    ├── gaze/
    │   └── crf_compat1/
    ├── embeddings/
    └── pseudo_masks/
        ├── labelshigh/
        └── labelslow/
```

Put both training and test images in `images/`, and their ground-truth masks in `masks/`. Keep the original filenames. The `embeddings/` and `pseudo_masks/` folders will be created by the commands below.

**Copy `train.txt` and `test.txt` from the source folder to the matching destination:**

| Dataset | Copy from | Copy to |
|---|---|---|
| Kvasir-SEG | `Splits_Fixation_Descripation/Kvasir_SEG/` | `data/Kvasir-SEG/` |
| NCI-ISBI | `Splits_Fixation_Descripation/NCI_ISBI/` | `data/NCI-ISBI/` |
| ISIC | `Splits_Fixation_Descripation/ISIC/` | `data/ISIC/` |
| BraTS 2019 | `Splits_Fixation_Descripation/BraTS_2019/` | `data/BraTS2019/` |

Keep `descriptions.json` and the fixation CSVs in their original dataset folders under `Splits_Fixation_Descripation/`. The commands below read them from there. ISIC has no fixation CSV.

Images, ground-truth masks, and embeddings are required for both splits. Only training samples need pseudo masks; these provide the training supervision.

Expected filenames (`<id>` is the sample name in `train.txt` or `test.txt`):

| Dataset | Image | Ground truth | High mask | Low mask | Text embedding |
|---|---|---|---|---|---|
| Kvasir-SEG | `images/<id>.jpg` | `masks/<id>.jpg` | `labelshigh/<id>.jpg` | `labelslow/<id>.jpg` | `embeddings/<id>.npy` |
| NCI-ISBI | `images/<id>.dcm` | `masks/<id>.png` | `labelshigh/<id>.png` | `labelslow/<id>.png` | `embeddings/<id>.npy` |
| ISIC | `images/<id>.jpg` | `masks/<id>.png` | `labelshigh/<id>.jpg` | `labelslow/<id>.jpg` | `embeddings/<id>.npy` |
| BraTS 2019 | `images/<id>.png` | `masks/<id>.png` | `labelshigh/<id>.png` | `labelslow/<id>.png` | `embeddings/<id>.npy` |

The high/low mask paths are inside `pseudo_masks/`. Put the CRF maps in `gaze/crf_compat1/`, or change `--mask-input` below to their actual location. **CRF files must use `.jpg` for Kvasir-SEG/ISIC and `.png` for NCI-ISBI/BraTS**, because the generated pseudo masks keep the same suffix.

### 3. Download the Model Weights

Create a `weights/` folder in AutoGazeSeg. Download the two models and place them as shown below:

| Model | Download | Save to |
|---|---|---|
| Qwen3-Embedding-4B | [Model files](https://huggingface.co/Qwen/Qwen3-Embedding-4B/tree/main) | `weights/Qwen3-Embedding-4B/` |
| SAM ViT-H | [sam_vit_h_4b8939.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) | `weights/sam_vit_h_4b8939.pth` |

For Qwen, download the **complete model folder**, including the weights, configuration, and tokenizer files.

```text
weights/
├── Qwen3-Embedding-4B/
└── sam_vit_h_4b8939.pth
```

### 4. Generate Embeddings

The descriptions are already included. Run the command for your dataset to create one `.npy` embedding per image, covering both training and test samples.

**Kvasir-SEG**

```bash
python getEmbedding_QWen_token.py \
    --input-json Splits_Fixation_Descripation/Kvasir_SEG/descriptions.json \
    --model-path weights/Qwen3-Embedding-4B \
    --output-dir data/Kvasir-SEG/embeddings \
    --device cuda:0 \
    --max-length 256
```

**NCI-ISBI**

```bash
python getEmbedding_QWen_token.py \
    --input-json Splits_Fixation_Descripation/NCI_ISBI/descriptions.json \
    --model-path weights/Qwen3-Embedding-4B \
    --output-dir data/NCI-ISBI/embeddings \
    --device cuda:0 \
    --max-length 256
```

**ISIC**

```bash
python getEmbedding_QWen_token.py \
    --input-json Splits_Fixation_Descripation/ISIC/descriptions.json \
    --model-path weights/Qwen3-Embedding-4B \
    --output-dir data/ISIC/embeddings \
    --device cuda:0 \
    --max-length 256
```

**BraTS 2019**

```bash
python getEmbedding_QWen_token.py \
    --input-json Splits_Fixation_Descripation/BraTS_2019/descriptions.json \
    --model-path weights/Qwen3-Embedding-4B \
    --output-dir data/BraTS2019/embeddings \
    --device cuda:0 \
    --max-length 256
```

The output shape is `[1, 256, 2560]`. Keep `--max-length 256` and the default fixed-length output for training.

### 5. Generate Pseudo Masks

Run the command for your dataset. **Kvasir-SEG, NCI-ISBI, and BraTS use boxes and gaze points (`both`). ISIC uses only boxes (`boxes`), since it has no fixation CSV.**

**Kvasir-SEG**

```bash
python segment-anything/prompt_sam_gaze_Box_Point_dcm_window.py \
    --input data/Kvasir-SEG/images \
    --mask-input data/Kvasir-SEG/gaze/crf_compat1 \
    --gaze-csv Splits_Fixation_Descripation/Kvasir_SEG/kvasir_fixation.csv \
    --output data/Kvasir-SEG/pseudo_masks \
    --checkpoint weights/sam_vit_h_4b8939.pth \
    --model-type vit_h --prompts both --window-selection graph_density --low-vote-ratio 0.50
```

**NCI-ISBI**

```bash
python segment-anything/prompt_sam_gaze_Box_Point_dcm_window.py \
    --input data/NCI-ISBI/images \
    --mask-input data/NCI-ISBI/gaze/crf_compat1 \
    --gaze-csv Splits_Fixation_Descripation/NCI_ISBI/nci-isbi_fixation.csv \
    --output data/NCI-ISBI/pseudo_masks \
    --checkpoint weights/sam_vit_h_4b8939.pth \
    --model-type vit_h --prompts both --window-selection graph_density --low-vote-ratio 0.50
```

**ISIC**

```bash
python segment-anything/prompt_sam_gaze_Box_Point_dcm_window.py \
    --input data/ISIC/images \
    --mask-input data/ISIC/gaze/crf_compat1 \
    --gaze-csv "" \
    --output data/ISIC/pseudo_masks \
    --checkpoint weights/sam_vit_h_4b8939.pth \
    --model-type vit_h --prompts boxes --window-selection graph_density --low-vote-ratio 0.50
```

**BraTS 2019**

```bash
python segment-anything/prompt_sam_gaze_Box_Point_dcm_window.py \
    --input data/BraTS2019/images \
    --mask-input data/BraTS2019/gaze/crf_compat1 \
    --gaze-csv Splits_Fixation_Descripation/BraTS_2019/fixation.csv \
    --output data/BraTS2019/pseudo_masks \
    --checkpoint weights/sam_vit_h_4b8939.pth \
    --model-type vit_h --prompts both --window-selection graph_density --low-vote-ratio 0.50
```

Use CRF maps for the **training samples**. This is especially important for NCI-ISBI, whose fixation CSV covers only the training split. The script matches images and CRF maps by the filename without its extension; it does not read `train.txt`. In `both` mode, missing fixation records cause the script to sample points from the CRF map instead.

Training uses the generated `pseudo_masks/labelshigh/` and `pseudo_masks/labelslow/` folders. The SAM script currently uses **GPU 0**.

## 🚀 Training and Evaluation

### ▶️ Train and Test

Run the command for your dataset. It trains the model and then tests the saved checkpoint. `SEED` sets the random seed; `DEVICE` selects the GPU.

```bash
SEED=0 DEVICE=0 bash train_test_kvasir.sh
SEED=0 DEVICE=0 bash train_test_nci.sh
SEED=0 DEVICE=0 bash train_test_isic.sh
SEED=0 DEVICE=0 bash train_test_brats2019.sh
```

The reported results use seeds `0`, `100`, and `10000`. Launch each seed separately:

```bash
SEED=0 DEVICE=0 bash train_test_nci.sh
SEED=100 DEVICE=0 bash train_test_nci.sh
SEED=10000 DEVICE=0 bash train_test_nci.sh
```

If your dataset is stored elsewhere, set `DATA_ROOT`:

```bash
DATA_ROOT=/path/to/NCI-ISBI bash train_test_nci.sh
```

Keep `embeddings/` and `pseudo_masks/` inside that dataset folder, as shown above.

### 🔎 Evaluation Only

To test an existing checkpoint, set `EVAL_ONLY=1` and its path. For example:

```bash
EVAL_ONLY=1 \
CKPT_PATH=outputs/checkpoints/AutoGazeSeg_nci_seed0.pth \
bash train_test_nci.sh
```

Use a checkpoint trained for the same dataset.

## 🎛️ Configuration

The default settings are ready to use. Open the tables below if you need to change paths or training settings.

<details>
<summary><strong>Paths and training options</strong></summary>

| Variable | Purpose | Default |
|---|---|---|
| `PYTHON` | Python executable | `python` |
| `DATA_ROOT` | Dataset directory | `data/<dataset>` |
| `EMBEDDING_ROOT` | Precomputed text embeddings | `<DATA_ROOT>/embeddings` |
| `PSEUDO_HIGH_ROOT` | High-confidence pseudo masks | `<DATA_ROOT>/pseudo_masks/labelshigh` |
| `PSEUDO_LOW_ROOT` | Low-confidence pseudo masks | `<DATA_ROOT>/pseudo_masks/labelslow` |
| `OUTPUT_ROOT` | Common output directory | `outputs` |
| `RESULTS_DIR` | Predictions and metric tables | `<OUTPUT_ROOT>/results` |
| `LOG_DIR` | Training logs | `<OUTPUT_ROOT>/logs` |
| `CHECKPOINT_DIR` | Model checkpoints | `<OUTPUT_ROOT>/checkpoints` |
| `SEED` | Random seed | `0` |
| `DEVICE` | Visible CUDA device | `0` |
| `BATCH_SIZE` | Training batch size | `8` |
| `SPATIAL_SIZE` | Training and inference size | `224` |
| `DATA_SIZE_RATE` | Fraction of each split used | `1` |
| `MAX_ITE` | Training iterations | `15000` |
| `NUM_WORKERS` | Data-loader workers | `4` |
| `FP16` | Mixed precision switch | `1` |
| `VAL_STEP` | Validation interval | `100` |
| `LOG_STEP` | Logging interval | `100` |
| `PPC_WEIGHT` | Calibration weight λ<sub>p</sub> | `1.0` |
| `FEATURE_DISTILLATION_WEIGHT` | Feature-distillation weight λ<sub>c</sub> | `0.5` |
| `IMAGE_PROTO_BLEND` | Image-prototype blend α | `0.25` |
| `EVAL_ONLY` | Skip training and evaluate | `0` |
| `CKPT_PATH` | Evaluation checkpoint | Dataset/seed checkpoint |
| `SAVE_NAME` | Result subdirectory | `AutoGazeSeg_<dataset>_seed<SEED>` |

</details>

<details>
<summary><strong>Default training and pseudo-mask settings</strong></summary>

| Setting | Value |
|---|---:|
| Training iterations | 15,000 |
| Batch size | 8 |
| Input size | 224 × 224 |
| Optimizer | SGD |
| Learning rate | 1×10<sup>−2</sup> → 1×10<sup>−4</sup> |
| Repeated-run seeds | 0, 100, 10000 |
| Candidate response levels | 0.01–0.99 (99 levels) |
| Candidate interval δ | 0.01 |
| Node weight λ<sub>n</sub> | 0.4 |
| Edge weight λ<sub>e</sub> | 0.6 |
| Minimum graph-edge IoU | 0.70 |
| Greedy search seeds | 8 |
| Target family size | 24 |
| Voting ratio ρ | 0.50 |
| Image-prototype blend α | 0.25 |
| Calibration weight λ<sub>p</sub> | 1.0 |
| Feature-distillation weight λ<sub>c</sub> | 0.5 |
| Prototype metric weight | 0.25 |
| Feature / image prototype temperature | 0.15 / 0.50 |

</details>

## 📦 Outputs

```text
outputs/
├── checkpoints/
│   └── AutoGazeSeg_<dataset>_seed<seed>.pth
├── logs/
└── results/
    └── AutoGazeSeg_<dataset>_seed<seed>/
        ├── pred_png/
        ├── label_png/
        ├── per_case_metrics.csv
        └── summary_metrics.csv
```

`per_case_metrics.csv` lists each test sample; `summary_metrics.csv` summarizes that run. The paper reports the mean and standard deviation across the three seeds (`0`, `100`, `10000`), using each run's test mean—not the sample standard deviation within a single CSV.

## 📈 Paper-Reported Results

Results below are reported in the paper. This repository provides the AutoGazeSeg implementation.

### 🩺 Kvasir-SEG and NCI-ISBI

| Method | Supervision | Kvasir-SEG Dice (%) | NCI-ISBI Dice (%) | Annotation time (hrs) |
|---|---|---:|---:|---:|
| UNet | Full | 82.12 ± 1.11 | 80.58 ± 0.48 | 18.7 |
| nnUNet | Full | 85.37 ± 0.48 | 81.54 ± 0.45 | 18.7 |
| BoxInst | Box | 65.72 ± 2.97 | 73.78 ± 1.15 | 3.1 |
| BoxTeacher | Box | 73.33 ± 1.30 | 75.60 ± 1.15 | 3.1 |
| PointSup | Point | 73.05 ± 1.64 | 73.46 ± 4.71 | 4.8 |
| AGMM | Point | 75.57 ± 0.84 | 73.86 ± 1.26 | 4.8 |
| AGMM | Scribble | 67.23 ± 1.02 | 72.70 ± 1.03 | 2.6 |
| CycleMix | Scribble | 76.43 ± 0.65 | 73.41 ± 1.09 | 2.6 |
| ShapePU | Scribble | 77.26 ± 0.73 | 73.06 ± 1.18 | 2.6 |
| ScribFormer | Scribble | 75.69 ± 0.48 | 74.31 ± 1.29 | 2.6 |
| TransUNet | Gaze | 70.38 ± 0.86 | 75.46 ± 1.20 | 2.2 |
| UNet | Gaze | 73.74 ± 0.94 | 74.75 ± 1.58 | 2.2 |
| nnUNet | Gaze | 74.42 ± 0.92 | 77.20 ± 1.03 | 2.2 |
| GazeMedSeg | Gaze | 77.80 ± 1.02 | 77.64 ± 0.57 | 2.2 |
| GiTNet | Gaze | 76.86 ± 0.23 | 78.98 ± 0.04 | 2.2 |
| FGI | Gaze | 80.78 ± 0.11 | 80.53 ± 0.49 | 2.2 |
| **AutoGazeSeg** | **Gaze** | **86.94 ± 0.09** | **82.31 ± 0.10** | **2.2** |

### 🔬 ISIC

| Method | Supervision | Dice (%) | IoU (%) | HD95 |
|---|---|---:|---:|---:|
| UNet | Full | 88.17 ± 0.10 | 80.97 ± 0.05 | 7.96 ± 0.34 |
| nnUNet | Full | 88.96 ± 0.18 | 81.98 ± 0.29 | 7.70 ± 0.20 |
| UNet | Gaze | 82.95 ± 0.45 | 73.28 ± 0.61 | 11.65 ± 0.37 |
| TransUNet | Gaze | 80.05 ± 0.67 | 69.61 ± 0.78 | 13.90 ± 0.27 |
| nnUNet | Gaze | 82.27 ± 0.50 | 72.38 ± 0.70 | 11.87 ± 0.14 |
| GiTNet | Gaze | 77.86 ± 0.29 | 66.49 ± 0.42 | 12.03 ± 0.13 |
| GazeMedSeg | Gaze | 82.91 ± 0.02 | 73.38 ± 0.07 | 10.35 ± 0.47 |
| FGI | Gaze | 84.22 ± 0.17 | 75.10 ± 0.21 | 10.76 ± 0.44 |
| **AutoGazeSeg** | **Gaze** | **87.59 ± 0.51** | **79.72 ± 0.76** | **8.14 ± 0.28** |

### 🧠 BraTS 2019

| Method | Supervision | Dice (%) | IoU (%) | HD95 |
|---|---|---:|---:|---:|
| UNet | Full | 91.52 ± 0.28 | 84.89 ± 0.43 | 8.48 ± 0.54 |
| nnUNet | Full | 91.85 ± 0.06 | 85.39 ± 0.10 | 8.99 ± 0.14 |
| UNet | Gaze | 68.42 ± 0.40 | 52.86 ± 0.70 | 21.87 ± 0.14 |
| TransUNet | Gaze | 67.56 ± 0.10 | 51.48 ± 0.18 | 21.50 ± 0.37 |
| nnUNet | Gaze | 67.24 ± 0.37 | 51.19 ± 0.40 | 22.23 ± 0.51 |
| GiTNet | Gaze | 77.84 ± 0.16 | 65.06 ± 0.25 | 17.61 ± 0.48 |
| GazeMedSeg | Gaze | 79.96 ± 0.68 | 67.82 ± 0.86 | 14.49 ± 0.56 |
| FGI | Gaze | 77.98 ± 2.26 | 64.95 ± 3.08 | 20.02 ± 0.79 |
| **AutoGazeSeg** | **Gaze** | **86.17 ± 0.26** | **76.83 ± 0.44** | **12.10 ± 0.54** |

### 🖼️ Qualitative Comparison

![Qualitative segmentation comparison](assets/qualitative.png)

## References and Acknowledgements

If you use this work, please cite **AutoGazeSeg: Advancing Gaze-Supervised Medical Image Segmentation with Automatic Pseudo-Mask Generation and Calibration**.

We acknowledge the following projects and resources:

- [GazeMedSeg](https://github.com/med-air/GazeMedSeg): gaze annotations and preprocessing for Kvasir-SEG and NCI-ISBI.
- [FGI](https://github.com/jingkunchen/FGI): the referenced ISIC data and gaze resources.
- [Segment Anything](https://github.com/facebookresearch/segment-anything): the SAM implementation and ViT-H checkpoint.
- [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-4B): the pretrained text encoder.

Please also follow the citation instructions of the datasets and upstream projects used in your experiments.

## License

See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). SAM has its [upstream license](segment-anything/LICENSE); datasets and model weights follow their source terms.
