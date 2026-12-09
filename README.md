<div align="center">

# 👁️ AutoGazeSeg

### Advancing Gaze-Supervised Medical Image Segmentation with Automatic Pseudo-Mask Generation and Calibration

**Automatic pseudo masks · Prototype-guided calibration · Four medical benchmarks**

</div>

---

## ✨ Highlights

| 🎯 Automatic supervision | 🧩 Prototype calibration | 🔁 Reproducible workflow |
|:---:|:---:|:---:|
| Selects stable dual pseudo masks without a manually chosen response threshold | Calibrates ambiguous pixels with feature and image-appearance prototypes | Each dataset script performs training and then automatically evaluates the saved checkpoint |

- ✅ Kvasir-SEG, NCI-ISBI, ISIC, and BraTS 2019 are supported.
- ✅ Fixed splits, gaze fixation CSVs where available, and structured descriptions are included.
- ✅ Training data paths, output paths, devices, seeds, and hyperparameters are configurable.

![Motivation and automatic pseudo-mask generation](assets/motivation.png)

## 🧠 Method Overview

AutoGazeSeg learns from gaze-derived supervision through three connected stages.

### 1. 🎯 Automatic Pseudo-Mask Generation

CRF-refined gaze maps are sampled at multiple response levels and converted into prompts for SAM. Kvasir-SEG, NCI-ISBI, and BraTS 2019 use boxes plus gaze fixation points; ISIC uses boxes because its supplied data have no fixation CSV. A level-stability graph combines candidate quality with inter-mask consistency. Greedy graph search selects a stable candidate family:

- the family intersection forms the high-confidence mask $M_{\mathrm{high}}$;
- family voting forms the low-confidence mask $M_{\mathrm{low}}$.

Training enforces the nesting relation:

$$
M_{\mathrm{high}} \subseteq M_{\mathrm{low}}.
$$

### 2. 💬 Text-Guided Dual-Branch Segmentation

Target-aware text embeddings are injected into two U-Net branches through cross-attention. The high-confidence branch receives $M_{\mathrm{high}}$, while the low-confidence branch receives $M_{\mathrm{low}}$.

The direct supervision objective is:

$$
\mathcal{L}_{\mathrm{SUP}} = \mathcal{L}_{\mathrm{wbd}}\left(P_1, M_{\mathrm{high}}\right) + \mathcal{L}_{\mathrm{wbd}}\left(P_2, M_{\mathrm{low}}\right),
$$

where $\mathcal{L}_{\mathrm{wbd}}$ denotes weighted BCE-Dice loss. Direct supervision uses unit pixel weights for both branches. In the uncertain region, the high branch has target `0` and the low branch has target `1`.

### 3. 🧩 Prototype-Guided Pseudo-Mask Calibration

The dual masks partition each image into reliable foreground, reliable background, and an uncertain region:

$$
R^{+}=M_{\mathrm{high}},
\qquad
R^{-}=1-M_{\mathrm{low}},
\qquad
U=M_{\mathrm{low}}-M_{\mathrm{high}}.
$$

Feature prototypes and image-appearance prototypes estimate the foreground probability of each uncertain pixel:

$$
a_m=\left(1-\alpha\right)a_m^{F}+\alpha a^{I},\qquad\alpha=0.25.
$$

The calibrated soft pseudo mask for branch $m$ is:

$$
S_m=R^{+}+U a_m.
$$

Cross-branch calibration exchanges these soft masks, with feature-guided image/target mixing and image perturbations in the implementation:

$$
\mathcal{L}_{\mathrm{PPC}}=\mathcal{L}_{\mathrm{wbd}}\left(P_1,S_2\right)+\mathcal{L}_{\mathrm{wbd}}\left(P_2,S_1\right).
$$

The training objective, including the prototype regularizer and ramp-up used by the implementation, is:

$$
\mathcal{L}_{\mathrm{total}}=\mathcal{L}_{\mathrm{SUP}}+r(t)\left[\lambda_p\left(\mathcal{L}_{\mathrm{PPC}}+\mathcal{L}_{\mathrm{proto}}\right)+\lambda_c\mathcal{L}_{\mathrm{COS}}\right].
$$

Here $r(t)$ is the sigmoid ramp-up; $\mathcal{L}_{\mathrm{proto}}$ includes the prototype metric weight (default `0.25`). See [the calibration objective](trainers/pseudo_mask_calibration.py) for the region weights and mixed supervision.

At inference, each branch's logits are resized to the evaluation resolution, averaged, and then the foreground logit is passed through sigmoid:

$$
P=\sigma\left(\frac{\operatorname{Resize}(Z_{1,\mathrm{fg}})+\operatorname{Resize}(Z_{2,\mathrm{fg}})}{2}\right).
$$

![AutoGazeSeg framework](assets/framework.png)

![Prototype-Guided Pseudo-Mask Calibration](assets/ppc_calibration.png)



## 🗂️ Repository Scope

Each entry script trains one dataset and then evaluates its saved checkpoint.

| Dataset | Image type | Entry script |
|---|---|---|
| 🩺 Kvasir-SEG | Endoscopic images | `train_test_kvasir.sh` |
| 🧬 NCI-ISBI | Prostate MR images | `train_test_nci.sh` |
| 🔬 ISIC | Dermoscopic images | `train_test_isic.sh` |
| 🧠 BraTS 2019 | Brain MR images | `train_test_brats2019.sh` |



## ⚙️ Installation

Use Python 3.10 or newer and a CUDA-capable GPU. Run the commands below from the repository root. After activating the environment below, install a compatible CUDA-enabled PyTorch/TorchVision pair using the [official PyTorch instructions](https://pytorch.org/get-started/locally/), before installing the requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To also generate embeddings and pseudo masks, install the preprocessing dependencies and bundled SAM package:

```bash
python -m pip install -r requirements-preprocess.txt
```

The preprocessing requirements include `transformers>=4.51.0` for Qwen3, TorchVision, OpenCV, pandas, SimpleITK, and tqdm. These files specify dependency ranges, not a pinned environment from a completed reproduction run. Optional Weights & Biases logging requires installing `wandb` separately.

## 🧱 Data Preparation

The preparation workflow is: **download images/masks and gaze maps → install the supplied splits → encode the supplied descriptions → generate SAM pseudo masks → train and evaluate**.

### Data and Gaze Downloads

| Dataset | Images, masks, and gaze preparation |
|---|---|
| Kvasir-SEG | Download [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) and follow [GazeMedSeg](https://github.com/med-air/GazeMedSeg) for gaze heatmap/CRF generation. |
| NCI-ISBI | Download the [NCI-ISBI training and test data](https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/), then follow [GazeMedSeg preprocessing](https://github.com/med-air/GazeMedSeg/blob/main/notebooks/preprocess/process_nci-isbi.ipynb) to obtain axial slices containing the prostate and generate gaze heatmap/CRF maps. |
| ISIC | Use the ISIC data and gaze preparation described by [FGI](https://github.com/jingkunchen/FGI#datasets); its [data download folder](https://drive.google.com/drive/folders/1vdB6vAPb2scsa4BXRyolGKro0DiAxgKc?usp=drive_link) includes ISIC. This workflow uses CRF-derived boxes without a fixation CSV. |
| BraTS 2019 | Download the [prepared BraTS 2019 data](https://drive.google.com/file/d/1anFdPNeUbU-rtMFCRQ0qiHoX0L5QBpI2/view?usp=drive_link), containing `images`, `masks`, and `gaze`. |

For Kvasir-SEG and NCI-ISBI, GazeMedSeg provides [raw fixation annotations](https://drive.google.com/drive/folders/1-38bG_81OsGVCb_trI00GSqfB_shCUQG?usp=sharing), [annotation format details](https://github.com/med-air/GazeMedSeg/blob/main/GazeMedSeg/README.md), and [heatmap/CRF generation notebooks](https://github.com/med-air/GazeMedSeg/tree/main/notebooks/gaze_annotation). Its [preprocessed data download](https://drive.google.com/drive/folders/1XjgQ27R8zT8ymOTXohgl8HXntPEUbIXj?usp=sharing) is an alternative to running those notebooks. Use the AutoGazeSeg splits and descriptions supplied here after acquiring the data.

### 📊 Paper Splits

| Dataset | Training split | Test split |
|---|---:|---:|
| Kvasir-SEG | 900 images | 100 images |
| NCI-ISBI | 60 volumes / 789 retained slices | 10 volumes / 117 retained slices |
| ISIC | 800 images | 200 images |
| BraTS 2019 | 4,495 slices | 878 slices |

The included [Splits_Fixation_Descripation](Splits_Fixation_Descripation) directory contains the following metadata:

| Metadata directory | Training data directory | Descriptions | Fixation CSV |
|---|---|---:|---|
| `Kvasir_SEG` | `data/Kvasir-SEG` | 1,000 | `kvasir_fixation.csv` |
| `NCI_ISBI` | `data/NCI-ISBI` | 906 | `nci-isbi_fixation.csv` (789 training slices) |
| `ISIC` | `data/ISIC` | 1,000 | None |
| `BraTS_2019` | `data/BraTS2019` | 5,373 | `fixation.csv` |

Each directory includes `train.txt`, `test.txt`, and `descriptions.json`. Descriptions cover both training and test samples. Fixation CSVs contain image IDs, normalized coordinates, fixation durations/order, and image dimensions; NCI CSV IDs use `.jpg` while the images use `.dcm`, which the SAM script matches by filename stem.

### 📁 Directory Layout

The default paths are repository-relative. `train.txt` and `test.txt` contain one sample identifier per line.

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

Place images and masks from both splits in the corresponding dataset's `images/` and `masks/` directories, retaining sample names. If a download separates `train/` and `test/` folders, combine their files into this layout. The commands below assume the CRF response maps are under `gaze/crf_compat1/`; adjust `--mask-input` to their actual location.

Install the fixed splits:

```bash
for pair in Kvasir_SEG:Kvasir-SEG NCI_ISBI:NCI-ISBI ISIC:ISIC BraTS_2019:BraTS2019; do
    source_name="${pair%%:*}"
    dataset="${pair#*:}"
    mkdir -p "data/$dataset"
    cp "Splits_Fixation_Descripation/$source_name/train.txt" "data/$dataset/train.txt"
    cp "Splits_Fixation_Descripation/$source_name/test.txt" "data/$dataset/test.txt"
done
```

The current loader requires images, ground-truth masks, and text embeddings for both splits. Training additionally requires high/low pseudo masks; its supervision loss uses these pseudo masks. Ground-truth masks are used for evaluation. The loader does not automatically read splits from the metadata directory.

| Dataset | Image | Ground truth | M<sub>high</sub> | M<sub>low</sub> | Text embedding |
|---|---|---|---|---|---|
| Kvasir-SEG | `images/<id>.jpg` | `masks/<id>.jpg` | `labelshigh/<id>.jpg` | `labelslow/<id>.jpg` | `embeddings/<id>.npy` |
| NCI-ISBI | `images/<id>.dcm` | `masks/<id>.png` | `labelshigh/<id>.png` | `labelslow/<id>.png` | `embeddings/<id>.npy` |
| ISIC | `images/<id>.jpg` | `masks/<id>.png` | `labelshigh/<id>.jpg` | `labelslow/<id>.jpg` | `embeddings/<id>.npy` |
| BraTS 2019 | `images/<id>.png` | `masks/<id>.png` | `labelshigh/<id>.png` | `labelslow/<id>.png` | `embeddings/<id>.npy` |

The high/low paths in the table are relative to `pseudo_masks/`. SAM output filenames inherit the **CRF map suffix**: use `.jpg` CRF files for Kvasir-SEG/ISIC and `.png` for NCI-ISBI/BraTS so the resulting pseudo masks match the loaders.

### Pretrained Weights

| Purpose | Model | Download | Local path used below |
|---|---|---|---|
| Token embeddings | `Qwen/Qwen3-Embedding-4B` | [Official model and files](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | `weights/Qwen3-Embedding-4B/` |
| Pseudo-mask generation | SAM `vit_h` | [sam_vit_h_4b8939.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) | `weights/sam_vit_h_4b8939.pth` |

Download the entire Qwen model repository, including its tokenizer and configuration. For example:

```bash
mkdir -p weights
python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="Qwen/Qwen3-Embedding-4B", local_dir="weights/Qwen3-Embedding-4B")'
curl -L --fail https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth \
    -o weights/sam_vit_h_4b8939.pth
```

These are pretrained preprocessing weights; trained AutoGazeSeg checkpoints are produced by the training commands below.

### Generate Token Embeddings

The provided descriptions are JSON lists with `id`, `image`, and `description` fields. The six description fields are concatenated in this order: `segmentation_target`, `location`, `boundary`, `characteristics`, `remarks`, `tags`. They were prepared from the images and target categories as described in the paper; the supplied JSONs allow embedding generation without regenerating the text.

```bash
for pair in Kvasir_SEG:Kvasir-SEG NCI_ISBI:NCI-ISBI ISIC:ISIC BraTS_2019:BraTS2019; do
    source_name="${pair%%:*}"
    dataset="${pair#*:}"
    python getEmbedding_QWen_token.py \
        --input-json "Splits_Fixation_Descripation/$source_name/descriptions.json" \
        --model-path weights/Qwen3-Embedding-4B \
        --output-dir "data/$dataset/embeddings" \
        --device cuda:0 \
        --max-length 256
done
```

The script saves `<image_stem>.npy` from `AutoModel.last_hidden_state`, with shape `[1, 256, 2560]` and dtype `float32`, plus a `.meta.json` record. Model inference uses `bfloat16`. Keep fixed-length padding for normal batched training; `--only-save-valid-tokens` produces variable-length arrays. The segmentation network pools longer token sequences to 128 tokens inside its cross-attention modules. These are token features, so the model card's pooled sentence-vector examples are not a substitute for this script.

### Generate Dual Pseudo Masks

Run the command matching your dataset after preparing its CRF maps. Kvasir-SEG, NCI-ISBI, and BraTS 2019 use `--prompts both`. ISIC uses `--prompts boxes --gaze-csv ""`. Explicit paths override the script's original local defaults.

```bash
python segment-anything/prompt_sam_gaze_Box_Point_dcm_window.py \
    --input data/Kvasir-SEG/images \
    --mask-input data/Kvasir-SEG/gaze/crf_compat1 \
    --gaze-csv Splits_Fixation_Descripation/Kvasir_SEG/kvasir_fixation.csv \
    --output data/Kvasir-SEG/pseudo_masks \
    --checkpoint weights/sam_vit_h_4b8939.pth \
    --model-type vit_h --prompts both --window-selection graph_density --low-vote-ratio 0.50

python segment-anything/prompt_sam_gaze_Box_Point_dcm_window.py \
    --input data/NCI-ISBI/images \
    --mask-input data/NCI-ISBI/gaze/crf_compat1 \
    --gaze-csv Splits_Fixation_Descripation/NCI_ISBI/nci-isbi_fixation.csv \
    --output data/NCI-ISBI/pseudo_masks \
    --checkpoint weights/sam_vit_h_4b8939.pth \
    --model-type vit_h --prompts both --window-selection graph_density --low-vote-ratio 0.50

python segment-anything/prompt_sam_gaze_Box_Point_dcm_window.py \
    --input data/ISIC/images \
    --mask-input data/ISIC/gaze/crf_compat1 \
    --gaze-csv "" \
    --output data/ISIC/pseudo_masks \
    --checkpoint weights/sam_vit_h_4b8939.pth \
    --model-type vit_h --prompts boxes --window-selection graph_density --low-vote-ratio 0.50

python segment-anything/prompt_sam_gaze_Box_Point_dcm_window.py \
    --input data/BraTS2019/images \
    --mask-input data/BraTS2019/gaze/crf_compat1 \
    --gaze-csv Splits_Fixation_Descripation/BraTS_2019/fixation.csv \
    --output data/BraTS2019/pseudo_masks \
    --checkpoint weights/sam_vit_h_4b8939.pth \
    --model-type vit_h --prompts both --window-selection graph_density --low-vote-ratio 0.50
```

Only training samples need pseudo masks. The generator matches images in `--input` to CRF maps in `--mask-input` by filename stem; it does not read `train.txt` or recurse into subdirectories. Use training CRF maps for generation, particularly for NCI-ISBI, whose fixation CSV covers only training samples. In `both` mode, missing fixation records trigger CRF-based point sampling, so verify the image/CSV matching.

Outputs include `labelshigh/`, `labelslow/`, `labelmax/`, and score CSVs; training consumes high and low. The current execution does not export each threshold's candidate masks.

The generator retains its original `CUDA_VISIBLE_DEVICES="0"` setting. The `DEVICE` environment override documented below applies to the training/evaluation shell scripts. For an empty mask intersection, the generator falls back to a selected candidate; the training path enforces the high/low nesting relation before building supervision regions.

## 🚀 Training and Evaluation

### ▶️ Train and Test

Each command processes one seed. Training is followed automatically by evaluation of the saved checkpoint.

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

Prepared data may also be stored outside the repository:

```bash
DATA_ROOT=data/NCI-ISBI \
EMBEDDING_ROOT=data/NCI-ISBI/embeddings \
PSEUDO_HIGH_ROOT=data/NCI-ISBI/pseudo_masks/labelshigh \
PSEUDO_LOW_ROOT=data/NCI-ISBI/pseudo_masks/labelslow \
OUTPUT_ROOT=outputs \
SEED=0 \
DEVICE=0 \
bash train_test_nci.sh
```

### 🔎 Evaluation Only

Set `EVAL_ONLY=1` and provide a checkpoint:

```bash
EVAL_ONLY=1 \
CKPT_PATH=outputs/checkpoints/AutoGazeSeg_nci_seed0.pth \
SEED=0 \
DEVICE=0 \
bash train_test_nci.sh
```

Use `CKPT_PATH` with a checkpoint matching the dataset, image channels, and dual-branch architecture. The loader supports the earlier matching state-dictionary format.

## 🎛️ Configuration

The four entry scripts expose the following path and runtime overrides. Preprocessing commands use their own explicit arguments as shown above.

<details>
<summary><strong>Show all environment overrides</strong></summary>

<br>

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

### 🧪 Default Settings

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

For one run, `per_case_metrics.csv` contains individual test-sample results; `summary_metrics.csv` reports their mean and standard deviation. To compare with the paper's three-seed statistics, first obtain the test mean for each of seeds `0`, `100`, and `10000`, then summarize those three means. The within-run sample standard deviation is a different quantity.

## 📈 Paper-Reported Results

The tables below reproduce the manuscript's reported results. The implementation in this repository covers AutoGazeSeg; comparison-method results are included for reference.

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

The source-code license is provided in [LICENSE](LICENSE). SAM retains its [upstream license](segment-anything/LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for sources and attribution. Dataset and pretrained-weight terms are provided by their respective sources.
