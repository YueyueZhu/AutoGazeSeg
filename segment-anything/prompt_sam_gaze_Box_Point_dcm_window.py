import numpy as np
import cv2
import os
import argparse
import json
import torch
import pandas as pd
from tqdm import tqdm
import SimpleITK as sitk
from segment_anything import sam_model_registry, SamPredictor

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# Args

parser = argparse.ArgumentParser(
    description="Use CRF masks as box prompts and gaze fixation points as point prompts for SAM pseudo-label generation."
)

parser.add_argument(
    "--input",
    type=str,
    default="/data/userdisk1/zyy/WeakSupervise/datasets/ISIC/train/images",
    help="Path to a single input image or a folder of images.",
)

parser.add_argument(
    "--mask-input",
    type=str,
    default="/data/userdisk1/zyy/WeakSupervise/datasets/ISIC/gaze/crf_compat1",
    help="Path to a single CRF mask image or a folder of CRF mask images.",
)

parser.add_argument(
    "--gaze-csv",
    type=str,
    default="/data/userdisk1/zyy/WeakSupervise/datasets/Gaze_BraTS_2019/fixation.csv",
    help="Path to fixation csv. It should contain IMAGE, CURRENT_FIX_X, CURRENT_FIX_Y, CURRENT_FIX_DURATION, CURRENT_FIX_START.",
)

parser.add_argument(
    "--output",
    type=str,
    default="/data/userdisk1/zyy/WeakSupervise/datasets/ISIC/pseudo_masks_assemble_node_0.4_edge_0.6_area_0_size_0_underfill_0",
    help="Output directory for generated pseudo masks.",
)

parser.add_argument(
    "--threshold-json",
    type=str,
    default="",
    help="Optional json containing best_threshold for each image. If not found, use --fixed-threshold.",
)

parser.add_argument(
    "--fixed-threshold",
    type=float,
    default=0.3,
    help="Fallback single threshold for binarizing CRF mask when --fixed-thresholds is empty.",
)

parser.add_argument(
    "--stable-window-size",
    type=float,
    default=0.20,
    help="Width of the CRF threshold window used for stability-based selection.",
)

parser.add_argument(
    "--window-selection",
    type=str,
    default="graph_density",
    choices=["linear", "topsis", "robust_lcb", "graph_density"],
    help="Threshold-family ranking method: original linear score, TOPSIS, robust LCB, or graph-density subgraph.",
)

parser.add_argument(
    "--robust-score-std-weight",
    type=float,
    default=0.35,
    help="Penalty for SAM predicted IoU variation in robust_lcb window ranking.",
)

parser.add_argument(
    "--graph-node-weight",
    type=float,
    default=0.4,
    help="Graph-density weight for node quality, i.e. mean SAM predicted IoU of selected threshold masks.",
)

parser.add_argument(
    "--graph-edge-weight",
    type=float,
    default=0.6,
    help="Graph-density weight for edge stability, i.e. mean pairwise mask IoU inside the selected subgraph.",
)

parser.add_argument(
    "--graph-area-weight",
    type=float,
    default=0.0,
    help="Graph-density penalty for area coefficient of variation inside the selected subgraph.",
)
parser.add_argument(
    "--graph-size-weight",
    type=float,
    default=0.0,
    help="Reward for selecting a larger stable threshold family instead of a near-duplicate mask pair.",
)

parser.add_argument(
    "--graph-underfill-weight",
    type=float,
    default=0.0,
    help="Penalty applied when the selected threshold family has fewer than --graph-min-nodes masks.",
)

parser.add_argument(
    "--graph-min-edge-iou",
    type=float,
    default=0.70,
    help="Minimum pairwise mask IoU required to connect two threshold masks in the candidate graph.",
)

parser.add_argument(
    "--graph-topk-seeds",
    type=int,
    default=8,
    help="Number of high-SAM-IoU thresholds used as greedy seeds for graph-density search.",
)

parser.add_argument(
    "--graph-min-nodes",
    type=int,
    default=18,
    help="Minimum preferred number of threshold masks in the selected graph family.",
)

parser.add_argument(
    "--graph-target-nodes",
    type=int,
    default=24,
    help="Target number of threshold masks in the selected graph family; search expansion is capped here.",
)

parser.add_argument(
    "--topsis-score-weight",
    type=float,
    default=0.45,
    help="TOPSIS weight for mean SAM predicted IoU in the threshold window.",
)

parser.add_argument(
    "--topsis-stability-weight",
    type=float,
    default=0.40,
    help="TOPSIS weight for pairwise mask stability in the threshold window.",
)

parser.add_argument(
    "--topsis-area-weight",
    type=float,
    default=0.15,
    help="TOPSIS weight for area-CV compactness cost in the threshold window.",
)

parser.add_argument(
    "--low-vote-ratio",
    type=float,
    default=0.50,
    help="Vote ratio for building labelslow from the final stable threshold window.",
)

parser.add_argument(
    "--fixed-thresholds",
    type=str,
    default="0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.11,0.12,0.13,0.14,0.15,0.16,0.17,0.18,0.19,0.20,0.21,0.22,0.23,0.24,0.25,0.26,0.27,0.28,0.29,0.30,0.31,0.32,0.33,0.34,0.35,0.36,0.37,0.38,0.39,0.40,0.41,0.42,0.43,0.44,0.45,0.46,0.47,0.48,0.49,0.50,0.51,0.52,0.53,0.54,0.55,0.56,0.57,0.58,0.59,0.60,0.61,0.62,0.63,0.64,0.65,0.66,0.67,0.68,0.69,0.70,0.71,0.72,0.73,0.74,0.75,0.76,0.77,0.78,0.79,0.80,0.81,0.82,0.83,0.84,0.85,0.86,0.87,0.88,0.89,0.90,0.91,0.92,0.93,0.94,0.95,0.96,0.97,0.98,0.99",
    help="Comma-separated CRF thresholds. Each threshold is saved as a candidate-mask subfolder under --output.",
)


parser.add_argument(
    "--gaze-alpha",
    type=float,
    default=0.1,
    help="Weight for temporal order. Larger means later fixation points are preferred.",
)

parser.add_argument(
    "--gaze-beta",
    type=float,
    default=0.9,
    help="Weight for fixation duration. Larger means longer fixation points are preferred.",
)

parser.add_argument(
    "--gaze-min-dist",
    type=float,
    default=5.0,
    help="Minimum distance between selected gaze points to avoid clustered prompts.",
)

parser.add_argument(
    "--gaze-prefer-crf",
    action="store_true",
    help="Prefer gaze points inside the CRF mask. If insufficient, points outside CRF are also used.",
)

parser.add_argument(
    "--box-expand-ratio",
    type=float,
    default=0.01,
    help="Expand CRF bounding boxes by this ratio of box size.",
)

parser.add_argument(
    "--box-expand-px",
    type=int,
    default=1,
    help="Additionally expand CRF bounding boxes by fixed pixels.",
)

parser.add_argument(
    "--model-type",
    type=str,
    default="vit_h",
    help="SAM model type: ['default', 'vit_h', 'vit_l', 'vit_b'].",
)

parser.add_argument(
    "--checkpoint",
    type=str,
    default="/data/userdisk1/zyy/WeakSupervise/params/sam_vit_h_4b8939.pth",
    help="Path to SAM checkpoint.",
)

parser.add_argument(
    "--prompts",
    type=str,
    default="boxes",
    choices=["points", "boxes", "both"],
    help="Prompt type. Recommended: both, i.e., CRF box + gaze points.",
)

parser.add_argument(
    "--num-points",
    type=int,
    default=20,
    help="Number of positive gaze points used as SAM point prompts.",
)

parser.add_argument(
    "--negative",
    default=False,
    help="Whether to additionally sample negative point prompts from CRF background.",
)

parser.add_argument(
    "--neg-num-points",
    type=int,
    default=10,
    help="Number of negative point prompts.",
)

parser.add_argument(
    "--neg-margin",
    type=float,
    default=10,
    help="Sample negative points at least this distance away from CRF foreground if possible.",
)

parser.add_argument(
    "--multimask",
    action="store_true",
    help="Whether to output multimasks in SAM.",
)

parser.add_argument(
    "--multicontour",
    action="store_true",
    help="Whether to output multiple bounding boxes for multiple contours.",
)

parser.add_argument(
    "--voting",
    type=str,
    default="AVERAGE",
    choices=["MRM", "STAPLE", "AVERAGE"],
    help="How to fuse multiple SAM masks.",
)

parser.add_argument(
    "--device",
    type=str,
    default="cuda",
    help="Device for SAM inference.",
)


# Supported image formats

IMAGE_EXTS = [
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"
]


def is_supported_image_file(path):
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS


# Threshold json


def load_thresholds(threshold_json_path):
    if not threshold_json_path or not os.path.isfile(threshold_json_path):
        print(f"Threshold json not found: {threshold_json_path}. Use fixed threshold instead.")
        return {}

    with open(threshold_json_path, "r", encoding="utf-8") as f:
        threshold_items = json.load(f)

    threshold_dict = {}

    for item in threshold_items:
        image_name = item.get("image")
        best_threshold = item.get("best_threshold")

        if image_name is not None and best_threshold is not None:
            image_name = os.path.basename(image_name)
            image_stem = os.path.splitext(image_name)[0]
            threshold_dict[image_name] = float(best_threshold)
            threshold_dict[image_stem] = float(best_threshold)

    return threshold_dict


# Image / mask reading


def normalize_to_uint8(arr):
    arr = arr.astype(np.float32)

    if arr.max() == arr.min():
        return np.zeros_like(arr, dtype=np.uint8)

    low, high = np.percentile(arr, (1, 99))

    if high <= low:
        low, high = arr.min(), arr.max()

    arr = np.clip(arr, low, high)
    arr = (arr - low) / (high - low + 1e-8)
    arr = arr * 255.0

    return arr.astype(np.uint8)


def read_dicom_array(path):
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim == 4:
        arr = arr[arr.shape[0] // 2]

    if arr.ndim == 3:
        if arr.shape[-1] in [3, 4]:
            arr = arr[..., :3]
        else:
            arr = arr[arr.shape[0] // 2]

    return arr


def read_image_any(path):
    path = str(path)
    ext = os.path.splitext(path)[1].lower()

    if ext == ".dcm":
        arr = read_dicom_array(path)

        if arr.ndim == 2:
            arr = normalize_to_uint8(arr)
            image = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
            return image

        if arr.ndim == 3 and arr.shape[-1] == 3:
            image = normalize_to_uint8(arr)
            return image

        print(f"Unsupported DICOM image shape: {arr.shape}, file: {path}")
        return None

    image = cv2.imread(path)

    if image is None:
        return None

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def read_mask_any(path):
    path = str(path)
    ext = os.path.splitext(path)[1].lower()

    if ext == ".dcm":
        arr = read_dicom_array(path)

        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = arr[..., 0]

        if arr.ndim != 2:
            print(f"Unsupported DICOM mask shape: {arr.shape}, file: {path}")
            return None

        arr = arr.astype(np.float32)
        max_val = arr.max()
        min_val = arr.min()

        if max_val == min_val:
            return np.zeros_like(arr, dtype=np.float32)

        if max_val <= 1.0:
            mask = arr
        else:
            mask = (arr - min_val) / (max_val - min_val + 1e-8)

        return mask.astype(np.float32)

    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        return None

    mask = mask.astype(np.float32) / 255.0
    return mask


# Gaze csv processing


def normalize_minmax(x):
    x = np.asarray(x, dtype=np.float32)
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    if xmax - xmin < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - xmin) / (xmax - xmin + 1e-8)


def load_gaze_csv(csv_path):
    if not csv_path or not os.path.isfile(csv_path):
        print(f"Gaze csv not found: {csv_path}. Gaze points will be disabled.")
        return {}

    df = pd.read_csv(csv_path)

    required_cols = [
        "IMAGE",
        "CURRENT_FIX_X",
        "CURRENT_FIX_Y",
        "CURRENT_FIX_DURATION",
        "CURRENT_FIX_START",
    ]

    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Gaze csv missing required column: {c}")

    # Build both full-name and stem-name index for robust matching.
    gaze_groups = {}

    for image_name, group in df.groupby("IMAGE"):
        image_name = os.path.basename(str(image_name))
        image_stem = os.path.splitext(image_name)[0]

        group = group.copy()
        group = group.sort_values("CURRENT_FIX_START")

        gaze_groups[image_name] = group
        gaze_groups[image_stem] = group

    print(f"Loaded gaze csv: {csv_path}")
    print(f"Number of images with gaze: {len(set(df['IMAGE'].astype(str).tolist()))}")

    return gaze_groups


def get_image_gaze_group(gaze_groups, image_path):
    image_name = os.path.basename(image_path)
    image_stem = os.path.splitext(image_name)[0]

    if image_name in gaze_groups:
        return gaze_groups[image_name]
    if image_stem in gaze_groups:
        return gaze_groups[image_stem]
    return None


def fixation_to_image_xy(row, image_w, image_h):
    """
    Convert fixation coordinate to current image pixel coordinate.

    In your csv, CURRENT_FIX_X/Y are usually normalized to [0, 1].
    This function also supports pixel coordinates by using IMAGE_WIDTH/HEIGHT if available.
    """
    x = float(row["CURRENT_FIX_X"])
    y = float(row["CURRENT_FIX_Y"])

    # Normalized coordinates.
    if 0.0 <= x <= 1.5 and 0.0 <= y <= 1.5:
        px = x * image_w
        py = y * image_h
    else:
        # Pixel coordinates from original image size.
        csv_w = float(row["IMAGE_WIDTH"]) if "IMAGE_WIDTH" in row and not pd.isna(row["IMAGE_WIDTH"]) else image_w
        csv_h = float(row["IMAGE_HEIGHT"]) if "IMAGE_HEIGHT" in row and not pd.isna(row["IMAGE_HEIGHT"]) else image_h
        px = x / (csv_w + 1e-8) * image_w
        py = y / (csv_h + 1e-8) * image_h

    px = int(np.clip(round(px), 0, image_w - 1))
    py = int(np.clip(round(py), 0, image_h - 1))

    return px, py


def spatial_filter_points(points, scores, top_k, min_dist):
    """
    Select high-score points with spatial diversity.
    points: N x 2, in xy order.
    """
    if len(points) == 0:
        return points

    order = np.argsort(-scores)
    selected = []
    selected_indices = []

    for idx in order:
        p = points[idx]

        if len(selected) == 0:
            selected.append(p)
            selected_indices.append(idx)
        else:
            dists = [np.linalg.norm(p.astype(np.float32) - q.astype(np.float32)) for q in selected]
            if min(dists) >= min_dist:
                selected.append(p)
                selected_indices.append(idx)

        if len(selected) >= top_k:
            break

    # If spatial filtering is too strict, fill with remaining high-score points.
    if len(selected) < min(top_k, len(points)):
        selected_set = set(selected_indices)
        for idx in order:
            if idx not in selected_set:
                selected.append(points[idx])
                selected_indices.append(idx)
            if len(selected) >= top_k:
                break

    return np.asarray(selected, dtype=np.int32)


def get_gaze_positive_points(
    gaze_groups,
    image_path,
    image_shape,
    top_k=10,
    alpha=0.6,
    beta=0.4,
    min_dist=10.0,
    crf_mask=None,
    prefer_crf=False,
):
    """
    Select positive SAM point prompts from gaze fixation csv.

    Ranking rule:
        score = alpha * normalized_start + beta * normalized_duration

    Larger CURRENT_FIX_START means later fixation.
    Larger CURRENT_FIX_DURATION means longer attention.
    """
    group = get_image_gaze_group(gaze_groups, image_path)

    if group is None or len(group) == 0:
        return None, None

    image_h, image_w = image_shape[:2]
    group = group.copy()

    start_norm = normalize_minmax(group["CURRENT_FIX_START"].values)
    duration_norm = normalize_minmax(group["CURRENT_FIX_DURATION"].values)
    score = alpha * start_norm + beta * duration_norm

    points = []

    for _, row in group.iterrows():
        px, py = fixation_to_image_xy(row, image_w, image_h)
        points.append([px, py])

    points = np.asarray(points, dtype=np.int32)
    score = np.asarray(score, dtype=np.float32)

    if prefer_crf and crf_mask is not None:
        crf_mask_uint = (crf_mask > 0).astype(np.uint8)

        inside_bonus = np.zeros_like(score, dtype=np.float32)

        inside_indices = []
        outside_indices = []

        for i, (x, y) in enumerate(points):
            if crf_mask_uint[y, x] > 0:
                inside_indices.append(i)
                inside_bonus[i] = 1.0
            else:
                outside_indices.append(i)
        
        score = score + 1.0 * inside_bonus

        # Prefer points inside CRF region, but do not discard all outside points.
        ordered_indices = inside_indices + outside_indices
        points = points[ordered_indices]
        score = score[ordered_indices]

    selected_points = spatial_filter_points(points, score, top_k=top_k, min_dist=min_dist)

    if len(selected_points) == 0:
        return None, None

    selected_labels = np.ones(len(selected_points), dtype=np.int64)
    return selected_points, selected_labels


# CRF mask to bounding boxes


def expand_boxes(boxes, image_shape, expand_ratio=0.05, expand_px=5):
    image_h, image_w = image_shape[:2]
    expanded = []

    for box in boxes:
        x0, y0, x1, y1 = [int(v) for v in box]
        bw = max(1, x1 - x0 + 1)
        bh = max(1, y1 - y0 + 1)

        ex = int(round(bw * expand_ratio)) + int(expand_px)
        ey = int(round(bh * expand_ratio)) + int(expand_px)

        nx0 = max(0, x0 - ex)
        ny0 = max(0, y0 - ey)
        nx1 = min(image_w - 1, x1 + ex)
        ny1 = min(image_h - 1, y1 + ey)

        expanded.append([nx0, ny0, nx1, ny1])

    return np.asarray(expanded, dtype=np.int32)


def scoremap2bbox(scoremap, multi_contour_eval=False):
    height, width = scoremap.shape
    scoremap_image = (scoremap * 255).astype(np.uint8)
    contours, _ = cv2.findContours(
        image=scoremap_image,
        mode=cv2.RETR_EXTERNAL,
        method=cv2.CHAIN_APPROX_SIMPLE) # 找轮廓
    
    num_contours = len(contours)

    if len(contours) == 0:
        return np.asarray([[0, 0, width, height]]), 1
    

    if not multi_contour_eval:
        contours = [np.concatenate(contours)] # 将众多轮廓合并为一个轮廓

    estimated_boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour) # 生成bounding box
        x0, y0, x1, y1 = x, y, x + w, y + h
        x1 = min(x1, width - 1)
        y1 = min(y1, height - 1)
        estimated_boxes.append([x0, y0, x1, y1])

    return estimated_boxes, contours,num_contours


# Negative / random fallback points


def sample_random_positive_points_from_mask(mask, num_points):
    candidate_points = np.argwhere(mask.transpose(1, 0) > 0)

    if len(candidate_points) == 0:
        return None, None

    actual_num = min(num_points, len(candidate_points))
    random_index = np.random.choice(len(candidate_points), actual_num, replace=False)
    points = candidate_points[random_index].astype(np.int32)
    labels = np.ones(len(points), dtype=np.int64)
    return points, labels


def sample_negative_points_from_crf(mask, num_points, neg_margin=5):
    """
    Sample negative points from CRF background.
    Prefer points far away from foreground boundary.
    Returned points are in xy order.
    """
    if num_points <= 0:
        return None, None

    mask_uint = (mask > 0).astype(np.uint8)
    bg = (mask_uint == 0).astype(np.uint8)

    if bg.sum() == 0:
        return None, None

    # Distance to foreground. Larger means safer background.
    dist_to_fg = cv2.distanceTransform(bg, cv2.DIST_L2, 5)

    candidate_yx = np.argwhere((bg > 0) & (dist_to_fg >= neg_margin))

    if len(candidate_yx) == 0:
        candidate_yx = np.argwhere(bg > 0)

    actual_num = min(num_points, len(candidate_yx))
    random_index = np.random.choice(len(candidate_yx), actual_num, replace=False)
    selected_yx = candidate_yx[random_index]

    # yx -> xy
    points = selected_yx[:, [1, 0]].astype(np.int32)
    labels = np.zeros(len(points), dtype=np.int64)
    return points, labels


def build_prompts_from_crf_and_gaze(mask, image_path, image, args, gaze_groups):
    """
    Fusion strategy:
        CRF mask  -> box prompt
        gaze csv  -> positive point prompt
        optional CRF background -> negative point prompt
    """
    bounding_boxes, contours, num_contours = scoremap2bbox(
        mask,
        multi_contour_eval=args.multicontour,
    )

    bounding_boxes = expand_boxes(
        bounding_boxes,
        image.shape,
        expand_ratio=args.box_expand_ratio,
        expand_px=args.box_expand_px,
    )

    # Boxes only.
    if args.prompts == "boxes":
        bounding_boxes = np.array(bounding_boxes)
        return np.zeros_like(bounding_boxes), np.zeros_like(bounding_boxes), bounding_boxes, num_contours

    # Positive points: gaze first.
    pos_points, pos_labels = get_gaze_positive_points(
        gaze_groups=gaze_groups,
        image_path=image_path,
        image_shape=image.shape,
        top_k=args.num_points,
        alpha=args.gaze_alpha,
        beta=args.gaze_beta,
        min_dist=args.gaze_min_dist,
        crf_mask=mask,
        prefer_crf=args.gaze_prefer_crf,
    )

    # Fallback: if gaze missing, use random points inside CRF mask.
    if pos_points is None or len(pos_points) == 0:
        print(f"Warning: no gaze points found for {os.path.basename(image_path)}. Fallback to CRF random positive points.")
        pos_points, pos_labels = sample_random_positive_points_from_mask(mask, args.num_points)

    if pos_points is None or len(pos_points) == 0:
        print(f"Warning: no positive point available for {os.path.basename(image_path)}. Use box-only prompt.")
        return None, None, bounding_boxes, num_contours

    all_points = pos_points
    all_labels = pos_labels

    # Optional negative points from CRF background.
    if args.negative:
        neg_points, neg_labels = sample_negative_points_from_crf(
            mask,
            num_points=args.neg_num_points,
            neg_margin=args.neg_margin,
        )

        if neg_points is not None and len(neg_points) > 0:
            all_points = np.concatenate([all_points, neg_points], axis=0)
            all_labels = np.concatenate([all_labels, neg_labels], axis=0)

    return all_points.astype(np.int32), all_labels.astype(np.int64), bounding_boxes, num_contours


# SAM prediction and mask fusion


def fuse_sam_masks(masks, scores, args):
    """
    Robustly fuse SAM masks from different shapes:
        points: masks can be C x H x W
        boxes/both: masks can be B x C x H x W
    """
    masks = np.asarray(masks).astype(np.float32)
    scores = np.asarray(scores).astype(np.float32) if scores is not None else None

    if masks.ndim == 2:
        return masks

    if masks.ndim == 3:
        # K x H x W
        flat_masks = masks
        flat_scores = scores.reshape(-1) if scores is not None else None
    elif masks.ndim == 4:
        # B x C x H x W -> K x H x W
        b, c, h, w = masks.shape
        flat_masks = masks.reshape(b * c, h, w)
        flat_scores = scores.reshape(-1) if scores is not None else None
    else:
        raise ValueError(f"Unsupported SAM mask shape: {masks.shape}")

    if flat_masks.shape[0] == 1:
        return flat_masks[0]

    if args.voting == "MRM":
        if flat_scores is None:
            final_mask = np.mean(flat_masks, axis=0)
        else:
            weights = flat_scores.reshape(-1, 1, 1)
            final_mask = (flat_masks * weights).sum(axis=0) / (weights.sum() + 1e-8)

        final_mask = (final_mask - final_mask.min()) / (final_mask.max() - final_mask.min() + 1e-8)

    elif args.voting == "STAPLE":
        sitk_masks = []
        for i in range(flat_masks.shape[0]):
            sitk_masks.append(sitk.GetImageFromArray((flat_masks[i] > 0.5).astype(np.int16)))

        final_mask_img = sitk.STAPLE(sitk_masks, 1.0)
        final_mask = sitk.GetArrayFromImage(final_mask_img)

    elif args.voting == "AVERAGE":
        final_mask = np.mean(flat_masks, axis=0)

    else:
        raise ValueError(f"Unsupported voting type: {args.voting}")

    return final_mask


def sam_pred_iou_from_scores(scores):
    if scores is None:
        return 0.0

    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    scores = scores[np.isfinite(scores)]

    if scores.size == 0:
        return 0.0

    return float(scores.max())


def get_final_mask(
    predictor,
    all_points,
    all_labels,
    bounding_boxes,
    image,
    args,
    image_is_set=False,
):
    if not image_is_set:
        predictor.set_image(image)

    has_points = all_points is not None and all_labels is not None and len(all_points) > 0
    has_boxes = bounding_boxes is not None and len(bounding_boxes) > 0

    if args.prompts == "points" and has_points:
        masks, scores, _ = predictor.predict(
            point_coords=all_points,
            point_labels=all_labels,
            multimask_output=args.multimask,
        )
        final_mask = fuse_sam_masks(masks, scores, args)
        return final_mask, sam_pred_iou_from_scores(scores)

    if args.prompts == "boxes" and has_boxes:
        input_boxes = torch.tensor(bounding_boxes, device=args.device)
        transformed_boxes = predictor.transform.apply_boxes_torch(
            input_boxes,
            image.shape[:2],
        )

        masks, scores, _ = predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=args.multimask,
        )

        masks = masks.detach().cpu().numpy()
        scores = scores.detach().cpu().numpy()
        final_mask = fuse_sam_masks(masks, scores, args)
        return final_mask, sam_pred_iou_from_scores(scores)

    if args.prompts == "both" and has_boxes:
        input_boxes = torch.tensor(bounding_boxes, device=args.device)
        transformed_boxes = predictor.transform.apply_boxes_torch(
            input_boxes,
            image.shape[:2],
        )

        if has_points:
            input_points = torch.tensor(all_points, device=args.device)
            input_labels = torch.tensor(all_labels, device=args.device)

            # For each box, use the same gaze point set.
            input_points = input_points.unsqueeze(0).repeat((len(bounding_boxes), 1, 1))
            input_labels = input_labels.unsqueeze(0).repeat((len(bounding_boxes), 1))

            transformed_points = predictor.transform.apply_coords_torch(
                input_points,
                image.shape[:2],
            )
        else:
            transformed_points = None
            input_labels = None

        masks, scores, _ = predictor.predict_torch(
            point_coords=transformed_points,
            point_labels=input_labels,
            boxes=transformed_boxes,
            multimask_output=args.multimask,
        )

        masks = masks.detach().cpu().numpy()
        scores = scores.detach().cpu().numpy()
        final_mask = fuse_sam_masks(masks, scores, args)
        return final_mask, sam_pred_iou_from_scores(scores)

    raise ValueError("No valid prompt is available for SAM prediction.")


# Save mask


def write_mask_to_folder(mask , t_mask, path: str,num_contours) -> None:
    os.makedirs(path, exist_ok=True)
    file = t_mask.split("/")[-1]
    filename = f"{file}"
    mask = cv2.threshold(mask, 0.5, 1, cv2.THRESH_BINARY)[1]
    mask = mask.astype(np.uint8)*255
    nb_blobs, im_with_separated_blobs, stats, _ = cv2.connectedComponentsWithStats(mask)
    sizes = stats[:, cv2.CC_STAT_AREA]
    sorted_sizes = sorted(sizes[1:], reverse=True) 

    # Determine the top K sizes
    top_k_sizes = sorted_sizes[:num_contours]
    
    im_result = np.zeros_like(im_with_separated_blobs)
    
    for index_blob in range(1, nb_blobs):
        if sizes[index_blob] in top_k_sizes:
            im_result[im_with_separated_blobs == index_blob] = 255
    mask = im_result
    cv2.imwrite(os.path.join(path, filename), mask)

    return


# File collection and pairing


def collect_targets(input_path):
    if not os.path.isdir(input_path):
        return [input_path]

    targets = []

    for f in os.listdir(input_path):
        full_path = os.path.join(input_path, f)

        if os.path.isdir(full_path):
            continue

        if is_supported_image_file(full_path):
            targets.append(full_path)

    return sorted(targets)


def build_stem_to_path(paths):
    out = {}
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        out[stem] = p
    return out


def get_threshold_for_image(threshold_dict, image_path, fixed_threshold=0.5):
    image_name = os.path.basename(image_path)
    image_stem = os.path.splitext(image_name)[0]

    if image_name in threshold_dict:
        return threshold_dict[image_name]
    if image_stem in threshold_dict:
        return threshold_dict[image_stem]
    return fixed_threshold


def parse_fixed_thresholds(thresholds_text, fallback_threshold):
    thresholds = []

    if thresholds_text:
        for item in thresholds_text.split(","):
            item = item.strip()
            if not item:
                continue
            thresholds.append(float(item))

    if not thresholds:
        thresholds = [float(fallback_threshold)]

    return sorted(set(thresholds))


def threshold_folder_name(threshold):
    return f"threshold_{threshold:.2f}"


def get_neighbor_thresholds(thresholds, max_threshold):
    thresholds = list(sorted(thresholds))
    max_index = thresholds.index(max_threshold)

    low_index = max(max_index - 1, 0)
    high_index = min(max_index + 1, len(thresholds) - 1)

    return thresholds[low_index], thresholds[max_index], thresholds[high_index]

def binarize_result_mask(mask, threshold=0.5):
    mask = np.asarray(mask, dtype=np.float32)
    return (mask > threshold).astype(np.uint8)


def compute_mask_iou(mask_a, mask_b):
    mask_a = binarize_result_mask(mask_a)
    mask_b = binarize_result_mask(mask_b)

    intersection = np.logical_and(mask_a > 0, mask_b > 0).sum()
    union = np.logical_or(mask_a > 0, mask_b > 0).sum()

    if union == 0:
        return 1.0

    return float(intersection / (union + 1e-8))


def estimate_num_contours_from_binary_mask(mask):
    """
    根据二值 mask 估计连通区域数量。
    因为 labelslow / labelshigh 是窗口集成出来的，
    不再对应某一个单独 threshold 的 num_contours。
    """
    mask_uint = (np.asarray(mask) > 0).astype(np.uint8) * 255

    if mask_uint.sum() == 0:
        return 0

    contours, _ = cv2.findContours(
        mask_uint,
        mode=cv2.RETR_EXTERNAL,
        method=cv2.CHAIN_APPROX_SIMPLE,
    )

    return max(1, len(contours))


def build_window_consensus_masks(
    threshold_results,
    window_thresholds,
    low_vote_ratio=0.40,
):
    """
    根据选中的稳定阈值窗口，构建最终的 labelslow / labelmax / labelshigh。

    labelshigh:
        当前窗口内所有 mask 的交集。
        只有所有 threshold 下都认为是前景的像素才保留。
        这是最严格的高置信度区域。

    labelslow:
        当前窗口内至少 low_vote_ratio 比例的 mask 认为是前景。
        函数默认 low_vote_ratio=0.40；主流程显式传入 --low-vote-ratio，CLI 默认 0.50。
        这会在 labelshigh 的基础上纳入更多不确定区域。

    labelmax:
        仍然保留原逻辑，即窗口内 SAM predicted IoU 最大的单 threshold mask。
    """
    if len(window_thresholds) == 0:
        raise ValueError("window_thresholds is empty.")

    result_by_t = {
        round(float(t), 2): v
        for t, v in threshold_results.items()
    }

    window_thresholds = [round(float(t), 2) for t in window_thresholds]
    low_vote_ratio = float(np.clip(low_vote_ratio, 0.0, 1.0))

    masks = []
    valid_thresholds = []

    for t in window_thresholds:
        if t not in result_by_t:
            continue

        mask_t = binarize_result_mask(result_by_t[t]["mask"])
        masks.append(mask_t)
        valid_thresholds.append(t)

    if len(masks) == 0:
        raise ValueError("No valid masks found for selected window.")

    mask_stack = np.stack(masks, axis=0).astype(np.uint8)

    # 每个像素被多少比例的 mask 判断为前景
    vote_map = mask_stack.mean(axis=0).astype(np.float32)

    # high：所有 mask 都认为是 1，才保留
    labelshigh_mask = (vote_map >= 1.0 - 1e-8).astype(np.float32)

    # low：至少 low_vote_ratio 比例的 mask 认为是 1，就保留
    labelslow_mask = (vote_map >= low_vote_ratio).astype(np.float32)

    # 先将当前 high 并入 low；下方空交集回退可能重新设置 high。
    labelslow_mask = np.logical_or(
        labelslow_mask > 0,
        labelshigh_mask > 0,
    ).astype(np.float32)

    # labelmax：窗口内 SAM predicted IoU 最大的单阈值结果
    max_threshold = max(
        valid_thresholds,
        key=lambda t: float(result_by_t[t]["sam_pred_iou"]),
    )
    max_threshold = round(float(max_threshold), 2)

    labelslow_num_contours = estimate_num_contours_from_binary_mask(labelslow_mask)
    labelshigh_num_contours = estimate_num_contours_from_binary_mask(labelshigh_mask)

    # 如果严格交集为空，说明窗口里有某些 mask 把核心区域破坏了。
    # 为了避免 labelshigh 全黑，这里退化为窗口最右侧 threshold 的 mask。
    if labelshigh_num_contours == 0:
        high_threshold = round(float(valid_thresholds[-1]), 2)

        labelshigh_mask = binarize_result_mask(
            result_by_t[high_threshold]["mask"]
        ).astype(np.float32)

        labelshigh_num_contours = int(
            result_by_t[high_threshold].get("num_contours", 0)
        )

        if labelshigh_num_contours <= 0:
            labelshigh_num_contours = estimate_num_contours_from_binary_mask(
                labelshigh_mask
            )

    consensus_info = {
        "window_thresholds": valid_thresholds,
        "low_vote_ratio": low_vote_ratio,
        "labelslow_area": int(labelslow_mask.sum()),
        "labelshigh_area": int(labelshigh_mask.sum()),
        "vote_map_mean": float(vote_map.mean()),
        "vote_map_fg_mean": float(vote_map[vote_map > 0].mean()) if np.any(vote_map > 0) else 0.0,
    }

    return {
        "labelslow": {
            "mask": labelslow_mask,
            "num_contours": labelslow_num_contours,
            "type": f"window_vote_{low_vote_ratio:.2f}",
        },
        "labelmax": {
            "mask": result_by_t[max_threshold]["mask"],
            "num_contours": result_by_t[max_threshold]["num_contours"],
            "type": "best_sam_pred_iou_single_threshold",
        },
        "labelshigh": {
            "mask": labelshigh_mask,
            "num_contours": labelshigh_num_contours,
            "type": "window_intersection",
        },
        "max_threshold": max_threshold,
        "consensus_info": consensus_info,
    }


def normalize_topsis_weights(weights):
    weights = np.asarray(weights, dtype=np.float32)
    weights = np.maximum(weights, 0.0)

    if float(weights.sum()) <= 1e-8:
        weights = np.ones_like(weights, dtype=np.float32)

    return weights / (weights.sum() + 1e-8)


def select_window_by_topsis(window_candidates, weights):
    """
    Rank threshold windows with TOPSIS.

    Criteria:
        benefit 1: mean SAM predicted IoU
        benefit 2: pairwise mask stability across thresholds
        cost    1: area coefficient of variation

    The selected window should be close to the ideal high-quality,
    high-stability, low-area-variation point and far from the opposite point.
    """
    if len(window_candidates) == 0:
        raise ValueError("window_candidates is empty.")

    if len(window_candidates) == 1:
        only = window_candidates[0]
        only["topsis_closeness"] = 1.0
        return only

    weights = normalize_topsis_weights(weights)
    decision = np.asarray(
        [
            [
                c["score_mean"],
                c["stability_pairwise_iou"],
                c["area_cv"],
            ]
            for c in window_candidates
        ],
        dtype=np.float32,
    )

    col_norm = np.sqrt((decision ** 2).sum(axis=0)) + 1e-8
    normalized = decision / col_norm
    weighted = normalized * weights.reshape(1, -1)

    benefit_indices = [0, 1]
    cost_indices = [2]

    ideal_best = np.zeros(weighted.shape[1], dtype=np.float32)
    ideal_worst = np.zeros(weighted.shape[1], dtype=np.float32)

    for idx in benefit_indices:
        ideal_best[idx] = weighted[:, idx].max()
        ideal_worst[idx] = weighted[:, idx].min()

    for idx in cost_indices:
        ideal_best[idx] = weighted[:, idx].min()
        ideal_worst[idx] = weighted[:, idx].max()

    dist_best = np.sqrt(((weighted - ideal_best.reshape(1, -1)) ** 2).sum(axis=1))
    dist_worst = np.sqrt(((weighted - ideal_worst.reshape(1, -1)) ** 2).sum(axis=1))
    closeness = dist_worst / (dist_best + dist_worst + 1e-8)

    best_idx = int(np.argmax(closeness))

    for idx, c in enumerate(window_candidates):
        c["topsis_closeness"] = float(closeness[idx])
        c["topsis_dist_best"] = float(dist_best[idx])
        c["topsis_dist_worst"] = float(dist_worst[idx])

    return window_candidates[best_idx]


def get_pair_key(threshold_a, threshold_b):
    threshold_a = round(float(threshold_a), 2)
    threshold_b = round(float(threshold_b), 2)
    if threshold_a <= threshold_b:
        return threshold_a, threshold_b
    return threshold_b, threshold_a


def compute_area_cv_for_thresholds(result_by_t, selected_thresholds):
    areas = []

    for t in selected_thresholds:
        mask = binarize_result_mask(result_by_t[t]["mask"])
        areas.append(float(mask.sum()))

    if len(areas) == 0:
        return 0.0

    areas = np.asarray(areas, dtype=np.float32)
    mean_area = float(areas.mean())

    if mean_area <= 1e-8:
        return 0.0

    return float(areas.std() / (mean_area + 1e-8))


def score_graph_threshold_set(
    result_by_t,
    selected_thresholds,
    pairwise_iou_cache,
    graph_node_weight=0.45,
    graph_edge_weight=0.45,
    graph_area_weight=0.10,
    graph_size_weight=0.16,
    graph_underfill_weight=0.30,
    graph_min_nodes=16,
    graph_target_nodes=20,
):
    """
    Score a threshold-mask subgraph.

    Nodes are threshold masks, node quality is SAM predicted IoU, edge quality is
    pairwise mask IoU, and area-CV is used as a compactness/stability penalty.
    """
    selected_thresholds = sorted([round(float(t), 2) for t in selected_thresholds])

    node_scores = np.asarray(
        [float(result_by_t[t]["sam_pred_iou"]) for t in selected_thresholds],
        dtype=np.float32,
    )
    mean_node_iou = float(node_scores.mean()) if len(node_scores) > 0 else 0.0
    node_iou_std = float(node_scores.std()) if len(node_scores) > 0 else 0.0

    edge_values = []
    for i in range(len(selected_thresholds)):
        for j in range(i + 1, len(selected_thresholds)):
            edge_values.append(
                float(pairwise_iou_cache.get(get_pair_key(selected_thresholds[i], selected_thresholds[j]), 0.0))
            )

    mean_edge_iou = float(np.mean(edge_values)) if len(edge_values) > 0 else 0.0
    median_edge_iou = float(np.median(edge_values)) if len(edge_values) > 0 else 0.0
    min_edge_iou = float(np.min(edge_values)) if len(edge_values) > 0 else 0.0
    area_cv = compute_area_cv_for_thresholds(result_by_t, selected_thresholds)

    graph_base_score = (
        graph_node_weight * mean_node_iou
        + graph_edge_weight * mean_edge_iou
        - graph_area_weight * area_cv
    )
    graph_min_nodes = max(1, int(graph_min_nodes))
    graph_target_nodes = max(graph_min_nodes, int(graph_target_nodes))
    num_nodes = len(selected_thresholds)
    size_reward = graph_size_weight * (
        np.log1p(float(min(num_nodes, graph_target_nodes)))
        / (np.log1p(float(graph_target_nodes)) + 1e-8)
    )
    underfill_ratio = max(0.0, float(graph_min_nodes - num_nodes) / float(graph_min_nodes))
    underfill_penalty = graph_underfill_weight * (underfill_ratio ** 2)
    graph_score = graph_base_score + size_reward - underfill_penalty

    return {
        "graph_base_score": float(graph_base_score),
        "graph_score": float(graph_score),
        "graph_mean_node_iou": mean_node_iou,
        "graph_node_iou_std": node_iou_std,
        "graph_mean_edge_iou": mean_edge_iou,
        "graph_median_edge_iou": median_edge_iou,
        "graph_min_internal_edge_iou": min_edge_iou,
        "graph_area_cv": area_cv,
        "graph_size_reward": float(size_reward),
        "graph_underfill_penalty": float(underfill_penalty),
        "graph_num_nodes": num_nodes,
    }


def build_fast_graph_cache(threshold_results, min_edge_iou):
    result_by_t = {
        round(float(t), 2): v
        for t, v in threshold_results.items()
    }
    thresholds = sorted(result_by_t.keys())

    valid_thresholds = []
    flat_masks = []
    node_scores = []

    for t in thresholds:
        mask = binarize_result_mask(result_by_t[t]["mask"]).astype(np.uint8)
        area = int(mask.sum())

        if area > 0:
            valid_thresholds.append(t)
            flat_masks.append(mask.reshape(-1))
            node_scores.append(float(result_by_t[t]["sam_pred_iou"]))

    if len(valid_thresholds) == 0:
        return {
            "result_by_t": result_by_t,
            "all_thresholds": thresholds,
            "thresholds": [],
            "node_scores": np.zeros((0,), dtype=np.float32),
            "areas": np.zeros((0,), dtype=np.float32),
            "image_area": 0.0,
            "pairwise_iou_matrix": np.zeros((0, 0), dtype=np.float32),
            "adjacency_matrix": np.zeros((0, 0), dtype=bool),
        }

    # One vectorized mask pass per image. Greedy search below only reads these matrices.
    mask_matrix = np.stack(flat_masks, axis=0).astype(np.float32)
    areas = mask_matrix.sum(axis=1).astype(np.float32)
    image_area = float(mask_matrix.shape[1])

    intersections = np.matmul(mask_matrix, mask_matrix.T)
    unions = areas[:, None] + areas[None, :] - intersections
    pairwise_iou_matrix = np.where(
        unions > 0,
        intersections / (unions + 1e-8),
        1.0,
    ).astype(np.float32)
    np.fill_diagonal(pairwise_iou_matrix, 1.0)

    adjacency_matrix = pairwise_iou_matrix >= float(min_edge_iou)
    np.fill_diagonal(adjacency_matrix, False)

    return {
        "result_by_t": result_by_t,
        "all_thresholds": thresholds,
        "thresholds": valid_thresholds,
        "node_scores": np.asarray(node_scores, dtype=np.float32),
        "areas": areas,
        "image_area": image_area,
        "pairwise_iou_matrix": pairwise_iou_matrix,
        "adjacency_matrix": adjacency_matrix,
    }


def score_graph_index_set(
    graph_cache,
    selected_indices,
    graph_node_weight=0.45,
    graph_edge_weight=0.45,
    graph_area_weight=0.10,
    graph_size_weight=0.16,
    graph_underfill_weight=0.30,
    graph_min_nodes=16,
    graph_target_nodes=20,
):
    selected_indices = np.asarray(selected_indices, dtype=np.int64)
    num_nodes = int(selected_indices.size)

    if num_nodes == 0:
        return {
            "graph_base_score": 0.0,
            "graph_score": -1e18,
            "graph_mean_node_iou": 0.0,
            "graph_node_iou_std": 0.0,
            "graph_mean_edge_iou": 0.0,
            "graph_median_edge_iou": 0.0,
            "graph_min_internal_edge_iou": 0.0,
            "graph_area_cv": 0.0,
            "graph_size_reward": 0.0,
            "graph_underfill_penalty": graph_underfill_weight,
            "graph_num_nodes": 0,
        }

    node_scores = graph_cache["node_scores"][selected_indices]
    mean_node_iou = float(node_scores.mean())
    node_iou_std = float(node_scores.std())

    if num_nodes > 1:
        sub_iou = graph_cache["pairwise_iou_matrix"][np.ix_(selected_indices, selected_indices)]
        edge_values = sub_iou[np.triu_indices(num_nodes, k=1)]
        mean_edge_iou = float(edge_values.mean())
        median_edge_iou = float(np.median(edge_values))
        min_edge_iou = float(edge_values.min())
    else:
        mean_edge_iou = 0.0
        median_edge_iou = 0.0
        min_edge_iou = 0.0

    areas = graph_cache["areas"][selected_indices]
    mean_area = float(areas.mean())
    area_cv = float(areas.std() / (mean_area + 1e-8)) if mean_area > 1e-8 else 0.0

    graph_base_score = (
        graph_node_weight * mean_node_iou
        + graph_edge_weight * mean_edge_iou
        - graph_area_weight * area_cv
    )
    graph_min_nodes = max(1, int(graph_min_nodes))
    graph_target_nodes = max(graph_min_nodes, int(graph_target_nodes))
    size_reward = graph_size_weight * (
        np.log1p(float(min(num_nodes, graph_target_nodes)))
        / (np.log1p(float(graph_target_nodes)) + 1e-8)
    )
    underfill_ratio = max(0.0, float(graph_min_nodes - num_nodes) / float(graph_min_nodes))
    underfill_penalty = graph_underfill_weight * (underfill_ratio ** 2)
    graph_score = graph_base_score + size_reward - underfill_penalty

    return {
        "graph_base_score": float(graph_base_score),
        "graph_score": float(graph_score),
        "graph_mean_node_iou": mean_node_iou,
        "graph_node_iou_std": node_iou_std,
        "graph_mean_edge_iou": mean_edge_iou,
        "graph_median_edge_iou": median_edge_iou,
        "graph_min_internal_edge_iou": min_edge_iou,
        "graph_area_cv": area_cv,
        "graph_size_reward": float(size_reward),
        "graph_underfill_penalty": float(underfill_penalty),
        "graph_num_nodes": num_nodes,
    }


def select_graph_density_subgraph(
    threshold_results,
    min_edge_iou=0.70,
    graph_node_weight=0.45,
    graph_edge_weight=0.45,
    graph_area_weight=0.10,
    graph_size_weight=0.16,
    graph_underfill_weight=0.30,
    graph_min_nodes=16,
    graph_target_nodes=20,
    topk_seeds=8,
):
    """
    Fast graph-family selection.

    It keeps window10's size-constrained stable-subgraph idea, but caches all
    node scores, mask areas, pairwise mask IoUs, and adjacency once per image.
    The greedy search then scores candidate families by matrix indexing instead
    of repeatedly scanning full-resolution masks.
    """
    graph_cache = build_fast_graph_cache(threshold_results, min_edge_iou)
    result_by_t = graph_cache["result_by_t"]
    thresholds = graph_cache["all_thresholds"]
    valid_thresholds = graph_cache["thresholds"]

    if len(valid_thresholds) == 0:
        fallback_threshold = max(
            thresholds,
            key=lambda t: float(result_by_t[t]["sam_pred_iou"]),
        )
        fallback_threshold = round(float(fallback_threshold), 2)
        fallback_info = {
            "graph_base_score": float(result_by_t[fallback_threshold]["sam_pred_iou"]),
            "graph_score": float(result_by_t[fallback_threshold]["sam_pred_iou"]),
            "graph_mean_node_iou": float(result_by_t[fallback_threshold]["sam_pred_iou"]),
            "graph_node_iou_std": 0.0,
            "graph_mean_edge_iou": 0.0,
            "graph_median_edge_iou": 0.0,
            "graph_min_internal_edge_iou": 0.0,
            "graph_area_cv": 0.0,
            "graph_size_reward": 0.0,
            "graph_underfill_penalty": 0.0,
            "graph_num_nodes": 1,
            "graph_min_edge_iou": min_edge_iou,
            "graph_node_weight": graph_node_weight,
            "graph_edge_weight": graph_edge_weight,
            "graph_area_weight": graph_area_weight,
            "graph_size_weight": graph_size_weight,
            "graph_underfill_weight": graph_underfill_weight,
            "graph_min_nodes": graph_min_nodes,
            "graph_target_nodes": graph_target_nodes,
            "graph_fast_cache": True,
            "selection_method": "graph_density_empty_fallback",
            "fallback": True,
        }
        return [fallback_threshold], fallback_info

    topk_seeds = max(1, int(topk_seeds))
    graph_target_nodes = max(1, min(int(graph_target_nodes), len(valid_thresholds)))
    graph_min_nodes = max(1, min(int(graph_min_nodes), graph_target_nodes))
    seed_indices = np.argsort(-graph_cache["node_scores"])[:topk_seeds].astype(np.int64).tolist()

    best_thresholds = None
    best_info = None

    for seed_index in seed_indices:
        selected = [int(seed_index)]
        current_info = score_graph_index_set(
            graph_cache,
            selected,
            graph_node_weight=graph_node_weight,
            graph_edge_weight=graph_edge_weight,
            graph_area_weight=graph_area_weight,
            graph_size_weight=graph_size_weight,
            graph_underfill_weight=graph_underfill_weight,
            graph_min_nodes=graph_min_nodes,
            graph_target_nodes=graph_target_nodes,
        )
        trajectory = [(list(selected), dict(current_info))]

        while len(selected) < graph_target_nodes:
            selected_array = np.asarray(selected, dtype=np.int64)
            connected_to_selected = graph_cache["adjacency_matrix"][:, selected_array].any(axis=1)
            connected_to_selected[selected_array] = False
            candidate_pool = np.flatnonzero(connected_to_selected)

            if len(candidate_pool) == 0:
                break

            best_candidate = None
            best_candidate_info = None

            for candidate in candidate_pool:
                candidate = int(candidate)
                candidate_indices = sorted(selected + [candidate])
                candidate_info = score_graph_index_set(
                    graph_cache,
                    candidate_indices,
                    graph_node_weight=graph_node_weight,
                    graph_edge_weight=graph_edge_weight,
                    graph_area_weight=graph_area_weight,
                    graph_size_weight=graph_size_weight,
                    graph_underfill_weight=graph_underfill_weight,
                    graph_min_nodes=graph_min_nodes,
                    graph_target_nodes=graph_target_nodes,
                )

                if (
                    best_candidate_info is None
                    or candidate_info["graph_score"] > best_candidate_info["graph_score"] + 1e-8
                    or (
                        abs(candidate_info["graph_score"] - best_candidate_info["graph_score"]) <= 1e-8
                        and candidate_info["graph_mean_edge_iou"] > best_candidate_info["graph_mean_edge_iou"]
                    )
                ):
                    best_candidate = candidate
                    best_candidate_info = candidate_info

            if best_candidate is None:
                break

            selected = sorted(selected + [best_candidate])
            current_info = best_candidate_info
            trajectory.append((list(selected), dict(current_info)))

        eligible = [
            item for item in trajectory
            if item[1]["graph_num_nodes"] >= graph_min_nodes
        ]
        if len(eligible) == 0:
            max_nodes = max(item[1]["graph_num_nodes"] for item in trajectory)
            eligible = [
                item for item in trajectory
                if item[1]["graph_num_nodes"] == max_nodes
            ]

        seed_thresholds, seed_info = max(
            eligible,
            key=lambda item: (
                item[1]["graph_num_nodes"],
                item[1]["graph_score"],
                item[1]["graph_mean_edge_iou"],
                item[1]["graph_mean_node_iou"],
            ),
        )

        if (
            best_info is None
            or seed_info["graph_num_nodes"] > best_info["graph_num_nodes"]
            or (
                seed_info["graph_num_nodes"] == best_info["graph_num_nodes"]
                and seed_info["graph_score"] > best_info["graph_score"] + 1e-8
            )
        ):
            best_thresholds = seed_thresholds
            best_info = seed_info

    if best_thresholds is None or best_info is None:
        fallback_index = int(np.argmax(graph_cache["node_scores"]))
        best_thresholds = [fallback_index]
        best_info = score_graph_index_set(
            graph_cache,
            best_thresholds,
            graph_node_weight=graph_node_weight,
            graph_edge_weight=graph_edge_weight,
            graph_area_weight=graph_area_weight,
            graph_size_weight=graph_size_weight,
            graph_underfill_weight=graph_underfill_weight,
            graph_min_nodes=graph_min_nodes,
            graph_target_nodes=graph_target_nodes,
        )
        best_info["fallback"] = True

    best_threshold_indices = sorted([int(idx) for idx in best_thresholds])
    best_thresholds = [round(float(valid_thresholds[idx]), 2) for idx in best_threshold_indices]
    best_info["graph_underfilled"] = bool(best_info["graph_num_nodes"] < graph_min_nodes)
    best_info.update(
        {
            "selection_method": "graph_density",
            "graph_min_edge_iou": float(min_edge_iou),
            "graph_node_weight": float(graph_node_weight),
            "graph_edge_weight": float(graph_edge_weight),
            "graph_area_weight": float(graph_area_weight),
            "graph_size_weight": float(graph_size_weight),
            "graph_underfill_weight": float(graph_underfill_weight),
            "graph_min_nodes": int(graph_min_nodes),
            "graph_target_nodes": int(graph_target_nodes),
            "graph_topk_seeds": int(topk_seeds),
            "graph_fast_cache": True,
            "graph_valid_nodes": int(len(valid_thresholds)),
            "score_mean": best_info["graph_mean_node_iou"],
            "score_std": best_info["graph_node_iou_std"],
            "stability_pairwise_iou": best_info["graph_mean_edge_iou"],
            "stability_pairwise_iou_median": best_info["graph_median_edge_iou"],
            "area_cv": best_info["graph_area_cv"],
            "fg_ratio": float(
                graph_cache["areas"][best_threshold_indices].mean()
                / (graph_cache["image_area"] + 1e-8)
            ),
            "linear_window_score": best_info["graph_score"],
            "robust_window_score": best_info["graph_score"],
            "window_score": best_info["graph_score"],
        }
    )

    return best_thresholds, best_info


def get_stable_threshold_window(
    threshold_results,
    window_size=0.10,
    score_weight=1.0,
    stability_weight=0.5,
    area_penalty_weight=0.3,
    min_fg_ratio=1e-5,
    selection_method="robust_lcb",
    topsis_weights=(0.45, 0.40, 0.15),
    robust_score_std_weight=0.35,
    graph_node_weight=0.45,
    graph_edge_weight=0.45,
    graph_area_weight=0.10,
    graph_size_weight=0.16,
    graph_underfill_weight=0.30,
    graph_min_edge_iou=0.70,
    graph_min_nodes=16,
    graph_target_nodes=20,
    graph_topk_seeds=8,
):
    """
    选择一个稳定 threshold 族。

    当 selection_method="graph_density" 时，threshold mask 被视为图节点，
    SAM predicted IoU 是节点权重，mask 间 IoU 是边权重，最终选择高质量、
    高连通稳定性的阈值子图。保留原滑动窗口方法用于 ablation。

    返回：
        low_threshold:
            当前阈值族的左边界。

        max_threshold:
            当前阈值族中 SAM predicted IoU 最大的 threshold。

        high_threshold:
            当前阈值族的右边界。

        best_window_thresholds:
            当前阈值族中包含的所有 threshold。

        best_info:
            当前阈值族的统计信息。

    注意：
        最终保存的 labelslow / labelshigh 不再直接使用 low_threshold / high_threshold
        对应的单 mask，而是后面用 build_window_consensus_masks() 进行阈值族集成：

            labelshigh = 阈值族内所有 mask 的交集
            labelslow  = 阈值族内至少 low_vote_ratio 比例 mask 认为是前景的区域
    """
    raw_thresholds = sorted([float(t) for t in threshold_results.keys()])
    thresholds = [round(t, 2) for t in raw_thresholds]

    result_by_t = {
        round(float(t), 2): v
        for t, v in threshold_results.items()
    }

    if len(thresholds) == 0:
        raise ValueError("threshold_results is empty.")

    if selection_method == "graph_density":
        best_window_thresholds, best_info = select_graph_density_subgraph(
            threshold_results,
            min_edge_iou=graph_min_edge_iou,
            graph_node_weight=graph_node_weight,
            graph_edge_weight=graph_edge_weight,
            graph_area_weight=graph_area_weight,
            graph_size_weight=graph_size_weight,
            graph_underfill_weight=graph_underfill_weight,
            graph_min_nodes=graph_min_nodes,
            graph_target_nodes=graph_target_nodes,
            topk_seeds=graph_topk_seeds,
        )

        low_threshold = round(float(best_window_thresholds[0]), 2)
        high_threshold = round(float(best_window_thresholds[-1]), 2)
        max_threshold = max(
            best_window_thresholds,
            key=lambda t: float(result_by_t[t]["sam_pred_iou"]),
        )
        max_threshold = round(float(max_threshold), 2)

        print(
            "Graph-density threshold family selected:",
            {
                "subgraph_thresholds": best_window_thresholds,
                "labelslow_boundary": low_threshold,
                "labelmax_best_iou_threshold": max_threshold,
                "labelshigh_boundary": high_threshold,
                **best_info,
            }
        )

        return (
            low_threshold,
            max_threshold,
            high_threshold,
            best_window_thresholds,
            best_info,
        )

    best_window_thresholds = None
    best_window_score = -1e18
    best_info = None
    window_candidates = []

    for left_threshold in thresholds:
        right_threshold = round(left_threshold + window_size, 2)

        window_thresholds = [
            t for t in thresholds
            if left_threshold <= t <= right_threshold and t in result_by_t
        ]

        if len(window_thresholds) < 2:
            continue

        scores = np.asarray(
            [float(result_by_t[t]["sam_pred_iou"]) for t in window_thresholds],
            dtype=np.float32,
        )

        masks = [
            binarize_result_mask(result_by_t[t]["mask"])
            for t in window_thresholds
        ]

        mask_stack = np.stack(masks, axis=0).astype(np.uint8)
        areas = np.asarray([float(m.sum()) for m in masks], dtype=np.float32)

        image_area = float(masks[0].size)
        mean_area = float(areas.mean())
        fg_ratio = mean_area / (image_area + 1e-8)

        # 跳过几乎全空的窗口
        if mean_area <= 1e-8 or fg_ratio < min_fg_ratio:
            continue

        score_mean = float(scores.mean())
        score_std = float(scores.std())

        # 避免大背景区域主导稳定性判断
        union = mask_stack.max(axis=0) > 0
        if union.sum() == 0:
            continue

        pairwise_ious = []
        for i in range(len(masks)):
            for j in range(i + 1, len(masks)):
                pairwise_ious.append(compute_mask_iou(masks[i], masks[j]))

        if len(pairwise_ious) == 0:
            stability = 0.0
            stability_median = 0.0
        else:
            stability = float(np.mean(pairwise_ious))
            stability_median = float(np.median(pairwise_ious))

        area_std = float(areas.std())
        area_cv = area_std / (mean_area + 1e-8)

        window_score = (
            score_weight * score_mean
            + stability_weight * stability
            - area_penalty_weight * area_cv
        )
        robust_window_score = (
            score_weight * (score_mean - robust_score_std_weight * score_std)
            + stability_weight * stability_median
            - area_penalty_weight * area_cv
        )

        candidate_info = {
            "window_thresholds": window_thresholds,
            "score_mean": score_mean,
            "score_std": score_std,
            "stability_pairwise_iou": stability,
            "stability_pairwise_iou_median": stability_median,
            "area_cv": area_cv,
            "fg_ratio": fg_ratio,
            "linear_window_score": window_score,
            "robust_window_score": robust_window_score,
        }
        window_candidates.append(candidate_info)

        if selection_method in ["linear", "robust_lcb"]:
            active_score = window_score if selection_method == "linear" else robust_window_score

        if selection_method in ["linear", "robust_lcb"] and active_score > best_window_score:
            best_window_score = active_score
            best_window_thresholds = window_thresholds
            best_info = {
                "score_mean": score_mean,
                "score_std": score_std,
                "stability_pairwise_iou": stability,
                "stability_pairwise_iou_median": stability_median,
                "area_cv": area_cv,
                "fg_ratio": fg_ratio,
                "linear_window_score": window_score,
                "robust_window_score": robust_window_score,
                "robust_score_std_weight": robust_score_std_weight,
                "window_score": active_score,
                "selection_method": selection_method,
            }

    if selection_method == "topsis" and len(window_candidates) > 0:
        selected_window = select_window_by_topsis(
            window_candidates,
            weights=topsis_weights,
        )
        best_window_thresholds = selected_window["window_thresholds"]
        best_info = {
            "score_mean": selected_window["score_mean"],
            "score_std": selected_window["score_std"],
            "stability_pairwise_iou": selected_window["stability_pairwise_iou"],
            "stability_pairwise_iou_median": selected_window["stability_pairwise_iou_median"],
            "area_cv": selected_window["area_cv"],
            "fg_ratio": selected_window["fg_ratio"],
            "linear_window_score": selected_window["linear_window_score"],
            "robust_window_score": selected_window["robust_window_score"],
            "robust_score_std_weight": robust_score_std_weight,
            "topsis_closeness": selected_window["topsis_closeness"],
            "topsis_dist_best": selected_window.get("topsis_dist_best", 0.0),
            "topsis_dist_worst": selected_window.get("topsis_dist_worst", 0.0),
            "window_score": selected_window["topsis_closeness"],
            "selection_method": "topsis",
        }

    # 如果没有找到稳定窗口，则退化为单个最佳 threshold
    if best_window_thresholds is None:
        non_empty_thresholds = []

        for t in thresholds:
            if t not in result_by_t:
                continue

            mask = binarize_result_mask(result_by_t[t]["mask"])
            if mask.sum() > 0:
                non_empty_thresholds.append(t)

        if len(non_empty_thresholds) == 0:
            max_threshold = max(
                thresholds,
                key=lambda t: result_by_t[t]["sam_pred_iou"],
            )
        else:
            max_threshold = max(
                non_empty_thresholds,
                key=lambda t: result_by_t[t]["sam_pred_iou"],
            )

        max_threshold = round(float(max_threshold), 2)

        best_window_thresholds = [max_threshold]

        best_info = {
            "score_mean": float(result_by_t[max_threshold]["sam_pred_iou"]),
            "score_std": 0.0,
            "stability_pairwise_iou": 1.0,
            "stability_pairwise_iou_median": 1.0,
            "area_cv": 0.0,
            "fg_ratio": float(
                binarize_result_mask(result_by_t[max_threshold]["mask"]).sum()
            ) / (
                float(binarize_result_mask(result_by_t[max_threshold]["mask"]).size) + 1e-8
            ),
            "linear_window_score": float(result_by_t[max_threshold]["sam_pred_iou"]),
            "robust_window_score": float(result_by_t[max_threshold]["sam_pred_iou"]),
            "robust_score_std_weight": robust_score_std_weight,
            "window_score": float(result_by_t[max_threshold]["sam_pred_iou"]),
            "selection_method": f"{selection_method}_fallback",
            "fallback": True,
        }

        return (
            max_threshold,
            max_threshold,
            max_threshold,
            best_window_thresholds,
            best_info,
        )

    low_threshold = round(float(best_window_thresholds[0]), 2)
    high_threshold = round(float(best_window_thresholds[-1]), 2)

    max_threshold = max(
        best_window_thresholds,
        key=lambda t: result_by_t[t]["sam_pred_iou"],
    )
    max_threshold = round(float(max_threshold), 2)

    print(
        "Stable window selected:",
        {
            "window_thresholds": best_window_thresholds,
            "labelslow_boundary": low_threshold,
            "labelmax_best_iou_threshold": max_threshold,
            "labelshigh_boundary": high_threshold,
            **best_info,
        }
    )

    return (
        low_threshold,
        max_threshold,
        high_threshold,
        best_window_thresholds,
        best_info,
    )


def write_score_tables(output_dir, iou_records, selection_records):
    iou_path = os.path.join(output_dir, "sam_pred_iou_scores.csv")
    selection_path = os.path.join(output_dir, "sam_pred_iou_selection.csv")

    pd.DataFrame(iou_records).to_csv(iou_path, index=False)
    pd.DataFrame(selection_records).to_csv(selection_path, index=False)

    print(f"Saved SAM predicted IoU scores: {iou_path}")
    print(f"Saved SAM predicted IoU selections: {selection_path}")


# Main


def main(args):
    print("Generating SAM candidate-mask library using CRF thresholds + gaze point prompts...")

    os.makedirs(args.output, exist_ok=True)
    fixed_thresholds = parse_fixed_thresholds(args.fixed_thresholds, args.fixed_threshold)
    selected_output_dirs = {
        "labelslow": os.path.join(args.output, "labelslow"),
        "labelmax": os.path.join(args.output, "labelmax"),
        "labelshigh": os.path.join(args.output, "labelshigh"),
    }
    for selected_dir in selected_output_dirs.values():
        os.makedirs(selected_dir, exist_ok=True)


    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    sam = sam.to(device=args.device)
    predictor = SamPredictor(sam)

    threshold_dict = load_thresholds(args.threshold_json) if not args.fixed_thresholds else {}
    print("Threshold dict:", threshold_dict)
    print("Candidate thresholds:", fixed_thresholds)
    gaze_groups = load_gaze_csv(args.gaze_csv)

    image_paths = collect_targets(args.input)
    mask_paths = collect_targets(args.mask_input)

    image_paths = sorted(image_paths)
    mask_paths = sorted(mask_paths)

    mask_dict = build_stem_to_path(mask_paths)

    print(f"Images: {len(image_paths)}")
    print(f"CRF masks: {len(mask_paths)}")

    processed = 0
    skipped = 0
    iou_records = []
    selection_records = []

    all_low_thresholds = []
    all_max_thresholds = []
    all_high_thresholds = []

    for image_path in tqdm(image_paths):
        image_name = os.path.basename(image_path)
        image_stem = os.path.splitext(image_name)[0]

        if image_stem not in mask_dict:
            print(f"Warning: no matching CRF mask for image {image_name}, skipping.")
            skipped += 1
            continue

        mask_path = mask_dict[image_stem]

        image = read_image_any(image_path)
        if image is None:
            print(f"Could not load image: {image_path}, skipping.")
            skipped += 1
            continue

        crf_mask = read_mask_any(mask_path)
        if crf_mask is None:
            print(f"Could not load CRF mask: {mask_path}, skipping.")
            skipped += 1
            continue

        crf_mask = cv2.resize(
            crf_mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

        predictor.set_image(image)
        image_processed = False
        threshold_results = {}

        thresholds = fixed_thresholds
        if not args.fixed_thresholds:
            thresholds = [
                get_threshold_for_image(
                    threshold_dict,
                    image_path,
                    fixed_threshold=args.fixed_threshold,
                )
            ]

        for threshold in thresholds:

            candidate_crf_mask = (crf_mask > threshold).astype(np.uint8)

            if candidate_crf_mask.sum() == 0:
                empty_mask = np.zeros_like(candidate_crf_mask, dtype=np.float32)
                iou_records.append(
                    {
                        "image": image_name,
                        "threshold": threshold,
                        "sam_pred_iou": 0.0,
                        "empty_crf": True,
                    }
                )
                threshold_results[threshold] = {
                    "mask": empty_mask,
                    "num_contours": 0,
                    "sam_pred_iou": 0.0,
                }
                image_processed = True
                continue

            all_points, all_labels, bounding_boxes, num_contours = build_prompts_from_crf_and_gaze(
                mask=candidate_crf_mask,
                image_path=image_path,
                image=image,
                args=args,
                gaze_groups=gaze_groups,
            )

            final_mask, sam_pred_iou = get_final_mask(
                predictor=predictor,
                all_points=all_points,
                all_labels=all_labels,
                bounding_boxes=bounding_boxes,
                image=image,
                args=args,
                image_is_set=True,
            )
            iou_records.append(
                {
                    "image": image_name,
                    "threshold": threshold,
                    "sam_pred_iou": sam_pred_iou,
                    "empty_crf": False,
                }
            )
            threshold_results[threshold] = {
                "mask": final_mask,
                "num_contours": num_contours,
                "sam_pred_iou": sam_pred_iou,
            }
            image_processed = True

        if image_processed:
            low_threshold, max_threshold, high_threshold, window_thresholds, window_info = get_stable_threshold_window(
                threshold_results,
                window_size=args.stable_window_size,
                score_weight=1.0,
                stability_weight=0.5,
                area_penalty_weight=0.3,
                selection_method=args.window_selection,
                topsis_weights=(
                    args.topsis_score_weight,
                    args.topsis_stability_weight,
                    args.topsis_area_weight,
                ),
                robust_score_std_weight=args.robust_score_std_weight,
                graph_node_weight=args.graph_node_weight,
                graph_edge_weight=args.graph_edge_weight,
                graph_area_weight=args.graph_area_weight,
                graph_size_weight=args.graph_size_weight,
                graph_underfill_weight=args.graph_underfill_weight,
                graph_min_edge_iou=args.graph_min_edge_iou,
                graph_min_nodes=args.graph_min_nodes,
                graph_target_nodes=args.graph_target_nodes,
                graph_topk_seeds=args.graph_topk_seeds,
            )

            # 这里是核心：
            # labelshigh = 当前阈值族内所有 mask 的交集
            # labelslow  = 当前阈值族内至少 low_vote_ratio mask 认为是前景的区域
            # labelmax   = 当前阈值族内 SAM predicted IoU 最大的单 mask
            window_labels = build_window_consensus_masks(
                threshold_results=threshold_results,
                window_thresholds=window_thresholds,
                low_vote_ratio=args.low_vote_ratio,
            )

            # 防止 float key 不一致，max_threshold 使用 build_window_consensus_masks 里重新确认的值
            max_threshold = window_labels["max_threshold"]
            consensus_info = window_labels["consensus_info"]

            selected_thresholds = {
                "labelslow": low_threshold,
                "labelmax": max_threshold,
                "labelshigh": high_threshold,
            }

            print(
                "Selected labels:",
                {
                    **selected_thresholds,
                    "window_thresholds": window_thresholds,
                    "labelslow_type": window_labels["labelslow"]["type"],
                    "labelshigh_type": window_labels["labelshigh"]["type"],
                    "labelslow_area": consensus_info["labelslow_area"],
                    "labelshigh_area": consensus_info["labelshigh_area"],
                }
            )

            all_low_thresholds.append(low_threshold)
            all_max_thresholds.append(max_threshold)
            all_high_thresholds.append(high_threshold)

            selection_record = {
                "image": image_name,

                # 这里记录的是阈值族边界，不代表最终 labelslow / labelshigh 是单阈值 mask
                "low_threshold_boundary": low_threshold,
                "max_threshold_best_iou": max_threshold,
                "high_threshold_boundary": high_threshold,

                # 当前阈值族包含哪些 threshold
                "window_thresholds": ",".join([f"{t:.2f}" for t in window_thresholds]),

                # labelslow / labelshigh 的生成方式
                "low_vote_ratio": args.low_vote_ratio,
                "labelslow_type": window_labels["labelslow"]["type"],
                "labelmax_type": window_labels["labelmax"]["type"],
                "labelshigh_type": window_labels["labelshigh"]["type"],

                # 三个边界 / 最佳 threshold 的 SAM predicted IoU
                "low_boundary_sam_pred_iou": threshold_results[low_threshold]["sam_pred_iou"],
                "max_sam_pred_iou": threshold_results[max_threshold]["sam_pred_iou"],
                "high_boundary_sam_pred_iou": threshold_results[high_threshold]["sam_pred_iou"],

                # 最终集成 mask 的面积
                "labelslow_area": consensus_info["labelslow_area"],
                "labelshigh_area": consensus_info["labelshigh_area"],

                # 阈值族 / 图子图统计信息
                "window_selection_method": window_info.get("selection_method", args.window_selection),
                "window_score_mean": window_info.get("score_mean", 0.0),
                "window_score_std": window_info.get("score_std", 0.0),
                "window_stability_pairwise_iou": window_info.get("stability_pairwise_iou", 0.0),
                "window_stability_pairwise_iou_median": window_info.get("stability_pairwise_iou_median", 0.0),
                "window_area_cv": window_info.get("area_cv", 0.0),
                "window_fg_ratio": window_info.get("fg_ratio", 0.0),
                "linear_window_score": window_info.get("linear_window_score", 0.0),
                "robust_window_score": window_info.get("robust_window_score", 0.0),
                "robust_score_std_weight": window_info.get("robust_score_std_weight", args.robust_score_std_weight),
                "topsis_closeness": window_info.get("topsis_closeness", 0.0),
                "topsis_dist_best": window_info.get("topsis_dist_best", 0.0),
                "topsis_dist_worst": window_info.get("topsis_dist_worst", 0.0),
                "graph_base_score": window_info.get("graph_base_score", 0.0),
                "graph_score": window_info.get("graph_score", 0.0),
                "graph_mean_node_iou": window_info.get("graph_mean_node_iou", 0.0),
                "graph_node_iou_std": window_info.get("graph_node_iou_std", 0.0),
                "graph_mean_edge_iou": window_info.get("graph_mean_edge_iou", 0.0),
                "graph_median_edge_iou": window_info.get("graph_median_edge_iou", 0.0),
                "graph_min_internal_edge_iou": window_info.get("graph_min_internal_edge_iou", 0.0),
                "graph_area_cv": window_info.get("graph_area_cv", 0.0),
                "graph_size_reward": window_info.get("graph_size_reward", 0.0),
                "graph_underfill_penalty": window_info.get("graph_underfill_penalty", 0.0),
                "graph_underfilled": window_info.get("graph_underfilled", False),
                "graph_num_nodes": window_info.get("graph_num_nodes", len(window_thresholds)),
                "graph_min_edge_iou": window_info.get("graph_min_edge_iou", args.graph_min_edge_iou),
                "graph_node_weight": window_info.get("graph_node_weight", args.graph_node_weight),
                "graph_edge_weight": window_info.get("graph_edge_weight", args.graph_edge_weight),
                "graph_area_weight": window_info.get("graph_area_weight", args.graph_area_weight),
                "graph_size_weight": window_info.get("graph_size_weight", args.graph_size_weight),
                "graph_underfill_weight": window_info.get("graph_underfill_weight", args.graph_underfill_weight),
                "graph_min_nodes": window_info.get("graph_min_nodes", args.graph_min_nodes),
                "graph_target_nodes": window_info.get("graph_target_nodes", args.graph_target_nodes),
                "graph_topk_seeds": window_info.get("graph_topk_seeds", args.graph_topk_seeds),
                "graph_fast_cache": window_info.get("graph_fast_cache", False),
                "graph_valid_nodes": window_info.get("graph_valid_nodes", len(window_thresholds)),
                "window_score": window_info.get("window_score", 0.0),
            }
            selection_records.append(selection_record)

            # 保存最终三个 label
            # 注意：
            # labelslow 和 labelshigh 已经不是单 threshold 的结果了，
            # 而是阈值族集成后的结果。
            for role in ["labelslow", "labelmax", "labelshigh"]:
                result = window_labels[role]

                write_mask_to_folder(
                    result["mask"],
                    mask_path,
                    selected_output_dirs[role],
                    result["num_contours"],
                )

            processed += 1

    write_score_tables(args.output, iou_records, selection_records)
    if len(all_low_thresholds) > 0:
        mean_lows = float(np.mean(all_low_thresholds))
        mean_maxs = float(np.mean(all_max_thresholds))
        mean_highs = float(np.mean(all_high_thresholds))

        print("Dataset-level selected threshold means:")
        print(f"mean_labelslow: {mean_lows:.4f}")
        print(f"mean_labelmax: {mean_maxs:.4f}")
        print(f"mean_labelshigh: {mean_highs:.4f}")
    else:
        print("Dataset-level selected threshold means: no processed images.")
    print("SAM candidate library generation done!")
    print(f"Processed: {processed}, skipped: {skipped}")


if __name__ == "__main__":
    args = parser.parse_args()
    main(args)
