# -*- coding: utf-8 -*-
"""
使用 Qwen3-Embedding-4B 为 descriptions.json 中的每个样本生成 token-level embedding，
并为每张图像单独保存一个 .npy 文件，文件名与图像名对应。

运行示例（数据和模型路径可通过命令行参数指定）:
CUDA_VISIBLE_DEVICES=1 python getEmbedding_QWen_token.py --help
"""

import os
import json
import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


# 1. 路径配置：按需修改
INPUT_JSON = "/data/userdisk1/zyy/WeakSupervise/datasets/Gaze_BUSI/descriptions.json"
MODEL_PATH = "/data/userdisk1/zyy/BigModel/Qwen/Qwen3-Embedding-4B"
OUTPUT_DIR = "/data/userdisk1/zyy/WeakSupervise/datasets/Gaze_BUSI/qwen_token_embeddings_4B_pure"


# 2. 运行配置：按需修改
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# 如果你用 CUDA_VISIBLE_DEVICES=1 启动，这里就应该是 cuda:0
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# 最大 token 长度
MAX_LENGTH = 256

# 模型精度
TORCH_DTYPE = torch.bfloat16

# 是否只保存有效 token（去掉 padding）
# False: 保存固定形状 (1, MAX_LENGTH, hidden_dim)
# True : 保存实际有效长度 (1, valid_len, hidden_dim)
ONLY_SAVE_VALID_TOKENS = False

# 是否为每个样本额外保存一个 meta json，记录文本和保存形状
SAVE_META_JSON = True

# 是否跳过已经存在的 .npy 文件
SKIP_EXISTING = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate per-image Qwen token embeddings from descriptions.json."
    )
    parser.add_argument("--input-json", default=INPUT_JSON)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument(
        "--select-fields",
        "--selected-fields",
        nargs="+",
        default=None,
        help=(
            "Description fields to concatenate. Accepts either space-separated "
            "values or comma-separated chunks."
        ),
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip samples whose .npy file already exists.",
    )
    parser.add_argument(
        "--only-save-valid-tokens",
        action="store_true",
        help="Save only non-padding tokens instead of a fixed max-length tensor.",
    )
    parser.add_argument(
        "--no-meta-json",
        action="store_true",
        help="Do not write per-sample .meta.json files.",
    )
    return parser.parse_args()


def normalize_select_fields(values):
    if values is None:
        return list(SELECT_FIELDS)
    fields = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                fields.append(item)
    return fields


# 3. 你自己选择要拼接哪些字段
#    只要把想用的字段名写进来即可，顺序就是拼接顺序
FIELD_LABELS = {
    "segmentation_target": "Target",
    "location": "Location",
    "boundary": "Boundary",
    "characteristics": "Characteristics",
    "remarks": "Remarks",
    "tags": "Tags",
}


SELECT_FIELDS = [
    "segmentation_target",
    "location",
    "boundary",
    "characteristics",
    "remarks",
    "tags",
]



# 4. 工具函数
def safe_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, float)):
        return str(x)
    if isinstance(x, list):
        vals = []
        for item in x:
            if item is None:
                continue
            s = str(item).strip()
            if s != "":
                vals.append(s)
        return ", ".join(vals)
    return str(x).strip()


def build_text_from_description(desc: Dict[str, Any], selected_fields=None) -> str:
    """
    按 SELECT_FIELDS 中指定的字段顺序，把 description 里的内容拼成文本。
    """
    parts: List[str] = []
    selected_fields = selected_fields or SELECT_FIELDS

    for key in selected_fields:
        if key not in FIELD_LABELS:
            print(f"[Warning] field '{key}' not in FIELD_LABELS, skipped.")
            continue

        if key not in desc:
            continue

        value = desc.get(key, None)

        if value is None:
            continue
        if isinstance(value, str) and value.strip() == "":
            continue
        if isinstance(value, list) and len(value) == 0:
            continue

        value_text = safe_str(value)
        if value_text == "":
            continue

        label = FIELD_LABELS[key]
        parts.append(f"{label}: {value_text}")

    if len(parts) == 0:
        return "No description available."

    return "\n".join(parts)


def image_name_to_base(image_name: str) -> str:
    """
    支持：
    - xxx.jpg   -> xxx
    - xxx.png   -> xxx
    - xxx.nii.gz -> xxx
    - xxx.nii   -> xxx
    """
    lower_name = image_name.lower()
    if lower_name.endswith(".nii.gz"):
        return image_name[:-7]
    return Path(image_name).stem


def save_meta_json(meta_path: str, meta_info: Dict[str, Any]) -> None:
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_info, f, ensure_ascii=False, indent=4)


# 5. 主函数
def main():
    args = parse_args()
    input_json = args.input_json
    model_path = args.model_path
    output_dir = args.output_dir
    device = args.device
    max_length = args.max_length
    selected_fields = normalize_select_fields(args.select_fields)
    skip_existing = args.skip_existing or SKIP_EXISTING
    only_save_valid_tokens = args.only_save_valid_tokens or ONLY_SAVE_VALID_TOKENS
    save_meta_json_enabled = SAVE_META_JSON and not args.no_meta_json

    os.makedirs(output_dir, exist_ok=True)

    print("========== Environment ==========")
    print("torch.cuda.is_available() =", torch.cuda.is_available())
    print("torch.cuda.device_count() =", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f"visible cuda:{i} -> {torch.cuda.get_device_name(i)}")
    print("use device =", device)
    print("INPUT_JSON =", input_json)
    print("MODEL_PATH =", model_path)
    print("OUTPUT_DIR =", output_dir)
    print("MAX_LENGTH =", max_length)
    print("ONLY_SAVE_VALID_TOKENS =", only_save_valid_tokens)
    print("SKIP_EXISTING =", skip_existing)
    print("SELECT_FIELDS =", selected_fields)
    print("=================================\n")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    print("Loading model...")
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=TORCH_DTYPE,
        trust_remote_code=True
    ).to(device)
    model.eval()

    print("Reading JSON...")
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Total samples: {len(data)}")

    success_count = 0
    fail_count = 0
    skip_count = 0

    for item in tqdm(data, desc="Generating token embeddings"):
        try:
            sample_id = item.get("id", "")
            image_name = item.get("image", None)
            desc = item.get("description", {}) or {}

            if image_name is None:
                print(f"[Warning] sample id={sample_id} has no image field, skipped.")
                fail_count += 1
                continue

            text = build_text_from_description(desc, selected_fields)

            base_name = image_name_to_base(image_name)
            npy_path = os.path.join(output_dir, base_name + ".npy")
            meta_path = os.path.join(output_dir, base_name + ".meta.json")

            if skip_existing and os.path.exists(npy_path):
                skip_count += 1
                continue

            inputs = tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_length
            )

            # CPU 上先留一份 attention_mask，用来裁剪有效 token
            attention_mask_cpu = inputs["attention_mask"].clone()

            # 搬到 GPU/CPU
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)

            # 保留 batch 维: (1, seq_len, hidden_dim)
            token_features = outputs.last_hidden_state

            valid_len = int(attention_mask_cpu[0].sum().item())

            if only_save_valid_tokens:
                # 裁掉 padding，但仍然保留 batch 维
                token_features = token_features[:, :valid_len, :]

            token_features_np = token_features.float().cpu().numpy()
            np.save(npy_path, token_features_np)

            if save_meta_json_enabled:
                meta_info = {
                    "id": sample_id,
                    "image": image_name,
                    "npy_file": os.path.basename(npy_path),
                    "text": text,
                    "selected_fields": selected_fields,
                    "max_length": max_length,
                    "valid_token_length": valid_len,
                    "only_save_valid_tokens": only_save_valid_tokens,
                    "saved_shape": list(token_features_np.shape),
                    "dtype_saved": str(token_features_np.dtype),
                }
                save_meta_json(meta_path, meta_info)

            success_count += 1

        except Exception as e:
            print(f"\n[Error] Failed on sample id={item.get('id', '')}, image={item.get('image', '')}")
            print("Reason:", repr(e))
            fail_count += 1

    print("\n========== Finished ==========")
    print("Success:", success_count)
    print("Skipped:", skip_count)
    print("Failed :", fail_count)
    print("Saved to:", output_dir)
    print("==============================")



if __name__ == "__main__":
    main()
