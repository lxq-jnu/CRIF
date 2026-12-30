"""
将Parquet格式的数据集转换为PNG文件，并生成JSON索引

输出目录结构（默认 ./data，可用 --data_root 或 MM_RIS_ROOT 覆盖）：
  <data_root>/
    train/
      ir/       # 红外图像
      vis/      # 可见光图像
      mask/     # 分割mask
    train_index.json  # JSON索引文件
"""

import os
import io
import json
import glob
import argparse
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm
import numpy as np
import pandas as pd
from PIL import Image


def load_parquet_files(parquet_path: str) -> pd.DataFrame:
    """
    加载parquet文件或目录下的所有parquet文件
    
    Args:
        parquet_path: parquet文件路径或目录路径
        
    Returns:
        DataFrame
    """
    if os.path.isdir(parquet_path):
        files = sorted(glob.glob(os.path.join(parquet_path, "*.parquet")))
        if not files:
            raise FileNotFoundError(f"No parquet files found in: {parquet_path}")
        print(f"Found {len(files)} parquet files, loading...")
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    else:
        df = pd.read_parquet(parquet_path)
    
    # 检查必需列
    required = ["image_name", "visible_image", "infrared_image", "question", "segmentation"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    
    # 删除缺失数据
    df = df.dropna(subset=required).reset_index(drop=True)
    print(f"Loaded {len(df)} valid samples")
    
    return df


def decode_image(img_bytes) -> Image.Image:
    """从bytes解码RGB图像"""
    return Image.open(io.BytesIO(bytes(img_bytes))).convert("RGB")


def decode_mask(mask_bytes) -> np.ndarray:
    """从NPY bytes解码mask（uint8数组）"""
    arr = np.load(io.BytesIO(bytes(mask_bytes)), allow_pickle=False)
    return (arr > 0).astype(np.uint8) * 255  # 转换为0-255范围


def convert_parquet_to_png(
    parquet_path: str,
    output_base_dir: str,
    split_name: str = "train"
):
    """
    将parquet数据转换为PNG文件并生成JSON索引
    
    Args:
        parquet_path: parquet文件路径
        output_base_dir: 输出基础目录（如 ./data）
        split_name: 数据集分割名称（train/val/test）
    """
    print(f"\n{'='*60}")
    print(f"Converting {split_name} dataset")
    print(f"{'='*60}")
    
    # 加载数据
    df = load_parquet_files(parquet_path)
    
    # 创建输出目录
    split_dir = Path(output_base_dir) / split_name
    ir_dir = split_dir / "ir"
    vis_dir = split_dir / "vis"
    mask_dir = split_dir / "mask"
    
    for d in [ir_dir, vis_dir, mask_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # JSON索引数据
    json_data: List[Dict] = []
    
    # 统计每个图像名称出现的次数，用于生成唯一mask编号
    image_counter: Dict[str, int] = {}
    # 已写出 IR/VIS 的图像名集合（同一图像对应多条文本时只写一次）
    saved_images: set = set()

    # 转换数据
    print(f"\nProcessing {len(df)} samples (saving IR/VIS images, masks, and JSON index)...")

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {split_name}"):
        image_name = row["image_name"]

        # 处理图像名称（去除扩展名，使用基本名称）
        base_name = os.path.splitext(image_name)[0]

        # 为同一图像的不同mask生成唯一编号
        if base_name not in image_counter:
            image_counter[base_name] = 0
        else:
            image_counter[base_name] += 1

        mask_id = image_counter[base_name]

        # 定义文件路径
        ir_path = ir_dir / f"{base_name}.png"
        vis_path = vis_dir / f"{base_name}.png"
        mask_path = mask_dir / f"{base_name}_{mask_id}.png"  # 唯一mask名称

        try:
            # 同一图像（可能对应多条文本）只写一次 IR/VIS
            if base_name not in saved_images:
                ir_img = decode_image(row["infrared_image"])
                vis_img = decode_image(row["visible_image"])
                ir_img.save(ir_path, "PNG", optimize=True)
                vis_img.save(vis_path, "PNG", optimize=True)
                saved_images.add(base_name)

            # 每个文本标注都保存一个 mask
            mask_np = decode_mask(row["segmentation"])
            mask_img = Image.fromarray(mask_np, mode="L")
            mask_img.save(mask_path, "PNG", optimize=True)

            # 添加到JSON索引（使用相对路径）
            json_data.append({
                "image_name": base_name,
                "ir_path": str(ir_path.relative_to(output_base_dir)),
                "vis_path": str(vis_path.relative_to(output_base_dir)),
                "mask_path": str(mask_path.relative_to(output_base_dir)),
                "question": row["question"],
                "original_name": image_name
            })
            
        except Exception as e:
            print(f"\nError processing {image_name}: {e}")
            continue
    
    # 保存JSON索引
    json_path = Path(output_base_dir) / f"{split_name}_index.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Successfully processed {len(json_data)} samples")
    print(f"  - IR images saved to: {ir_dir}")
    print(f"  - VIS images saved to: {vis_dir}")
    print(f"  - Masks saved to: {mask_dir}")
    print(f"  - JSON index saved to: {json_path}")
    print(f"  - Unique images: {len(saved_images)}")
    print(f"  - Total masks: {len(json_data)}")
    print(f"  - Mask size: {sum(p.stat().st_size for p in mask_dir.rglob('*.png')) / 1024 / 1024:.2f} MB")


def main():
    """主函数：转换 train、val、test 三个数据集。"""
    parser = argparse.ArgumentParser(
        description="Convert MM-RIS parquet files to PNG images and JSON indexes."
    )
    parser.add_argument(
        "--data_root",
        "--base_dir",
        dest="data_root",
        default=os.environ.get("MM_RIS_ROOT", "./data"),
        help="Directory containing mm_ris_{train,val,test}.parquet and receiving converted files "
             "(default: ./data; can also be set with MM_RIS_ROOT).",
    )
    args = parser.parse_args()

    base_dir = os.path.abspath(args.data_root)
    
    datasets = {
        "train": os.path.join(base_dir, "mm_ris_train.parquet"),
        "val": os.path.join(base_dir, "mm_ris_val.parquet"),
        "test": os.path.join(base_dir, "mm_ris_test.parquet")
    }
    
    # 转换所有数据集
    for split_name, parquet_path in datasets.items():
        if not os.path.exists(parquet_path):
            print(f"Warning: {parquet_path} not found, skipping...")
            continue
        
        try:
            convert_parquet_to_png(
                parquet_path=parquet_path,
                output_base_dir=base_dir,
                split_name=split_name
            )
        except Exception as e:
            print(f"Error converting {split_name}: {e}")
            continue
    
    print(f"\n{'='*60}")
    print("Conversion completed!")
    print(f"{'='*60}")
    
    # 输出统计信息
    print("\nDataset statistics:")
    for split_name in datasets.keys():
        json_path = os.path.join(base_dir, f"{split_name}_index.json")
        if os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"  {split_name:5s}: {len(data):5d} samples")


if __name__ == "__main__":
    main()
