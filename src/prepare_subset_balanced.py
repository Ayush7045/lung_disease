import os
import shutil
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Consistent with src/preprocessing.py
CLASS_NAMES: List[str] = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule',
    'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia', 'No Finding'
]


def parse_primary_label(finding_labels: str) -> str:
    labels = [l.strip() for l in finding_labels.split('|') if l.strip()]
    if not labels:
        return 'No Finding'
    for l in labels:
        if l != 'No Finding' and l in CLASS_NAMES:
            return l
    return 'No Finding'


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def main():
    # Resolve project root so this script works from any CWD
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    # Configuration
    data_root = project_root / 'raw_data'
    output_root = project_root / 'data_subset_balanced'
    images_dir = data_root / 'images'

    label_csv = data_root / 'Data_Entry_2017.csv'

    # Tunables
    target_per_class = 300   # aim per class; capped by availability
    train_ratio = 0.7
    val_ratio = 0.15
    seed = 42

    np.random.seed(seed)

    if not label_csv.exists():
        raise FileNotFoundError(f"Labels not found: {label_csv}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    logger.info("Loading labels...")
    df = pd.read_csv(label_csv)
    df['primary_label'] = df['Finding Labels'].apply(parse_primary_label)

    # Filter only images that exist on disk
    logger.info("Filtering to images present on disk...")
    df['image_path'] = df['Image Index'].apply(lambda x: str(images_dir / x))
    df = df[df['image_path'].apply(lambda p: os.path.isfile(p))]
    logger.info(f"Usable rows after file check: {len(df)}")

    selected_parts: List[pd.DataFrame] = []
    counts: Dict[str, int] = {}
    logger.info("Sampling per-class balanced subset...")
    for cls in CLASS_NAMES:
        cls_df = df[df['primary_label'] == cls]
        if len(cls_df) == 0:
            logger.warning(f"Class '{cls}' has 0 samples available")
            continue
        take = min(target_per_class, len(cls_df))
        part = cls_df.sample(n=take, random_state=seed)
        selected_parts.append(part)
        counts[cls] = len(part)
    subset_df = pd.concat(selected_parts, axis=0).drop_duplicates(subset=['Image Index']).reset_index(drop=True)

    logger.info("Class counts in balanced subset (capped):")
    for cls in CLASS_NAMES:
        logger.info(f"  {cls}: {counts.get(cls, 0)}")
    logger.info(f"Total selected: {len(subset_df)}")

    # Train/val/test split by patient for leakage avoidance
    logger.info("Splitting by patient IDs into train/val/test...")
    patient_ids = subset_df['Patient ID'].unique()
    train_pat, temp_pat = train_test_split(patient_ids, train_size=train_ratio, random_state=seed)
    val_ratio_adj = val_ratio / (1 - train_ratio)
    val_pat, test_pat = train_test_split(temp_pat, train_size=val_ratio_adj, random_state=seed)

    split_map = {
        'train': set(train_pat),
        'val': set(val_pat),
        'test': set(test_pat)
    }

    # Prepare output dirs
    for split in ['train', 'val', 'test']:
        ensure_dir(output_root / split)

    # Copy images per split and write CSVs
    for split, pats in split_map.items():
        split_df = subset_df[subset_df['Patient ID'].isin(pats)].copy()
        copied = 0
        for _, row in split_df.iterrows():
            src = Path(row['image_path'])
            dst = output_root / split / row['Image Index']
            if not dst.exists():
                shutil.copy2(src, dst)
            copied += 1
        split_df.drop(columns=['image_path'], inplace=True)
        split_df.to_csv(output_root / f'{split}_labels.csv', index=False)
        logger.info(f"{split}: {len(split_df)} rows, {copied} images copied")

    logger.info("Balanced subset ready.")
    logger.info(f"Location: {output_root}")
    logger.info("Point train.py config data_dir to 'data_subset_balanced'")


if __name__ == '__main__':
    main()


