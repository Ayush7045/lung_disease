import os
import pandas as pd
import shutil
from pathlib import Path
from typing import List, Dict
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SubsetDatasetPreparator:
    def __init__(self, 
                 data_root: str,
                 output_root: str,
                 subset_size: int = 5000,
                 train_ratio: float = 0.7,
                 val_ratio: float = 0.15):
        """
        Initialize subset dataset preparation
        
        Args:
            data_root: Root directory containing the original dataset
            output_root: Directory to store organized subset
            subset_size: Number of images to use for testing (default: 5000)
            train_ratio: Proportion of data for training
            val_ratio: Proportion of data for validation
        """
        self.data_root = Path(data_root)
        self.output_root = Path(output_root)
        self.subset_size = subset_size
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        
        # Create output directories
        self.splits = ['train', 'val', 'test']
        for split in self.splits:
            os.makedirs(self.output_root / split, exist_ok=True)
    
    def prepare_nih_subset(self, image_dir: str, label_file: str):
        """
        Prepare a subset of NIH ChestX-ray14 dataset for local testing
        
        Args:
            image_dir: Directory containing X-ray images
            label_file: Path to Data_Entry_2017.csv
        """
        logger.info(f"Preparing NIH ChestX-ray14 subset ({self.subset_size} images)...")
        
        # Read labels
        df = pd.read_csv(self.data_root / label_file)
        
        # Sample a subset while maintaining class distribution
        # Get class distribution
        disease_counts = {}
        for finding_labels in df['Finding Labels']:
            diseases = finding_labels.split('|')
            for disease in diseases:
                disease_counts[disease] = disease_counts.get(disease, 0) + 1
        
        logger.info(f"Original dataset size: {len(df)} images")
        
        # Sample subset
        subset_df = df.sample(n=min(self.subset_size, len(df)), random_state=42)
        
        # Get unique patient IDs from subset
        patient_ids = subset_df['Patient ID'].unique()
        
        # Split patients into train/val/test
        train_patients, temp_patients = train_test_split(
            patient_ids,
            train_size=self.train_ratio,
            random_state=42
        )
        
        val_ratio_adjusted = self.val_ratio / (1 - self.train_ratio)
        val_patients, test_patients = train_test_split(
            temp_patients,
            train_size=val_ratio_adjusted,
            random_state=42
        )
        
        # Create split mappings
        split_mapping = {
            'train': train_patients,
            'val': val_patients,
            'test': test_patients
        }
        
        # Organize images
        total_copied = 0
        for split, patients in split_mapping.items():
            split_df = subset_df[subset_df['Patient ID'].isin(patients)]
            
            copied_count = 0
            for _, row in split_df.iterrows():
                src_path = self.data_root / image_dir / row['Image Index']
                dst_path = self.output_root / split / row['Image Index']
                
                if src_path.exists():
                    shutil.copy2(src_path, dst_path)
                    copied_count += 1
                else:
                    logger.warning(f"Image not found: {src_path}")
            
            # Save labels for this split
            split_df.to_csv(self.output_root / f'{split}_labels.csv', index=False)
            
            logger.info(f"Processed {copied_count} images for {split} split")
            total_copied += copied_count
        
        logger.info(f"Subset preparation complete! Total images: {total_copied}")
        
        # Print class distribution for subset
        logger.info("\nClass distribution in subset:")
        subset_disease_counts = {}
        for finding_labels in subset_df['Finding Labels']:
            diseases = finding_labels.split('|')
            for disease in diseases:
                subset_disease_counts[disease] = subset_disease_counts.get(disease, 0) + 1
        
        for disease, count in sorted(subset_disease_counts.items()):
            percentage = (count / len(subset_df)) * 100
            logger.info(f"  {disease}: {count} ({percentage:.1f}%)")

def main():
    # Resolve project root relative to this script so it works from any CWD
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    # Try common raw_data locations
    raw_data_candidates = [
        project_root / 'raw_data',
        Path.cwd() / 'raw_data',
        project_root.parent / 'raw_data',
    ]
    resolved_data_root = None
    for candidate in raw_data_candidates:
        if candidate.exists():
            resolved_data_root = candidate
            break
    if resolved_data_root is None:
        # Fallback to project_root/raw_data even if it doesn't exist to surface a clear error
        resolved_data_root = project_root / 'raw_data'

    # Output subset alongside project root
    resolved_output_root = project_root / 'data_subset'

    # Configuration for local testing
    config = {
        'data_root': str(resolved_data_root),
        'output_root': str(resolved_output_root),
        'subset_size': 5000,  # Start with 5K images for testing
        'train_ratio': 0.7,
        'val_ratio': 0.15
    }

    print("Resolved paths:")
    print(f"  data_root:   {config['data_root']}")
    print(f"  output_root: {config['output_root']}")

    # Create dataset preparator
    preparator = SubsetDatasetPreparator(
        data_root=config['data_root'],
        output_root=config['output_root'],
        subset_size=config['subset_size'],
        train_ratio=config['train_ratio'],
        val_ratio=config['val_ratio']
    )

    # Prepare subset
    preparator.prepare_nih_subset(
        image_dir='images',
        label_file='Data_Entry_2017.csv'
    )

    # Use ASCII-only output to avoid Windows console encoding errors
    print("\nSubset ready for local testing!")
    print(f"Data location: {config['output_root']}")
    print(f"Images selected: {config['subset_size']}")
    print("Estimated training time: 2-4 hours per epoch")

if __name__ == "__main__":
    main()
