import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional


# NIH class names (single-label simplification: first non "No Finding" label wins)
CLASS_NAMES: List[str] = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule',
    'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia', 'No Finding'
]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def parse_single_label(finding_labels: str) -> int:
    """Map NIH multi-label string to a single class index for quick testing.
    Picks the first non 'No Finding' label if present, otherwise 'No Finding'."""
    labels = [l.strip() for l in finding_labels.split('|') if l.strip()]
    if not labels:
        return CLASS_TO_INDEX['No Finding']
    for l in labels:
        if l != 'No Finding' and l in CLASS_TO_INDEX:
            return CLASS_TO_INDEX[l]
    return CLASS_TO_INDEX['No Finding']


class LungXrayDataset(Dataset):
    """Dataset for NIH ChestX-ray subset prepared under data_subset/.

    Expects:
      data_dir/
        train/  val/  test/  (images)
        train_labels.csv  val_labels.csv  test_labels.csv (original NIH columns)
    """

    def __init__(self,
                 data_dir: str,
                 split: str,
                 transform: Optional[transforms.Compose] = None):
        assert split in { 'train', 'val', 'test' }, "split must be 'train'|'val'|'test'"
        self.data_dir = data_dir
        self.split = split
        self.transform = transform or self._get_default_transforms(split)

        # Load split CSV
        csv_path = os.path.join(self.data_dir, f"{split}_labels.csv")
        df = pd.read_csv(csv_path)

        # Build file list and labels
        image_dir = os.path.join(self.data_dir, split)
        self.images: List[str] = []
        self.labels: List[int] = []

        for _, row in df.iterrows():
            filename = str(row['Image Index'])
            full_path = os.path.join(image_dir, filename)
            if os.path.isfile(full_path):
                self.images.append(full_path)
                self.labels.append(parse_single_label(str(row['Finding Labels'])))

    def _get_default_transforms(self, split: str) -> transforms.Compose:
        if split == 'train':
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.images[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


def get_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test loaders for subset prepared under data_dir."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = LungXrayDataset(data_dir=data_dir, split='train')
    val_ds = LungXrayDataset(data_dir=data_dir, split='val')
    test_ds = LungXrayDataset(data_dir=data_dir, split='test')

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Example usage
    data_dir = "../data"
    train_loader, val_loader, test_loader = get_data_loaders(data_dir)
    
    # Print dataset statistics
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
