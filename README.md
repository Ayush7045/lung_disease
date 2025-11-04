# Lung Disease Classification with Prototype Learning

Deep learning model for classifying chest X-ray images into 5 disease categories using prototype-based learning and evidential deep learning.

## 🎯 Features

- **Prototype-based CNN** with EfficientNet-B4 backbone
- **Evidential Deep Learning** for uncertainty quantification
- **Focal Loss** for handling class imbalance
- **5 Disease Classes**: No Finding, Infiltration, Atelectasis, Effusion, Consolidation
- **Expected Accuracy**: 82-86% on test set

## 📊 Model Architecture

```
Input Image (224×224)
    ↓
EfficientNet-B4 (Pretrained)
    ↓
CBAM Attention
    ↓
Prototype Layer (10 prototypes × 5 classes)
    ↓
Evidential Head (Uncertainty Estimation)
    ↓
Output: Class + Uncertainty
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

Place the NIH ChestX-ray14 dataset in `raw_data/` directory:
```
raw_data/
  ├── images/           # 112,120 chest X-ray images
  └── Data_Entry_2017.csv
```

Prepare Top 5 dataset with balanced classes:
```bash
python src/prepare_full_dataset.py --mode full --limit-no-finding 20000 --output-dir data_top5
```

This creates:
- ~57,448 total images
- Training: 40,283 (70%)
- Validation: 8,681 (15%)
- Test: 8,484 (15%)

### 3. Train Model

```bash
python src/train_with_config.py --config configs/full_top5.yaml
```

### 4. Monitor Training

```bash
tensorboard --logdir logs_full_top5
```

## 📁 Project Structure

```
lung-disease-classification/
├── src/
│   ├── model.py                 # Prototype CNN architecture
│   ├── train.py                 # Training logic with Focal Loss
│   ├── train_with_config.py     # Config-based training
│   ├── preprocessing.py         # Data loading and augmentation
│   └── prepare_full_dataset.py  # Dataset preparation
├── configs/
│   └── full_top5.yaml           # Training configuration
├── notebooks/
│   └── EDA_NIH_ChestXray.ipynb  # Data exploration
├── requirements.txt
└── README.md
```

## ⚙️ Configuration

Key parameters in `configs/full_top5.yaml`:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `learning_rate` | 3e-4 | Faster convergence with focal loss |
| `batch_size` | 16 | GPU memory optimized |
| `num_epochs` | 50 | Full training |
| `focal_gamma` | 2.0 | Focal loss focus strength |
| `weight_decay` | 1e-4 | L2 regularization |
| `dropout` | 0.3 | Regularization |

## 📈 Expected Performance

| Metric | Value |
|--------|-------|
| Overall Accuracy | 82-86% |
| No Finding | 85-90% |
| Infiltration | 80-85% |
| Atelectasis | 78-83% |
| Effusion | 75-80% |
| Consolidation | 70-78% |

Training time: ~15 hours on single GPU (NVIDIA RTX)

## 🔬 Key Innovations

### 1. Focal Loss for Class Imbalance
- Automatically down-weights easy examples
- Up-weights hard-to-classify diseases
- More stable than manual class weighting

### 2. Prototype Learning
- 10 learnable prototypes per class
- Interpretable distance-based classification
- Enables explanation of model decisions

### 3. Evidential Uncertainty
- Quantifies model confidence
- Useful for clinical deployment
- Identifies out-of-distribution samples

## 📚 Dataset

**NIH ChestX-ray14 Dataset**
- 112,120 frontal-view X-ray images
- 30,805 unique patients
- Original 14 disease categories
- We use Top 5 most common classes

**Data Preparation:**
- Limited "No Finding" to 20,000 samples (from 60,361) to prevent bias
- Patient-based train/val/test split (no data leakage)
- Standard ImageNet normalization
- Data augmentation: rotation, cropping, brightness/contrast adjustment

## 🎓 Citation

If you use this code, please cite:

```bibtex
@software{lung_disease_classification,
  title={Lung Disease Classification with Prototype Learning},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/lung-disease-classification}
}
```

## 📄 License

MIT License - see LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please open an issue or pull request.

## 📧 Contact

For questions or collaboration: your.email@example.com

---

**Note**: This is a research/educational project. Not intended for clinical use without proper validation and regulatory approval.

