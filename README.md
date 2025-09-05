# Attention-Embedded CNN for Lung Disease Detection

This project implements an advanced deep learning model for lung disease detection from X-ray images. The model combines EfficientNet-B4 backbone with CBAM attention mechanism, prototype learning, and uncertainty quantification.

## Key Features

- EfficientNet-B4 backbone for robust feature extraction
- Convolutional Block Attention Module (CBAM) for focused feature attention
- Prototype learning for interpretable predictions
- Evidential Deep Learning for uncertainty quantification
- Comprehensive explainability tools (Grad-CAM, attention maps)

## Project Structure

```
lung-disease-detection/
├── data/                  # datasets (X-rays)
├── src/                   # source code
│   ├── preprocessing.py   # image normalization & augmentation
│   ├── model.py          # CNN + CBAM + prototypes + evidential head
│   ├── train.py          # training loop
│   ├── evaluate.py       # metrics, AUC, uncertainty
│   ├── explain.py        # Grad-CAM, CBAM maps, prototype retrieval
│   └── utils.py          # helper functions
├── notebooks/            # experiments, testing
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Model Architecture

1. **Backbone**: EfficientNet-B4 (truncated at stage 5)
   - Output feature maps: 14×14×112

2. **Attention**: CBAM (Convolutional Block Attention Module)
   - Channel attention
   - Spatial attention

3. **Prototype Learning**
   - K prototypes per class
   - Similarity-based classification

4. **Uncertainty Quantification**
   - Evidential Deep Learning head
   - Epistemic and aleatoric uncertainty estimation

## Usage

1. Data Preparation:
   - Place X-ray images in `data/` directory
   - Run preprocessing:
     ```python
     python src/preprocessing.py
     ```

2. Training:
   ```python
   python src/train.py
   ```

3. Evaluation:
   ```python
   python src/evaluate.py
   ```

4. Generate Explanations:
   ```python
   python src/explain.py
   ```

## Model Performance

- Classification metrics (to be updated)
- Uncertainty estimation (to be updated)
- Inference time: Target <50ms per image

## License

[Your License Here]
