@echo off
echo ============================================================
echo Lung Disease Classification - Top 5 Training Setup
echo ============================================================
echo.

echo Step 1: Preparing Top 5 dataset with limited "No Finding"...
echo This will:
echo   - Select Top 5 classes
echo   - Limit "No Finding" to 20,000 samples (from 60,361)
echo   - Create balanced dataset with ~57,437 total samples
echo   - Split by patient ID (70%% train, 15%% val, 15%% test)
echo.

python src/prepare_full_dataset.py --mode full --limit-no-finding 20000 --output-dir data_top5

if errorlevel 1 (
    echo.
    echo ERROR: Dataset preparation failed!
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Step 2: Starting training with Top 5 configuration...
echo ============================================================
echo.
echo Training Parameters:
echo   - Classes: 5 (No Finding, Infiltration, Atelectasis, Effusion, Consolidation)
echo   - Epochs: 50 (no early stopping)
echo   - Batch Size: 32
echo   - Learning Rate: 1e-4
echo   - Model: EfficientNet-B4 with Prototype CNN
echo   - Regularization: Strong (dropout 0.5, weight decay 1e-3)
echo.
echo Training will run for all 50 epochs. Press Ctrl+C to stop manually.
echo.

python src/train_with_config.py --config configs/full_top5.yaml

if errorlevel 1 (
    echo.
    echo ERROR: Training failed!
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Training Complete!
echo ============================================================
echo.
echo Results saved to:
echo   - Checkpoints: checkpoints_full_top5/
echo   - Logs: logs_full_top5/
echo.
echo To view training progress:
echo   tensorboard --logdir logs_full_top5
echo.
pause

