import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Tuple, Optional
import os
from tqdm import tqdm
import numpy as np

from model import create_model
from preprocessing import get_data_loaders

class EvidentialLoss(nn.Module):
    def __init__(self, num_classes: int, lambda_reg: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_reg = lambda_reg
        
    def forward(self, 
                outputs: Dict[str, torch.Tensor],
                targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute evidential loss with uncertainty regularization
        
        Args:
            outputs: Dictionary containing model outputs
            targets: Ground truth labels
            
        Returns:
            tuple: (total_loss, loss_components)
        """
        evidence = outputs['evidence']
        alpha = outputs['alpha']
        
        # One-hot encode targets
        target_oh = F.one_hot(targets, num_classes=self.num_classes).float()
        
        # Compute KL divergence between predicted Dirichlet and target distribution
        S = torch.sum(alpha, dim=1, keepdim=True)
        A = torch.sum(target_oh * (torch.digamma(S) - torch.digamma(alpha)), dim=1)
        
        # Compute regularization term
        reg = self.lambda_reg * torch.sum(evidence, dim=1)
        
        # Total loss
        loss = A + reg
        
        return loss.mean(), {
            'kl_div': A.mean(),
            'reg': reg.mean()
        }

class PrototypeLoss(nn.Module):
    def __init__(self, temperature: float = 1.0):
        """Stable prototype loss using CE over class logits with temperature."""
        super().__init__()
        self.temperature = temperature

    def forward(self,
                outputs: Dict[str, torch.Tensor],
                targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits = outputs['logits'] / self.temperature
        ce = F.cross_entropy(logits, targets)
        return ce, {'ce': ce}

class Trainer:
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 num_classes: int,
                 learning_rate: float = 1e-4,
                 num_epochs: int = 100,
                 device: str = 'cuda',
                 checkpoint_dir: str = 'checkpoints',
                 log_dir: str = 'logs',
                 proto_weight: float = 0.1,
                 grad_clip: float = 1.0):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.proto_weight = proto_weight
        self.grad_clip = grad_clip
        
        # Create optimizers
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs
        )
        
        # Create loss functions
        self.evidential_loss = EvidentialLoss(num_classes=num_classes)
        self.prototype_loss = PrototypeLoss(temperature=1.0)
        
        # Setup logging and checkpointing
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.checkpoint_dir = checkpoint_dir
        self.writer = SummaryWriter(log_dir)
        
        # Initialize best metrics
        self.best_val_loss = float('inf')
        
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_evidence_loss = 0
        total_prototype_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch_idx, (data, targets) in enumerate(pbar):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Forward pass
            outputs = self.model(data)
            
            # Compute losses
            evidence_loss, evidence_components = self.evidential_loss(outputs, targets)
            prototype_loss, prototype_components = self.prototype_loss(outputs, targets)
            
            # Total loss with prototype weighting for stability
            loss = evidence_loss + self.proto_weight * prototype_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            if self.grad_clip is not None and self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            total_evidence_loss += evidence_loss.item()
            total_prototype_loss += prototype_loss.item()
            # Accuracy from logits
            logits = outputs['logits']
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'ev_loss': f'{evidence_loss.item():.4f}',
                'proto_loss': f'{prototype_loss.item():.4f}',
                'acc': f'{(100.0 * correct / max(total, 1)):.2f}%'
            })
        
        # Update learning rate
        self.scheduler.step()
        
        # Compute average losses
        avg_loss = total_loss / len(self.train_loader)
        avg_evidence_loss = total_evidence_loss / len(self.train_loader)
        avg_prototype_loss = total_prototype_loss / len(self.train_loader)
        accuracy = 100.0 * correct / max(total, 1)
        
        return {
            'loss': avg_loss,
            'evidence_loss': avg_evidence_loss,
            'prototype_loss': avg_prototype_loss,
            'accuracy': accuracy
        }
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        total_evidence_loss = 0
        total_prototype_loss = 0
        correct = 0
        total = 0
        
        for data, targets in tqdm(self.val_loader, desc='Validation'):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Forward pass
            outputs = self.model(data)
            
            # Compute losses
            evidence_loss, _ = self.evidential_loss(outputs, targets)
            prototype_loss, _ = self.prototype_loss(outputs, targets)
            loss = evidence_loss + self.proto_weight * prototype_loss
            
            # Update metrics
            total_loss += loss.item()
            total_evidence_loss += evidence_loss.item()
            total_prototype_loss += prototype_loss.item()
            # Accuracy from logits
            logits = outputs['logits']
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        # Compute average losses
        avg_loss = total_loss / len(self.val_loader)
        avg_evidence_loss = total_evidence_loss / len(self.val_loader)
        avg_prototype_loss = total_prototype_loss / len(self.val_loader)
        accuracy = 100.0 * correct / max(total, 1)
        
        return {
            'val_loss': avg_loss,
            'val_evidence_loss': avg_evidence_loss,
            'val_prototype_loss': avg_prototype_loss,
            'val_accuracy': accuracy
        }
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics
        }
        
        # Save latest checkpoint
        torch.save(
            checkpoint,
            os.path.join(self.checkpoint_dir, 'latest.pth')
        )
        
        # Save best checkpoint
        if metrics['val_loss'] < self.best_val_loss:
            self.best_val_loss = metrics['val_loss']
            torch.save(
                checkpoint,
                os.path.join(self.checkpoint_dir, 'best.pth')
            )
    
    def train(self):
        """Main training loop"""
        for epoch in range(self.num_epochs):
            # Train for one epoch
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            # Combine metrics
            metrics = {**train_metrics, **val_metrics}
            
            # Log metrics
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, epoch)
            
            # Save checkpoint
            self.save_checkpoint(epoch, metrics)
            
            # Print metrics
            print(f"\nEpoch {epoch} metrics:")
            for name, value in metrics.items():
                print(f"{name}: {value:.4f}")
            print()

def main():
    # Configuration
    config = {
        'data_dir': 'data_subset_balanced',
        'num_classes': 15,      # 14 diseases + "No Finding"
        'num_prototypes': 10,
        'batch_size': 8,       # use 8 if OOM
        'learning_rate': 1e-4,
        'num_epochs': 5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    # Create data loaders
    train_loader, val_loader, _ = get_data_loaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=0
    )
    
    # Create model
    model = create_model(
        num_classes=config['num_classes'],
        num_prototypes=config['num_prototypes']
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=config['num_classes'],
        learning_rate=config['learning_rate'],
        num_epochs=config['num_epochs'],
        device=config['device']
    )
    
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
