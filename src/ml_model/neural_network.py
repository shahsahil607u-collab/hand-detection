"""
PyTorch ML Model for Gesture Classification
============================================
Neural network models (MLP and LSTM) for advanced gesture recognition.
Includes training, inference, and model management utilities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from pathlib import Path
import json
import time

from ..config import CONFIG, MLConfig, GestureType


@dataclass
class ModelMetrics:
    """Training and evaluation metrics."""
    loss: float
    accuracy: float
    epoch: int
    learning_rate: float


class GestureDataset(Dataset):
    """
    PyTorch Dataset for gesture landmark data.
    
    Expected data format:
    - features: (N, 63) array of flattened 21 landmarks * 3 coords
    - labels: (N,) array of gesture type indices
    """
    
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        augment: bool = False
    ):
        """
        Initialize dataset.
        
        Args:
            features: Landmark features array
            labels: Gesture labels array
            augment: Whether to apply data augmentation
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.augment = augment
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx]
        y = self.labels[idx]
        
        if self.augment:
            x = self._augment(x)
        
        return x, y
    
    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        """Apply data augmentation to landmark features."""
        # Add small noise
        noise = torch.randn_like(x) * 0.01
        x = x + noise
        
        # Random scaling
        scale = 0.9 + torch.rand(1) * 0.2  # 0.9 to 1.1
        x = x * scale
        
        return x


class GestureSequenceDataset(Dataset):
    """
    Dataset for LSTM-based gesture recognition.
    Contains sequences of landmark features.
    """
    
    def __init__(
        self,
        sequences: np.ndarray,  # (N, seq_len, 63)
        labels: np.ndarray,     # (N,)
    ):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.labels[idx]


class GestureMLP(nn.Module):
    """
    Multi-Layer Perceptron for gesture classification.
    
    Architecture:
    - Input: 63 features (21 landmarks * 3 coords)
    - Hidden layers with ReLU, BatchNorm, Dropout
    - Output: num_classes softmax
    """
    
    def __init__(
        self,
        input_size: int = 63,
        hidden_layers: List[int] = [128, 64, 32],
        num_classes: int = 8,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        
        self.input_size = input_size
        self.num_classes = num_classes
        
        # Build layers dynamically
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x)
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict gesture with confidence.
        
        Returns:
            Tuple of (predicted_class, confidence)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)
        return predicted, confidence


class GestureLSTM(nn.Module):
    """
    LSTM network for temporal gesture recognition.
    
    Captures temporal patterns across sequences of frames.
    """
    
    def __init__(
        self,
        input_size: int = 63,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 8,
        dropout_rate: float = 0.3,
        bidirectional: bool = True
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Fully connected layers
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_classes)
        )
        
        # Attention mechanism for weighted pooling
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, seq_len, features)
        """
        # LSTM encoding
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)
        
        # Attention weights
        attn_weights = self.attention(lstm_out)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Weighted sum
        context = torch.sum(lstm_out * attn_weights, dim=1)  # (batch, hidden*2)
        
        # Classification
        output = self.fc(context)
        
        return output
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict with confidence."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)
        return predicted, confidence


class ModelTrainer:
    """
    Training manager for gesture classification models.
    
    Features:
    - Training loop with validation
    - Learning rate scheduling
    - Early stopping
    - Model checkpointing
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Optional[MLConfig] = None,
        device: Optional[str] = None
    ):
        self.model = model
        self.config = config or CONFIG.ml
        
        # Device selection
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        
        # Training components
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.learning_rate
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Training history
        self.train_history: List[ModelMetrics] = []
        self.val_history: List[ModelMetrics] = []
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0
        self.early_stop_patience = 10
        
        print(f"[Trainer] Using device: {self.device}")
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None
    ) -> Dict:
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs (uses config if None)
            
        Returns:
            Training history dictionary
        """
        epochs = epochs or self.config.epochs
        
        print(f"[Trainer] Starting training for {epochs} epochs")
        
        for epoch in range(epochs):
            # Training phase
            train_metrics = self._train_epoch(train_loader, epoch)
            self.train_history.append(train_metrics)
            
            # Validation phase
            if val_loader is not None:
                val_metrics = self._validate(val_loader, epoch)
                self.val_history.append(val_metrics)
                
                # Learning rate scheduling
                self.scheduler.step(val_metrics.loss)
                
                # Early stopping check
                if val_metrics.loss < self.best_val_loss:
                    self.best_val_loss = val_metrics.loss
                    self.best_model_state = self.model.state_dict().copy()
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                if self.patience_counter >= self.early_stop_patience:
                    print(f"[Trainer] Early stopping at epoch {epoch + 1}")
                    break
                
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Train Loss: {train_metrics.loss:.4f}, Acc: {train_metrics.accuracy:.2%} | "
                      f"Val Loss: {val_metrics.loss:.4f}, Acc: {val_metrics.accuracy:.2%}")
            else:
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Train Loss: {train_metrics.loss:.4f}, Acc: {train_metrics.accuracy:.2%}")
        
        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("[Trainer] Restored best model")
        
        return {
            'train_history': self.train_history,
            'val_history': self.val_history,
            'best_val_loss': self.best_val_loss
        }
    
    def _train_epoch(self, loader: DataLoader, epoch: int) -> ModelMetrics:
        """Run one training epoch."""
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item() * batch_x.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(batch_y).sum().item()
            total += batch_y.size(0)
        
        return ModelMetrics(
            loss=total_loss / total,
            accuracy=correct / total,
            epoch=epoch,
            learning_rate=self.optimizer.param_groups[0]['lr']
        )
    
    def _validate(self, loader: DataLoader, epoch: int) -> ModelMetrics:
        """Run validation."""
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                
                total_loss += loss.item() * batch_x.size(0)
                _, predicted = outputs.max(1)
                correct += predicted.eq(batch_y).sum().item()
                total += batch_y.size(0)
        
        return ModelMetrics(
            loss=total_loss / total,
            accuracy=correct / total,
            epoch=epoch,
            learning_rate=self.optimizer.param_groups[0]['lr']
        )
    
    def save_model(self, path: str):
        """Save model to file."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': {
                'input_size': getattr(self.model, 'input_size', 63),
                'num_classes': getattr(self.model, 'num_classes', 8),
            },
            'train_history': self.train_history,
            'val_history': self.val_history,
        }, path)
        print(f"[Trainer] Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model from file."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_history = checkpoint.get('train_history', [])
        self.val_history = checkpoint.get('val_history', [])
        print(f"[Trainer] Model loaded from {path}")


class GesturePredictor:
    """
    Real-time gesture prediction using trained models.
    
    Handles model loading, preprocessing, and inference.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        use_lstm: bool = False,
        config: Optional[MLConfig] = None
    ):
        self.config = config or CONFIG.ml
        self.use_lstm = use_lstm
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Create model
        if use_lstm:
            self.model = GestureLSTM(
                input_size=self.config.input_features,
                num_classes=self.config.num_classes,
                dropout_rate=self.config.dropout_rate
            )
            self._sequence_buffer: List[np.ndarray] = []
        else:
            self.model = GestureMLP(
                input_size=self.config.input_features,
                hidden_layers=self.config.hidden_layers,
                num_classes=self.config.num_classes,
                dropout_rate=self.config.dropout_rate
            )
        
        self.model.to(self.device)
        self.model.eval()
        
        # Load weights if provided
        if model_path and Path(model_path).exists():
            self.load(model_path)
        
        # Gesture type mapping
        self._gesture_map = {i: g for i, g in enumerate(GestureType)}
        
        print(f"[Predictor] Initialized {'LSTM' if use_lstm else 'MLP'} model")
    
    def predict(self, features: np.ndarray) -> Tuple[GestureType, float]:
        """
        Predict gesture from landmark features.
        
        Args:
            features: Flattened landmark array (63,)
            
        Returns:
            Tuple of (GestureType, confidence)
        """
        if self.use_lstm:
            return self._predict_lstm(features)
        else:
            return self._predict_mlp(features)
    
    def _predict_mlp(self, features: np.ndarray) -> Tuple[GestureType, float]:
        """MLP prediction."""
        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)
        
        gesture_idx = predicted.item()
        gesture = self._gesture_map.get(gesture_idx, GestureType.UNKNOWN)
        
        return gesture, confidence.item()
    
    def _predict_lstm(self, features: np.ndarray) -> Tuple[GestureType, float]:
        """LSTM prediction with sequence buffering."""
        self._sequence_buffer.append(features)
        
        # Keep buffer at sequence length
        while len(self._sequence_buffer) > self.config.sequence_length:
            self._sequence_buffer.pop(0)
        
        # Need full sequence for prediction
        if len(self._sequence_buffer) < self.config.sequence_length:
            return GestureType.UNKNOWN, 0.0
        
        # Create sequence tensor
        sequence = np.array(self._sequence_buffer)
        x = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)
        
        gesture_idx = predicted.item()
        gesture = self._gesture_map.get(gesture_idx, GestureType.UNKNOWN)
        
        return gesture, confidence.item()
    
    def load(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"[Predictor] Loaded model from {path}")
    
    def reset(self):
        """Reset LSTM sequence buffer."""
        if self.use_lstm:
            self._sequence_buffer.clear()


class DatasetGenerator:
    """
    Generate and manage gesture training datasets.
    
    Features:
    - Record gestures from live camera
    - Save/load datasets
    - Data augmentation
    - Train/validation split
    """
    
    def __init__(self, save_dir: str = "data/gestures"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Recording state
        self._recording = False
        self._current_gesture: Optional[GestureType] = None
        self._recorded_frames: List[np.ndarray] = []
        
        # Dataset storage
        self.features: List[np.ndarray] = []
        self.labels: List[int] = []
        
        # Gesture index mapping
        self._gesture_to_idx = {g: i for i, g in enumerate(GestureType)}
    
    def start_recording(self, gesture: GestureType):
        """Start recording samples for a gesture."""
        self._recording = True
        self._current_gesture = gesture
        self._recorded_frames = []
        print(f"[Dataset] Recording started for: {gesture.name}")
    
    def add_frame(self, features: np.ndarray):
        """Add a frame during recording."""
        if self._recording:
            self._recorded_frames.append(features.copy())
    
    def stop_recording(self) -> int:
        """
        Stop recording and add samples to dataset.
        
        Returns:
            Number of samples recorded
        """
        if not self._recording:
            return 0
        
        self._recording = False
        num_samples = len(self._recorded_frames)
        
        if num_samples > 0 and self._current_gesture is not None:
            label_idx = self._gesture_to_idx[self._current_gesture]
            
            for frame in self._recorded_frames:
                self.features.append(frame)
                self.labels.append(label_idx)
            
            print(f"[Dataset] Recorded {num_samples} samples for {self._current_gesture.name}")
        
        self._recorded_frames = []
        self._current_gesture = None
        
        return num_samples
    
    def save(self, filename: str = "dataset.npz"):
        """Save dataset to file."""
        if len(self.features) == 0:
            print("[Dataset] No data to save")
            return
        
        path = self.save_dir / filename
        
        np.savez(
            path,
            features=np.array(self.features),
            labels=np.array(self.labels),
            gesture_map={g.name: i for g, i in self._gesture_to_idx.items()}
        )
        
        print(f"[Dataset] Saved {len(self.features)} samples to {path}")
    
    def load(self, filename: str = "dataset.npz"):
        """Load dataset from file."""
        path = self.save_dir / filename
        
        if not path.exists():
            print(f"[Dataset] File not found: {path}")
            return False
        
        data = np.load(path, allow_pickle=True)
        
        self.features = list(data['features'])
        self.labels = list(data['labels'])
        
        print(f"[Dataset] Loaded {len(self.features)} samples from {path}")
        return True
    
    def get_dataloaders(
        self,
        batch_size: int = 32,
        val_split: float = 0.2,
        augment: bool = True
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Create training and validation data loaders.
        
        Args:
            batch_size: Batch size
            val_split: Validation split ratio
            augment: Whether to augment training data
            
        Returns:
            Tuple of (train_loader, val_loader)
        """
        if len(self.features) == 0:
            raise ValueError("No data in dataset")
        
        features = np.array(self.features)
        labels = np.array(self.labels)
        
        # Shuffle and split
        indices = np.random.permutation(len(features))
        split_idx = int(len(features) * (1 - val_split))
        
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_dataset = GestureDataset(
            features[train_indices],
            labels[train_indices],
            augment=augment
        )
        
        val_dataset = GestureDataset(
            features[val_indices],
            labels[val_indices],
            augment=False
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        print(f"[Dataset] Created loaders - Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        
        return train_loader, val_loader
    
    def get_stats(self) -> Dict:
        """Get dataset statistics."""
        if len(self.labels) == 0:
            return {'total': 0, 'per_gesture': {}}
        
        labels_arr = np.array(self.labels)
        stats = {
            'total': len(self.labels),
            'per_gesture': {}
        }
        
        for gesture, idx in self._gesture_to_idx.items():
            count = np.sum(labels_arr == idx)
            stats['per_gesture'][gesture.name] = int(count)
        
        return stats
    
    @property
    def is_recording(self) -> bool:
        return self._recording
