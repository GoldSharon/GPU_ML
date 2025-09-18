import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Union, Dict, Any
from .base_model import BaseModel


class LogisticRegression(BaseModel):
    """
    GPU-accelerated Logistic Regression using PyTorch.
    Supports binary and multi-class classification.
    """

    def __init__(self, max_iter: int = 1000, C: float = 1.0, 
                 random_state: Optional[int] = None):
        super().__init__(random_state=random_state)
        self.max_iter = max_iter
        self.C = C  # Inverse of regularization strength
        
        # Model parameters (initialized during fit)
        self.linear = None
        self.classes_ = None
        self.n_classes_ = None
        self.coef_ = None
        self.intercept_ = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for logistic regression."""
        if self.linear is None:
            raise ValueError("Model must be fitted before making predictions")
        
        logits = self.linear(x)
        
        if self.n_classes_ == 2:
            # Binary classification: return probabilities for positive class
            return torch.sigmoid(logits).squeeze(-1)
        else:
            # Multi-class: return class probabilities
            return F.softmax(logits, dim=-1)

    def fit(self, X: Union[torch.Tensor, np.ndarray],
            y: Union[torch.Tensor, np.ndarray],
            epochs: int = None,
            lr: float = 0.01,
            batch_size: int = 32,
            validation_split: float = 0.0,
            verbose: bool = True,
            early_stopping_patience: Optional[int] = None) -> Dict[str, list]:
        """
        Fit the logistic regression model.
        """
        # Validate inputs
        X, y = self._validate_input(X, y)
        
        # Store feature information
        self.n_features_ = X.shape[1]
        
        # Move to device
        X, y = X.to(self.device), y.to(self.device)
        self.to_device()
        
        # Determine classes and number of classes
        y_flat = y.flatten()
        self.classes_ = torch.unique(y_flat).cpu().numpy()
        self.n_classes_ = len(self.classes_)
        
        # Initialize model layer
        if self.n_classes_ == 2:
            output_dim = 1  # Binary classification
        else:
            output_dim = self.n_classes_  # Multi-class
            
        self.linear = nn.Linear(self.n_features_, output_dim)
        self.to_device()
        
        # Prepare targets for loss function
        if self.n_classes_ == 2:
            # Binary classification: convert to 0/1 and keep as float
            y_binary = (y_flat == self.classes_[1]).float()
            targets = y_binary
            criterion = nn.BCEWithLogitsLoss()  # More numerically stable
        else:
            # Multi-class: convert to long indices
            targets = y_flat.long()
            criterion = nn.CrossEntropyLoss()
        
        # Use epochs parameter or default max_iter
        if epochs is None:
            epochs = self.max_iter
        
        # Setup optimizer with L2 regularization
        weight_decay = 1.0 / self.C if self.C > 0 else 0.0
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        
        # Custom fit function for logistic regression
        return self._custom_fit(X, targets, optimizer, criterion, epochs, 
                               batch_size, validation_split, verbose, early_stopping_patience)
    
    def _custom_fit(self, X: torch.Tensor, y: torch.Tensor,
                   optimizer: torch.optim.Optimizer, criterion: nn.Module,
                   epochs: int, batch_size: int, validation_split: float,
                   verbose: bool, early_stopping_patience: Optional[int]) -> Dict[str, list]:
        """Custom training loop with proper tensor handling."""
        
        # Split data if validation is requested
        if validation_split > 0:
            n_samples = X.shape[0]
            n_val = int(n_samples * validation_split)
            indices = torch.randperm(n_samples, device=self.device)
            
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
            
            X_train, y_train = X[train_indices], y[train_indices]
            X_val, y_val = X[val_indices], y[val_indices]
        else:
            X_train, y_train = X, y
            X_val, y_val = None, None
        
        # Create dataloader with proper pinning handling
        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        dataloader = torch.utils.data.DataLoader(
            dataset, 
            batch_size=min(batch_size, len(dataset)), 
            shuffle=True,
            pin_memory=False  # Disable pin_memory to avoid CUDA tensor pinning issues
        )
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [] if X_val is not None else None
        }
        
        # Early stopping variables
        best_val_loss = float('inf')
        patience_counter = 0
        
        self.train()
        
        for epoch in range(epochs):
            # Training phase
            epoch_loss = 0.0
            n_batches = 0
            
            for xb, yb in dataloader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                if self.n_classes_ == 2:
                    # Binary classification: use raw logits for BCEWithLogitsLoss
                    outputs = self.linear(xb).squeeze(-1)
                else:
                    # Multi-class: use logits for CrossEntropyLoss
                    outputs = self.linear(xb)
                
                loss = criterion(outputs, yb)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            
            avg_train_loss = epoch_loss / n_batches if n_batches > 0 else 0.0
            history['train_loss'].append(avg_train_loss)
            
            # Validation phase
            val_loss = None
            if X_val is not None:
                self.eval()
                with torch.no_grad():
                    if self.n_classes_ == 2:
                        val_outputs = self.linear(X_val).squeeze(-1)
                    else:
                        val_outputs = self.linear(X_val)
                    val_loss = criterion(val_outputs, y_val).item()
                    history['val_loss'].append(val_loss)
                self.train()
                
                # Early stopping
                if early_stopping_patience is not None:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        
                    if patience_counter >= early_stopping_patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch+1}")
                        break
            
            # Print progress
            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                if val_loss is not None:
                    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")
                else:
                    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}")
        
        # Store coefficients for sklearn compatibility
        self.coef_ = self.linear.weight.detach().cpu().numpy()
        if self.linear.bias is not None:
            self.intercept_ = self.linear.bias.detach().cpu().numpy()
        else:
            self.intercept_ = np.zeros(1 if self.n_classes_ == 2 else self.n_classes_)
        
        self.is_fitted = True
        return history

    def predict_proba(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Predict class probabilities."""
        X, _ = self._validate_input(X, check_fitted=True)
        X = X.to(self.device)

        self.eval()
        with torch.no_grad():
            if self.n_classes_ == 2:
                # Binary classification
                logits = self.linear(X).squeeze(-1)
                pos_probs = torch.sigmoid(logits)
                neg_probs = 1 - pos_probs
                probs = torch.stack([neg_probs, pos_probs], dim=1)
            else:
                # Multi-class
                logits = self.linear(X)
                probs = F.softmax(logits, dim=-1)

        return probs.cpu().numpy()

    def predict(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Predict class labels."""
        probs = self.predict_proba(X)
        class_indices = np.argmax(probs, axis=1)
        return self.classes_[class_indices]

    def score(self, X: Union[torch.Tensor, np.ndarray],
              y: Union[torch.Tensor, np.ndarray]) -> float:
        """Calculate accuracy for classification."""
        predictions = self.predict(X)
        y_np = y.cpu().numpy() if isinstance(y, torch.Tensor) else y
        y_flat = y_np.flatten()
        return np.mean(predictions == y_flat)
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        params = super().get_params()
        params.update({
            'max_iter': self.max_iter,
            'C': self.C,
            'classes_': self.classes_,
            'n_classes_': self.n_classes_,
            'coef_': self.coef_,
            'intercept_': self.intercept_
        })
        return params

    def __repr__(self):
        return f"LogisticRegression(max_iter={self.max_iter}, C={self.C})"