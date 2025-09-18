import torch
import torch.nn as nn
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Union, Tuple, Dict, Any
import warnings

try:
    from auto_ml.gpu_manager import gpu_manager
except ImportError:
    # Fallback if auto_ml is not available
    class DummyGPUManager:
        def get_optimal_device(self, required_memory_gb=0):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        def optimize_batch_size(self, batch_size, model_size_mb=0):
            return batch_size
        
        def memory_monitor(self, operation_name):
            from contextlib import nullcontext
            return nullcontext()
        
        def should_use_gpu(self, required_memory_gb=0):
            return torch.cuda.is_available(), "GPU available" if torch.cuda.is_available() else "No GPU"
        
        def clear_gpu_cache(self):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        def get_memory_stats(self):
            return {'cuda_available': torch.cuda.is_available()}
    
    gpu_manager = DummyGPUManager()


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for all ML models in the module.
    Provides common functionality for training, prediction, and device management.
    """
    
    def __init__(self, random_state: Optional[int] = None):
        super().__init__()
        self.device = gpu_manager.get_optimal_device()
        self.is_fitted = False
        self.feature_names_ = None
        self.n_features_ = None
        
        # Set random seed for reproducibility
        if random_state is not None:
            torch.manual_seed(random_state)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(random_state)
                torch.cuda.manual_seed_all(random_state)
            np.random.seed(random_state)
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (must be implemented by subclasses)."""
        pass
    
    def to_device(self):
        """Move the model to the available device (CPU/GPU)."""
        self.device = gpu_manager.get_optimal_device()
        self.to(self.device)
        return self
    
    def _validate_input(self, X: Union[torch.Tensor, np.ndarray], 
                       y: Optional[Union[torch.Tensor, np.ndarray]] = None,
                       check_fitted: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Validate and convert input data to torch tensors."""
        if check_fitted and not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions. Call fit() first.")
        
        # Convert to torch tensor if numpy array
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X).float()
        elif not isinstance(X, torch.Tensor):
            raise TypeError("X must be a numpy array or torch tensor")
        
        # Ensure X is 2D
        if X.dim() == 1:
            X = X.unsqueeze(0)
        elif X.dim() != 2:
            raise ValueError("X must be a 2D array/tensor")
        
        # Check feature consistency during prediction
        if check_fitted and self.n_features_ is not None:
            if X.shape[1] != self.n_features_:
                raise ValueError(f"X has {X.shape[1]} features, but model was trained on {self.n_features_} features")
        
        # Handle target variable
        y_tensor = None
        if y is not None:
            if isinstance(y, np.ndarray):
                y_tensor = torch.from_numpy(y).float()
            elif isinstance(y, torch.Tensor):
                y_tensor = y.float()
            else:
                raise TypeError("y must be a numpy array or torch tensor")
            
            # Ensure y is 1D or 2D
            if y_tensor.dim() == 0:
                y_tensor = y_tensor.unsqueeze(0)
            elif y_tensor.dim() > 2:
                raise ValueError("y must be 1D or 2D")
            
            # Check sample consistency
            if X.shape[0] != y_tensor.shape[0]:
                raise ValueError(f"X and y must have the same number of samples. "
                               f"X: {X.shape[0]}, y: {y_tensor.shape[0]}")
        
        return X.float(), y_tensor
    
    def _create_dataloader(self, X: torch.Tensor, y: torch.Tensor, 
                          batch_size: int, shuffle: bool = True) -> torch.utils.data.DataLoader:
        """Create a DataLoader from tensors."""
        optimized_batch_size = gpu_manager.optimize_batch_size(batch_size)
        
        dataset = torch.utils.data.TensorDataset(X, y)
        return torch.utils.data.DataLoader(
            dataset, 
            batch_size=min(optimized_batch_size, len(dataset)), 
            shuffle=shuffle,
            pin_memory=True if self.device.type == 'cuda' else False
        )
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            optimizer: Optional[torch.optim.Optimizer] = None,
            criterion: Optional[nn.Module] = None,
            epochs: int = 100,
            batch_size: int = 32,
            validation_split: float = 0.0,
            verbose: bool = True,
            early_stopping_patience: Optional[int] = None,
            lr: float = 0.01) -> Dict[str, list]:
        """
        Generic training loop with validation and early stopping support.
        
        Args:
            X: Features
            y: Targets
            optimizer: PyTorch optimizer
            criterion: Loss function
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data to use for validation
            verbose: Whether to print training progress
            early_stopping_patience: Number of epochs to wait for improvement
            lr: Learning rate
        
        Returns:
            Dictionary with training history
        """
        with gpu_manager.memory_monitor(f"Training {self.__class__.__name__}"):
            # Validate inputs
            X, y = self._validate_input(X, y)
            
            # Store feature information
            self.n_features_ = X.shape[1]
            
            self.device = gpu_manager.get_optimal_device()
            
            # Move to device
            X, y = X.to(self.device), y.to(self.device)
            self.to_device()
            
            # Split data if validation is requested
            if validation_split > 0:
                n_samples = X.shape[0]
                n_val = int(n_samples * validation_split)
                indices = torch.randperm(n_samples)
                
                val_indices = indices[:n_val]
                train_indices = indices[n_val:]
                
                X_train, y_train = X[train_indices], y[train_indices]
                X_val, y_val = X[val_indices], y[val_indices]
            else:
                X_train, y_train = X, y
                X_val, y_val = None, None
            
            # Create dataloader
            dataloader = self._create_dataloader(X_train, y_train, batch_size)
            
            # Default optimizer and criterion if not provided
            if optimizer is None:
                optimizer = torch.optim.Adam(self.parameters(), lr=lr)
            if criterion is None:
                criterion = nn.MSELoss()
            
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
                use_gpu, reason = gpu_manager.should_use_gpu()
                if not use_gpu and self.device.type == 'cuda':
                    if verbose:
                        print(f"Switching to CPU: {reason}")
                    self.device = torch.device('cpu')
                    self.to_device()
                    X_train, y_train = X_train.cpu(), y_train.cpu()
                    if X_val is not None:
                        X_val, y_val = X_val.cpu(), y_val.cpu()
                
                # Training phase
                epoch_loss = 0.0
                n_batches = 0
                
                for xb, yb in dataloader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    
                    optimizer.zero_grad()
                    
                    try:
                        preds = self.forward(xb)
                        loss = criterion(preds, yb)
                        loss.backward()
                        
                        # Gradient clipping to prevent exploding gradients
                        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                        
                        optimizer.step()
                        epoch_loss += loss.item()
                        n_batches += 1
                        
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            warnings.warn("GPU out of memory. Clearing cache and switching to CPU.")
                            gpu_manager.clear_gpu_cache()
                            self.device = torch.device('cpu')
                            self.to_device()
                            X_train, y_train = X_train.cpu(), y_train.cpu()
                            if X_val is not None:
                                X_val, y_val = X_val.cpu(), y_val.cpu()
                            # Retry the batch on CPU
                            xb, yb = xb.cpu(), yb.cpu()
                            preds = self.forward(xb)
                            loss = criterion(preds, yb)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                            optimizer.step()
                            epoch_loss += loss.item()
                            n_batches += 1
                        else:
                            raise e
                
                avg_train_loss = epoch_loss / n_batches if n_batches > 0 else 0.0
                history['train_loss'].append(avg_train_loss)
                
                # Validation phase
                val_loss = None
                if X_val is not None:
                    self.eval()
                    with torch.no_grad():
                        val_preds = self.forward(X_val)
                        val_loss = criterion(val_preds, y_val).item()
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
                    device_info = f"Device: {self.device}"
                    if val_loss is not None:
                        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}, {device_info}")
                    else:
                        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, {device_info}")
            
            self.is_fitted = True
            return history
    
    def predict(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Make predictions after training."""
        X, _ = self._validate_input(X, check_fitted=True)
        
        self.eval()
        X = X.to(self.device)
        
        with torch.no_grad():
            preds = self.forward(X)
        
        return preds.cpu().numpy()
    
    def predict_proba(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Predict class probabilities (for classification models)."""
        # This should be overridden by classification models
        raise NotImplementedError("predict_proba is only available for classification models")
    
    def score(self, X: Union[torch.Tensor, np.ndarray], 
              y: Union[torch.Tensor, np.ndarray]) -> float:
        """Calculate model score (R² for regression, accuracy for classification)."""
        X, y = self._validate_input(X, y, check_fitted=True)
        
        with torch.no_grad():
            y_pred = torch.from_numpy(self.predict(X))
            y = y.cpu()
            
            # R² score for regression
            ss_res = torch.sum((y - y_pred) ** 2)
            ss_tot = torch.sum((y - torch.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            
            return r2.item()
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            'device': self.device,
            'is_fitted': self.is_fitted,
            'n_features_': self.n_features_
        }
    
    def save_model(self, filepath: str):
        """Save model state."""
        if not self.is_fitted:
            warnings.warn("Saving unfitted model")
        
        torch.save({
            'model_state_dict': self.state_dict(),
            'model_params': self.get_params(),
            'model_class': self.__class__.__name__
        }, filepath)
    
    def load_model(self, filepath: str):
        """Load model state."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        
        # Restore model parameters
        params = checkpoint['model_params']
        self.is_fitted = params.get('is_fitted', False)
        self.n_features_ = params.get('n_features_')
        
        self.to_device()
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage of the model."""
        if self.device.type == 'cuda':
            gpu_info = gpu_manager.get_memory_stats()
            return {
                'gpu_memory_used': gpu_info.get('gpu', {}).get('used', 0.0),
                'gpu_memory_total': gpu_info.get('gpu', {}).get('total', 0.0),
                'gpu_utilization': gpu_info.get('gpu', {}).get('utilization', 0.0)
            }
        else:
            sys_info = gpu_manager.get_memory_stats()
            return {
                'system_memory_used': sys_info.get('system', {}).get('used', 0.0),
                'system_memory_total': sys_info.get('system', {}).get('total', 0.0),
                'system_utilization': sys_info.get('system', {}).get('utilization', 0.0)
            }
    
    def optimize_for_inference(self):
        """Optimize model for inference by switching to optimal device."""
        self.device = gpu_manager.get_optimal_device()
        self.to_device()
        self.eval()
        
        # Clear any cached gradients
        for param in self.parameters():
            param.grad = None
