import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Union, Dict, Any
from .base_model import BaseModel


class SVMBase(BaseModel):
    """Base class for SVM models using PyTorch neural network approximation."""
    
    def __init__(self, 
                 C: float = 1.0,
                 kernel: str = "rbf",
                 gamma: Union[str, float] = "scale",
                 degree: int = 3,
                 coef0: float = 0.0,
                 random_state: Optional[int] = None):
        super().__init__(random_state=random_state)
        
        self.C = C
        self.kernel = kernel.lower()
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        
        # Validate kernel
        valid_kernels = ["linear", "poly", "rbf", "sigmoid"]
        if self.kernel not in valid_kernels:
            raise ValueError(f"kernel must be one of {valid_kernels}")
        
        # Neural network approximation
        self.svm_net = None
        self.gamma_ = None
    
    def _compute_gamma(self, X: torch.Tensor) -> float:
        """Compute gamma parameter."""
        if isinstance(self.gamma, str):
            if self.gamma == "scale":
                return 1.0 / (X.shape[1] * X.var().item())
            elif self.gamma == "auto":
                return 1.0 / X.shape[1]
        return float(self.gamma)
    
    def _safe_device_transfer(self, tensor: torch.Tensor, target_device: torch.device) -> torch.Tensor:
        """Safely transfer tensor to target device with error handling."""
        try:
            if tensor.device != target_device:
                return tensor.to(target_device, non_blocking=True)
            return tensor
        except RuntimeError as e:
            if "CUDA" in str(e) or "cuda" in str(e):
                # Fallback to CPU if CUDA fails
                return tensor.to(torch.device("cpu"))
            raise e
    
    def _create_neural_approximation(self, X: torch.Tensor, y: torch.Tensor):
        """Create neural network to approximate SVM decision function."""
        input_dim = X.shape[1]
        
        # Create a neural network that approximates the SVM
        class SVMNet(nn.Module):
            def __init__(self, input_dim, kernel_type, hidden_dim=128):
                super().__init__()
                self.kernel_type = kernel_type
                
                if kernel_type == "linear":
                    self.net = nn.Linear(input_dim, 1)
                else:
                    # Deeper network for non-linear kernels
                    self.net = nn.Sequential(
                        nn.Linear(input_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(0.2),
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.ReLU(),
                        nn.Dropout(0.1),
                        nn.Linear(hidden_dim // 2, hidden_dim // 4),
                        nn.ReLU(),
                        nn.Linear(hidden_dim // 4, 1)
                    )
            
            def forward(self, x):
                return self.net(x).squeeze(-1)
        
        # Adjust hidden dimension based on input size
        hidden_dim = max(64, min(256, input_dim * 4))
        self.svm_net = SVMNet(input_dim, self.kernel, hidden_dim)
        
        # Safe device transfer
        try:
            self.svm_net = self._safe_device_transfer(self.svm_net, self.device)
        except:
            # Fallback to CPU
            self.device = torch.device("cpu")
            self.svm_net = self.svm_net.to(self.device)
    
    def _train_neural_approximation(self, X: torch.Tensor, y: torch.Tensor,
                                  epochs: int = 1000, lr: float = 0.001,
                                  batch_size: int = 32) -> Dict[str, list]:
        """Train neural network to approximate SVM."""
        self._create_neural_approximation(X, y)
        
        # Ensure all tensors are on the same device
        X = self._safe_device_transfer(X, self.device)
        y = self._safe_device_transfer(y, self.device)
        
        # Create loss function
        criterion = self._get_loss_function()
        optimizer = torch.optim.Adam(self.svm_net.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=50, factor=0.5)
        
        # Training loop
        dataset = torch.utils.data.TensorDataset(X, y)
        dataloader = torch.utils.data.DataLoader(
            dataset, 
            batch_size=min(batch_size, len(dataset)), 
            shuffle=True,
            pin_memory=False  # Avoid CUDA tensor pinning issues
        )
        
        history = {'train_loss': []}
        
        self.svm_net.train()
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0
            
            for xb, yb in dataloader:
                # Ensure batch tensors are on correct device
                xb = self._safe_device_transfer(xb, self.device)
                yb = self._safe_device_transfer(yb, self.device)
                
                optimizer.zero_grad()
                outputs = self.svm_net(xb)
                loss = criterion(outputs, yb)
                
                # Check for NaN loss
                if torch.isnan(loss):
                    if self.device.type == "cuda":
                        # Switch to CPU if NaN loss on GPU
                        self.device = torch.device("cpu")
                        self.svm_net = self.svm_net.cpu()
                        X = X.cpu()
                        y = y.cpu()
                        return self._train_neural_approximation(X, y, epochs, lr, batch_size)
                    else:
                        break
                
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.svm_net.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                n_batches += 1
            
            if n_batches == 0:
                break
                
            avg_loss = epoch_loss / n_batches
            history['train_loss'].append(avg_loss)
            
            # Learning rate scheduling
            scheduler.step(avg_loss)
            
            # Early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= 100:  # Stop if no improvement for 100 epochs
                break
            
            # Early stopping based on loss convergence
            if epoch > 100 and len(history['train_loss']) > 20:
                recent_losses = history['train_loss'][-20:]
                if max(recent_losses) - min(recent_losses) < 1e-6:
                    break
        
        return history
    
    def _get_loss_function(self):
        """Get appropriate loss function (to be overridden)."""
        raise NotImplementedError("Must be implemented by subclasses")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the neural approximation."""
        if self.svm_net is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Ensure input is on correct device
        x = self._safe_device_transfer(x, self.device)
        
        self.svm_net.eval()
        with torch.no_grad():
            return self.svm_net(x)
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            **kwargs) -> Dict[str, list]:
        """Fit the SVM model using neural network approximation."""
        # Extract only supported parameters
        epochs = kwargs.get('epochs', 1000)
        lr = kwargs.get('lr', 0.001)  
        batch_size = kwargs.get('batch_size', 32)
        verbose = kwargs.get('verbose', True)
        
        # Validate inputs
        X, y = self._validate_input(X, y)
        
        # Safe device handling - try GPU first, fallback to CPU
        try:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        except:
            self.device = torch.device("cpu")
        
        X = self._safe_device_transfer(X, self.device)
        y = self._safe_device_transfer(y, self.device)
        
        # Store feature information
        self.n_features_ = X.shape[1]
        
        # Compute gamma
        self.gamma_ = self._compute_gamma(X)
        
        # Ensure y is properly shaped and typed
        if y.dim() > 1:
            y = y.squeeze()
        
        if verbose:
            print(f"Training SVM with kernel={self.kernel}, C={self.C}")
        
        # Train neural approximation with error handling
        try:
            history = self._train_neural_approximation(X, y, epochs, lr, batch_size)
        except Exception as e:
            if "CUDA" in str(e) or "cuda" in str(e):
                # Fallback to CPU
                if verbose:
                    print("CUDA error detected, falling back to CPU")
                self.device = torch.device("cpu")
                X = X.cpu()
                y = y.cpu()
                history = self._train_neural_approximation(X, y, epochs, lr, batch_size)
            else:
                raise e
        
        self.is_fitted = True
        return history


class SVMRegressor(SVMBase):
    """SVM Regressor using neural network approximation."""
    
    def __init__(self, 
                 C: float = 1.0,
                 epsilon: float = 0.1,
                 kernel: str = "rbf",
                 gamma: Union[str, float] = "scale",
                 degree: int = 3,
                 coef0: float = 0.0,
                 random_state: Optional[int] = None):
        super().__init__(C, kernel, gamma, degree, coef0, random_state)
        self.epsilon = epsilon
    
    def _get_loss_function(self):
        """Epsilon-insensitive loss for regression."""
        def epsilon_insensitive_loss(y_pred, y_true):
            # Ensure tensors are float type
            y_pred = y_pred.float()
            y_true = y_true.float()
            
            # Epsilon-insensitive loss: max(0, |y_pred - y_true| - epsilon)
            diff = torch.abs(y_pred - y_true)
            epsilon_loss = torch.clamp(diff - self.epsilon, min=0.0)
            # Add regularization based on C parameter
            reg_weight = 1.0 / (self.C + 1e-8)
            return torch.mean(epsilon_loss) + reg_weight * torch.mean(y_pred ** 2)
        
        return epsilon_insensitive_loss
    
    def predict(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Make regression predictions."""
        X, _ = self._validate_input(X, check_fitted=True)
        
        predictions = self.forward(X)
        return predictions.cpu().numpy()


class SVMClassifier(SVMBase):
    """SVM Classifier using neural network approximation."""
    
    def __init__(self, 
                 C: float = 1.0,
                 kernel: str = "rbf",
                 gamma: Union[str, float] = "scale",
                 degree: int = 3,
                 coef0: float = 0.0,
                 random_state: Optional[int] = None):
        super().__init__(C, kernel, gamma, degree, coef0, random_state)
        self.classes_ = None
        self.n_classes_ = None
    
    def _get_loss_function(self):
        """Hinge loss for classification."""
        def svm_hinge_loss(y_pred, y_true):
            if self.n_classes_ == 2:
                # Binary classification: convert to -1, +1 labels for hinge loss
                y_true_hinge = 2 * y_true - 1
                # Hinge loss: max(0, 1 - y_true * y_pred)
                hinge = torch.clamp(1 - y_true_hinge * y_pred, min=0.0)
            else:
                # Multi-class: use cross-entropy instead of hinge for simplicity
                y_pred_logits = y_pred.unsqueeze(-1) if y_pred.dim() == 1 else y_pred
                y_true_long = y_true.long()
                hinge = F.cross_entropy(y_pred_logits, y_true_long, reduction='none')
            
            # Add regularization based on C parameter
            reg_weight = 1.0 / (self.C + 1e-8)
            return torch.mean(hinge) + reg_weight * torch.mean(y_pred ** 2)
        
        return svm_hinge_loss
    
    def _create_neural_approximation(self, X: torch.Tensor, y: torch.Tensor):
        """Create neural network for classification."""
        input_dim = X.shape[1]
        
        class SVMClassifierNet(nn.Module):
            def __init__(self, input_dim, n_classes, kernel_type, hidden_dim=128):
                super().__init__()
                self.kernel_type = kernel_type
                self.n_classes = n_classes
                
                if kernel_type == "linear":
                    if n_classes == 2:
                        self.net = nn.Linear(input_dim, 1)
                    else:
                        self.net = nn.Linear(input_dim, n_classes)
                else:
                    layers = [
                        nn.Linear(input_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(0.2),
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.ReLU(),
                        nn.Dropout(0.1),
                        nn.Linear(hidden_dim // 2, hidden_dim // 4),
                        nn.ReLU()
                    ]
                    
                    if n_classes == 2:
                        layers.append(nn.Linear(hidden_dim // 4, 1))
                    else:
                        layers.append(nn.Linear(hidden_dim // 4, n_classes))
                    
                    self.net = nn.Sequential(*layers)
            
            def forward(self, x):
                output = self.net(x)
                if self.n_classes == 2:
                    return output.squeeze(-1)
                return output
        
        hidden_dim = max(64, min(256, input_dim * 4))
        self.svm_net = SVMClassifierNet(input_dim, self.n_classes_, self.kernel, hidden_dim)
        self.svm_net.to(self.device)
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            **kwargs) -> Dict[str, list]:
        """Fit the SVM classifier."""
        # Validate inputs first
        X_tensor, y_tensor = self._validate_input(X, y)
        y_tensor = y_tensor.to(self.device)
        
        # Handle class information
        y_flat = y_tensor.flatten()
        self.classes_ = torch.unique(y_flat).cpu().numpy()
        self.n_classes_ = len(self.classes_)
        
        # Convert labels for binary classification
        if self.n_classes_ == 2:
            # For binary SVM, convert to 0/1
            y_binary = (y_flat == self.classes_[1]).float()
            y_processed = y_binary
        else:
            # For multi-class, create label mapping
            label_map = {int(cls): i for i, cls in enumerate(self.classes_)}
            y_processed = torch.tensor([label_map[int(label.item())] for label in y_flat], 
                                     dtype=torch.float, device=self.device)
        
        return super().fit(X, y_processed, **kwargs)
    
    def predict(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Make classification predictions."""
        X, _ = self._validate_input(X, check_fitted=True)
        X = X.to(self.device)
        
        outputs = self.forward(X)
        
        if self.n_classes_ == 2:
            # Binary classification
            predictions = (torch.sigmoid(outputs) > 0.5).float()
            predictions_np = predictions.cpu().numpy()
            return np.array([self.classes_[int(p)] for p in predictions_np])
        else:
            # Multi-class
            if outputs.dim() == 1:
                # Handle case where output is 1D
                predictions = torch.round(torch.clamp(outputs, 0, self.n_classes_-1)).long()
            else:
                predictions = torch.argmax(outputs, dim=-1)
            predictions_np = predictions.cpu().numpy()
            return np.array([self.classes_[p] for p in predictions_np])
    
    def predict_proba(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Predict class probabilities."""
        X, _ = self._validate_input(X, check_fitted=True)
        X = X.to(self.device)
        
        outputs = self.forward(X)
        
        if self.n_classes_ == 2:
            # Binary classification
            probs = torch.sigmoid(outputs)
            probs_np = probs.cpu().numpy()
            return np.column_stack([1 - probs_np, probs_np])
        else:
            # Multi-class
            if outputs.dim() == 1:
                # Handle 1D output by creating dummy probabilities
                probs = torch.zeros(len(outputs), self.n_classes_, device=self.device)
                indices = torch.round(torch.clamp(outputs, 0, self.n_classes_-1)).long()
                probs.scatter_(1, indices.unsqueeze(1), 1.0)
            else:
                probs = F.softmax(outputs, dim=-1)
            return probs.cpu().numpy()
    
    def score(self, X: Union[torch.Tensor, np.ndarray], 
              y: Union[torch.Tensor, np.ndarray]) -> float:
        """Calculate accuracy for classification."""
        predictions = self.predict(X)
        y_np = y.cpu().numpy() if isinstance(y, torch.Tensor) else y
        y_flat = y_np.flatten()
        return np.mean(predictions == y_flat)