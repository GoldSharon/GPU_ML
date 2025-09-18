import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union, List, Dict, Any, Callable
import warnings
from copy import deepcopy
import math
from .base_model import BaseModel


class SimpleMLP(nn.Module):
    """Optimized Simple Multi-Layer Perceptron for use as base estimator."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = None, 
                 output_dim: int = 1, dropout: float = 0.1):
        super().__init__()
        
        if hidden_dims is None:
            # Reduced default size for better performance
            hidden_dims = [32, 16]
        
        layers = []
        prev_dim = input_dim
        
        # Hidden layers
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights properly
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights for better convergence."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, x):
        return self.network(x)


class BaggingBase(BaseModel):
    """Optimized base class for bagging ensemble methods."""
    
    def __init__(self, 
                 base_estimator: Optional[nn.Module] = None,
                 n_estimators: int = 5,  # Reduced default for better performance
                 max_samples: Union[int, float] = 1.0,
                 max_features: Union[int, float] = 1.0,
                 bootstrap: bool = True,
                 bootstrap_features: bool = False,
                 random_state: Optional[int] = None):
        super().__init__(random_state)
        
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        
        # Will store fitted estimators and their feature indices
        self.estimators_ = []
        self.estimators_features_ = []
        self.estimators_samples_ = []
        
        # Performance optimization flags
        self._use_batch_training = True
        self._memory_efficient = True
    
    def _make_estimator(self, input_dim: int, output_dim: int = 1) -> nn.Module:
        """Create a base estimator instance."""
        if self.base_estimator is None:
            # Use smaller network for better performance
            return SimpleMLP(input_dim=input_dim, output_dim=output_dim, 
                           hidden_dims=[16, 8])
        else:
            # Clone the base estimator
            estimator = deepcopy(self.base_estimator)
            return estimator
    
    def _generate_bagging_indices(self, n_samples: int, n_features: int, 
                                random_state: int) -> tuple:
        """Generate random indices for samples and features - optimized version."""
        # Use numpy for better performance with CPU operations
        np_gen = np.random.RandomState(random_state)
        
        # Sample indices
        if isinstance(self.max_samples, float):
            n_samples_bootstrap = max(1, int(self.max_samples * n_samples))
        else:
            n_samples_bootstrap = min(self.max_samples, n_samples)
        
        if self.bootstrap:
            sample_indices = np_gen.choice(n_samples, n_samples_bootstrap, replace=True)
        else:
            sample_indices = np_gen.choice(n_samples, n_samples_bootstrap, replace=False)
        
        # Feature indices
        if isinstance(self.max_features, float):
            n_features_bootstrap = max(1, int(self.max_features * n_features))
        else:
            n_features_bootstrap = min(self.max_features, n_features)
        
        if self.bootstrap_features:
            feature_indices = np_gen.choice(n_features, n_features_bootstrap, replace=True)
        else:
            feature_indices = np_gen.choice(n_features, n_features_bootstrap, replace=False)
        
        # Convert to tensors on the appropriate device
        sample_indices = torch.from_numpy(sample_indices).long()
        feature_indices = torch.from_numpy(feature_indices).long()
        
        return sample_indices, feature_indices
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Optimized forward pass through all estimators."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        device = x.device
        predictions = []
        
        # Process estimators in batches to manage memory
        batch_size = min(5, len(self.estimators_))  # Process 5 estimators at a time
        
        for i in range(0, len(self.estimators_), batch_size):
            batch_preds = []
            end_idx = min(i + batch_size, len(self.estimators_))
            
            for j in range(i, end_idx):
                estimator = self.estimators_[j]
                feature_indices = self.estimators_features_[j]
                
                # Ensure indices are on the correct device
                if feature_indices.device != device:
                    feature_indices = feature_indices.to(device)
                
                # Select features for this estimator
                x_subset = x[:, feature_indices]
                
                # Get prediction from this estimator
                estimator.eval()
                estimator.to(device)
                
                with torch.no_grad():
                    pred = estimator(x_subset)
                    # Ensure prediction has correct shape
                    if pred.dim() == 1:
                        pred = pred.unsqueeze(1)
                    batch_preds.append(pred.cpu())  # Move to CPU to save GPU memory
            
            predictions.extend(batch_preds)
            
            # Clear GPU cache after each batch
            if torch.cuda.is_available() and self._memory_efficient:
                torch.cuda.empty_cache()
        
        # Stack predictions on CPU first, then move to device if needed
        predictions = [p.to(device) for p in predictions]
        predictions = torch.stack(predictions, dim=2)  # Shape: [batch, output, n_estimators]
        
        return self._aggregate_predictions(predictions)
    
    def _aggregate_predictions(self, predictions: torch.Tensor) -> torch.Tensor:
        """Aggregate predictions from all estimators (to be overridden)."""
        raise NotImplementedError("Must be implemented by subclasses")
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            **kwargs) -> Dict[str, list]:
        """Optimized fit method for the bagging ensemble."""
        # Extract training parameters with better defaults
        epochs = kwargs.get('epochs', 20)  # Reduced default epochs
        lr = kwargs.get('lr', 0.01)  
        batch_size = kwargs.get('batch_size', 64)  # Larger batch size
        verbose = kwargs.get('verbose', False)  # Default to False for performance
        
        # Validate inputs
        X, y = self._validate_input(X, y)
        n_samples, n_features = X.shape
        
        # Store feature information
        self.n_features_ = n_features
        
        # Move to device
        self.to_device()
        X = X.to(self.device)
        y = y.to(self.device)
        
        # Determine output dimension
        if y.dim() == 1 or y.shape[1] == 1:
            output_dim = 1
        else:
            output_dim = y.shape[1]
        
        # Clear previous estimators
        self.estimators_ = []
        self.estimators_features_ = []
        self.estimators_samples_ = []
        
        # Training history
        history = {'train_losses': [], 'estimator_scores': []}
        
        # Train each estimator with optimizations
        for i in range(self.n_estimators):
            if verbose and i % max(1, self.n_estimators // 5) == 0:
                print(f"Training estimator {i+1}/{self.n_estimators}")
            
            # Generate random seed for this estimator
            estimator_seed = (self._random_state + i) if hasattr(self, '_random_state') and self._random_state is not None else i
            
            # Generate bagging indices
            sample_indices, feature_indices = self._generate_bagging_indices(
                n_samples, n_features, estimator_seed
            )
            
            # Move indices to device
            sample_indices = sample_indices.to(self.device)
            feature_indices = feature_indices.to(self.device)
            
            # Create bootstrap sample
            X_bootstrap = X[sample_indices][:, feature_indices]
            y_bootstrap = y[sample_indices]
            
            # Create and train estimator
            estimator = self._make_estimator(len(feature_indices), output_dim)
            estimator.to(self.device)
            
            # Setup optimizer and loss with better parameters
            optimizer = torch.optim.AdamW(estimator.parameters(), lr=lr, weight_decay=1e-5)
            criterion = self._get_criterion()
            
            # Optimized training loop
            estimator_losses = self._train_single_estimator(
                estimator, X_bootstrap, y_bootstrap, optimizer, criterion, epochs, batch_size
            )
            
            # Store fitted estimator
            self.estimators_.append(estimator.cpu())  # Store on CPU to save GPU memory
            self.estimators_features_.append(feature_indices.cpu())
            self.estimators_samples_.append(sample_indices.cpu())
            
            history['train_losses'].append(estimator_losses)
            
            # Calculate score on bootstrap sample
            if hasattr(self, '_calculate_score'):
                estimator.eval()
                estimator.to(self.device)
                with torch.no_grad():
                    bootstrap_preds = estimator(X_bootstrap)
                    score = self._calculate_score(bootstrap_preds, y_bootstrap)
                    history['estimator_scores'].append(score)
                estimator.cpu()  # Move back to CPU
            
            # Clear cache after each estimator
            if torch.cuda.is_available() and self._memory_efficient:
                torch.cuda.empty_cache()
        
        self.is_fitted = True
        
        if verbose:
            print(f"Bagging ensemble training completed with {len(self.estimators_)} estimators")
        
        return history
    
    def _train_single_estimator(self, estimator, X_batch, y_batch, optimizer, criterion, epochs, batch_size):
        """Optimized training for a single estimator with proper tensor handling."""
        estimator.train()
        losses = []
        
        # Early stopping parameters
        best_loss = float('inf')
        patience = max(5, epochs // 10)
        patience_counter = 0
        
        # Ensure y_batch has correct shape and dtype for criterion
        y_batch = self._prepare_targets_for_loss(y_batch, criterion)
        
        # Use simple batch training for small datasets
        if len(X_batch) <= batch_size:
            for epoch in range(epochs):
                optimizer.zero_grad()
                preds = estimator(X_batch)
                
                # Ensure prediction shape matches target requirements
                preds = self._prepare_predictions_for_loss(preds, y_batch, criterion)
                
                try:
                    loss = criterion(preds, y_batch)
                    loss.backward()
                    # Gradient clipping for stability
                    torch.nn.utils.clip_grad_norm_(estimator.parameters(), max_norm=0.5)
                    optimizer.step()
                    
                    loss_val = loss.item()
                    losses.append(loss_val)
                    
                    # Early stopping
                    if loss_val < best_loss:
                        best_loss = loss_val
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            break
                except Exception as e:
                    # If loss computation fails, skip this epoch
                    warnings.warn(f"Loss computation failed: {str(e)}")
                    continue
        else:
            # Use DataLoader for larger datasets
            dataset = torch.utils.data.TensorDataset(X_batch, y_batch)
            dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, shuffle=True, pin_memory=False
            )
            
            for epoch in range(epochs):
                epoch_loss = 0.0
                n_batches = 0
                
                for xb, yb in dataloader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    
                    # Prepare targets for this batch
                    yb = self._prepare_targets_for_loss(yb, criterion)
                    
                    optimizer.zero_grad()
                    preds = estimator(xb)
                    
                    # Prepare predictions for this batch
                    preds = self._prepare_predictions_for_loss(preds, yb, criterion)
                    
                    try:
                        loss = criterion(preds, yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(estimator.parameters(), max_norm=0.5)
                        optimizer.step()
                        
                        epoch_loss += loss.item()
                        n_batches += 1
                    except Exception as e:
                        warnings.warn(f"Batch loss computation failed: {str(e)}")
                        continue
                
                if n_batches > 0:
                    avg_loss = epoch_loss / n_batches
                    losses.append(avg_loss)
                    
                    # Early stopping
                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            break
        
        return losses
    
    def _prepare_targets_for_loss(self, targets, criterion):
        """Prepare targets with correct dtype for the loss function."""
        if isinstance(criterion, nn.CrossEntropyLoss):
            # CrossEntropyLoss requires Long targets
            return targets.long().view(-1)
        elif isinstance(criterion, nn.BCEWithLogitsLoss):
            # BCEWithLogitsLoss requires Float targets
            return targets.float().view(-1)
        else:
            # MSELoss and others typically require Float
            return targets.float()
    
    def _prepare_predictions_for_loss(self, predictions, targets, criterion):
        """Prepare predictions with correct shape for the loss function."""
        if isinstance(criterion, nn.CrossEntropyLoss):
            # CrossEntropyLoss expects [N, C] predictions
            if predictions.dim() == 1:
                predictions = predictions.unsqueeze(0)
            return predictions
        elif isinstance(criterion, nn.BCEWithLogitsLoss):
            # BCEWithLogitsLoss expects [N] or [N, 1] predictions
            return predictions.view(-1)
        else:
            # MSELoss expects matching shapes
            return predictions.view(targets.shape)
    
    def _get_criterion(self) -> nn.Module:
        """Get loss criterion (to be overridden by subclasses)."""
        raise NotImplementedError("Must be implemented by subclasses")


class BaggingRegressor(BaggingBase):
    """Optimized Bagging regressor using PyTorch with GPU support."""
    
    def __init__(self, 
                 base_estimator: Optional[nn.Module] = None,
                 n_estimators: int = 5,  # Reduced default
                 max_samples: Union[int, float] = 1.0,
                 max_features: Union[int, float] = 1.0,
                 bootstrap: bool = True,
                 bootstrap_features: bool = False,
                 random_state: Optional[int] = None):
        super().__init__(
            base_estimator, n_estimators, max_samples, max_features,
            bootstrap, bootstrap_features, random_state
        )
    
    def _get_criterion(self) -> nn.Module:
        """Return MSE loss for regression."""
        return nn.MSELoss()
    
    def _aggregate_predictions(self, predictions: torch.Tensor) -> torch.Tensor:
        """Average predictions from all estimators."""
        return torch.mean(predictions, dim=2).squeeze()
    
    def _calculate_score(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
        """Calculate R² score."""
        y_pred_flat = y_pred.flatten()
        y_true_flat = y_true.flatten()
        
        ss_res = torch.sum((y_true_flat - y_pred_flat) ** 2)
        ss_tot = torch.sum((y_true_flat - torch.mean(y_true_flat)) ** 2)
        if ss_tot == 0:
            return 1.0
        r2 = 1 - (ss_res / ss_tot)
        return r2.item()


class BaggingClassifier(BaggingBase):
    """Optimized Bagging classifier using PyTorch with GPU support."""
    
    def __init__(self, 
                 base_estimator: Optional[nn.Module] = None,
                 n_estimators: int = 5,  # Reduced default
                 max_samples: Union[int, float] = 1.0,
                 max_features: Union[int, float] = 1.0,
                 bootstrap: bool = True,
                 bootstrap_features: bool = False,
                 random_state: Optional[int] = None):
        super().__init__(
            base_estimator, n_estimators, max_samples, max_features,
            bootstrap, bootstrap_features, random_state
        )
        self.classes_ = None
        self.n_classes_ = None
    
    def _make_estimator(self, input_dim: int, output_dim: int = 1) -> nn.Module:
        """Create a base estimator for classification."""
        if self.base_estimator is None:
            # Use smaller network with correct output dimension
            return SimpleMLP(input_dim=input_dim, output_dim=self.n_classes_, 
                           hidden_dims=[16, 8])
        else:
            return deepcopy(self.base_estimator)
    
    def _get_criterion(self) -> nn.Module:
        """Return appropriate loss for classification."""
        if self.n_classes_ > 2:
            return nn.CrossEntropyLoss()
        else:
            return nn.BCEWithLogitsLoss()
    
    def _aggregate_predictions(self, predictions: torch.Tensor) -> torch.Tensor:
        """Majority voting for class predictions."""
        # For multi-class: take argmax then mode
        if self.n_classes_ > 2:
            # Convert logits to class predictions
            class_preds = torch.argmax(predictions, dim=1)  # [batch, n_estimators]
            # Take mode (most frequent class)
            final_preds, _ = torch.mode(class_preds, dim=1)
            return final_preds.float()
        else:
            # Binary classification: average probabilities then threshold
            avg_logits = torch.mean(predictions, dim=2).squeeze()
            return (torch.sigmoid(avg_logits) > 0.5).float()
    
    def predict_proba(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
            
        X, _ = self._validate_input(X, check_fitted=True)
        X = X.to(self.device)
        
        all_predictions = []
        
        # Process estimators in batches for memory efficiency
        for estimator, feature_indices in zip(self.estimators_, self.estimators_features_):
            feature_indices = feature_indices.to(self.device)
            x_subset = X[:, feature_indices]
            
            # Move estimator to device temporarily
            estimator.to(self.device)
            estimator.eval()
            
            with torch.no_grad():
                logits = estimator(x_subset)
                if logits.dim() == 1:
                    logits = logits.unsqueeze(1)
                all_predictions.append(logits.cpu())
            
            # Move back to CPU
            estimator.cpu()
            
            # Clear cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Combine predictions
        all_predictions = [p.to(self.device) for p in all_predictions]
        predictions = torch.stack(all_predictions, dim=2)
        avg_logits = torch.mean(predictions, dim=2)
        
        # Convert to probabilities
        if self.n_classes_ > 2:
            probs = torch.softmax(avg_logits, dim=1)
        else:
            sigmoid_probs = torch.sigmoid(avg_logits.squeeze())
            probs = torch.stack([1 - sigmoid_probs, sigmoid_probs], dim=1)
        
        return probs.cpu().numpy()
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            **kwargs) -> Dict[str, list]:
        """Fit the bagging classifier with proper label handling."""
        # Validate inputs
        X, y = self._validate_input(X, y)
        
        # Handle class labels properly
        y_flat = y.flatten()
        if isinstance(y_flat, torch.Tensor):
            unique_classes = torch.unique(y_flat).cpu().numpy()
        else:
            unique_classes = np.unique(y_flat)
        
        self.classes_ = unique_classes
        self.n_classes_ = len(unique_classes)
        
        # Create proper label mapping
        label_map = {cls: i for i, cls in enumerate(self.classes_)}
        
        # CRITICAL FIX: Always use Long tensors for multi-class CrossEntropyLoss
        if isinstance(y_flat, torch.Tensor):
            y_mapped_list = [label_map[int(label.item())] for label in y_flat]
        else:
            y_mapped_list = [label_map[label] for label in y_flat]
        
        # For multi-class: MUST be Long tensor for CrossEntropyLoss
        # For binary: can be Float for BCEWithLogitsLoss
        if self.n_classes_ > 2:
            y_mapped = torch.tensor(y_mapped_list, dtype=torch.long)
        else:
            y_mapped = torch.tensor(y_mapped_list, dtype=torch.float32)
        
        # Ensure 1D tensor
        y_mapped = y_mapped.view(-1)
        
        return super().fit(X, y_mapped, **kwargs)
    
    def _calculate_score(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
        """Calculate accuracy score."""
        y_pred = y_pred.to(y_true.device)
        
        if self.n_classes_ > 2:
            pred_classes = torch.argmax(y_pred, dim=1)
        else:
            pred_classes = (torch.sigmoid(y_pred.squeeze()) > 0.5).float()
        
        accuracy = torch.mean((pred_classes == y_true.float()).float())
        return accuracy.item()
    
    def score(self, X: Union[torch.Tensor, np.ndarray], 
              y: Union[torch.Tensor, np.ndarray]) -> float:
        """Calculate accuracy score."""
        X, y = self._validate_input(X, y, check_fitted=True)
        
        # Get predictions
        y_pred = self.predict(X)
        
        # Handle original labels
        if isinstance(y, torch.Tensor):
            y_true = y.cpu().numpy().flatten()
        else:
            y_true = y.flatten()
        
        # Map predictions back to original labels
        pred_labels = np.array([self.classes_[int(pred)] for pred in y_pred])
        
        accuracy = np.mean(pred_labels == y_true)
        return float(accuracy)