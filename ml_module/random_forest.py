import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union, List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from functools import partial
import gc
import warnings
from .decision_tree import DecisionTreeRegressor, DecisionTreeClassifier
from .base_model import BaseModel

# Set up multiprocessing for better performance
mp.set_start_method('spawn', force=True)


class RandomForestBase(BaseModel):
    """Optimized base class for Random Forest models with parallel processing and memory management."""
    
    def __init__(self, 
                 n_estimators: int = 100,
                 max_depth: Optional[int] = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 max_features: Optional[Union[int, float, str]] = "sqrt",
                 bootstrap: bool = True,
                 random_state: Optional[int] = None,
                 max_nodes: int = 1000,
                 n_jobs: int = -1,  # New: parallel processing
                 batch_size: int = 1000,  # New: batch processing for predictions
                 memory_efficient: bool = True,  # New: memory optimization flag
                 use_gpu_parallel: bool = True):  # New: GPU parallel training
        super().__init__(random_state=random_state)
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_nodes = max_nodes
        
        # Parallel processing parameters
        self.n_jobs = n_jobs if n_jobs > 0 else mp.cpu_count()
        self.batch_size = batch_size
        self.memory_efficient = memory_efficient
        self.use_gpu_parallel = use_gpu_parallel and torch.cuda.is_available()
        
        self.estimators_ = []
        self.feature_importances_ = None
        
        # Memory management
        self._cached_predictions = {}
        self._enable_cache = False
        
    def _clear_memory_cache(self):
        """Clear all cached data and run garbage collection."""
        self._cached_predictions.clear()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        gc.collect()
    
    def _bootstrap_sample_parallel(self, X: torch.Tensor, y: torch.Tensor, 
                                  n_samples: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create bootstrap sample with deterministic seeding for parallel execution."""
        generator = torch.Generator(device=X.device)
        generator.manual_seed(seed)
        
        if self.bootstrap:
            indices = torch.randint(0, X.shape[0], (n_samples,), 
                                  generator=generator, device=X.device)
        else:
            indices = torch.randperm(X.shape[0], generator=generator, 
                                   device=X.device)[:n_samples]
        
        return X[indices], y[indices]
    
    def _train_single_tree(self, args: Tuple) -> Any:
        """Train a single tree (for parallel processing)."""
        tree_idx, X, y, random_seed = args
        
        try:
            # Move to GPU if available and not already there
            if self.use_gpu_parallel and not X.is_cuda:
                device = torch.device(f'cuda:{tree_idx % torch.cuda.device_count()}')
                X, y = X.to(device), y.to(device)
            
            # Create bootstrap sample
            X_bootstrap, y_bootstrap = self._bootstrap_sample_parallel(
                X, y, X.shape[0], random_seed
            )
            
            # Create and train tree
            tree = self._make_estimator(random_seed)
            if self.use_gpu_parallel:
                tree.device = X.device
            
            tree.fit(X_bootstrap, y_bootstrap)
            
            # Clear intermediate memory if memory efficient mode
            if self.memory_efficient:
                del X_bootstrap, y_bootstrap
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            return tree
            
        except Exception as e:
            warnings.warn(f"Error training tree {tree_idx}: {str(e)}")
            return None
    
    def _calculate_feature_importances_vectorized(self):
        """Calculate feature importances using vectorized operations."""
        if not self.estimators_:
            return
        
        n_features = self.n_features_
        
        # Collect all importances in a single tensor for efficiency
        importance_list = []
        for estimator in self.estimators_:
            if hasattr(estimator, 'feature_importances_') and estimator.feature_importances_ is not None:
                importance_list.append(torch.tensor(estimator.feature_importances_, 
                                                   dtype=torch.float32))
        
        if importance_list:
            importances = torch.stack(importance_list).mean(dim=0)
            # Normalize
            importances = importances / importances.sum()
            self.feature_importances_ = importances.numpy()
        else:
            self.feature_importances_ = np.zeros(n_features)
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            **kwargs) -> Dict[str, list]:
        """Optimized parallel fit method."""
        # Clear any previous memory
        self._clear_memory_cache()
        
        # Validate inputs
        X, y = self._validate_input(X, y)
        X, y = X.to(self.device), y.to(self.device)
        
        # Store feature information
        self.n_features_ = X.shape[1]
        
        # Clear previous estimators
        self.estimators_ = []
        
        # Prepare arguments for parallel training
        base_seed = self._random_state if hasattr(self, '_random_state') else 0
        train_args = [
            (i, X, y, base_seed + i) 
            for i in range(self.n_estimators)
        ]
        
        # Train trees in parallel
        if self.n_jobs == 1:
            # Sequential training
            for args in train_args:
                tree = self._train_single_tree(args)
                if tree is not None:
                    self.estimators_.append(tree)
        else:
            # Parallel training
            with ThreadPoolExecutor(max_workers=min(self.n_jobs, self.n_estimators)) as executor:
                trees = list(executor.map(self._train_single_tree, train_args))
                self.estimators_ = [tree for tree in trees if tree is not None]
        
        # Calculate feature importances efficiently
        self._calculate_feature_importances_vectorized()
        
        self.is_fitted = True
        
        # Clear memory after training
        if self.memory_efficient:
            self._clear_memory_cache()
        
        return {'train_loss': [0.0], 'n_trees_trained': len(self.estimators_)}
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Optimized forward pass with batching and parallel prediction."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Check cache first
        cache_key = id(x)
        if self._enable_cache and cache_key in self._cached_predictions:
            return self._cached_predictions[cache_key]
        
        n_samples = x.shape[0]
        predictions_list = []
        
        # Process in batches to manage memory
        for batch_start in range(0, n_samples, self.batch_size):
            batch_end = min(batch_start + self.batch_size, n_samples)
            batch = x[batch_start:batch_end]
            
            # Get predictions from all trees for this batch
            batch_predictions = self._predict_batch_parallel(batch)
            predictions_list.append(batch_predictions)
        
        # Combine all batch predictions
        all_predictions = torch.cat(predictions_list, dim=0)
        result = self._aggregate_predictions(all_predictions)
        
        # Cache if enabled
        if self._enable_cache:
            self._cached_predictions[cache_key] = result
        
        return result
    
    def _predict_batch_parallel(self, batch: torch.Tensor) -> torch.Tensor:
        """Predict a batch using all trees in parallel."""
        if self.n_jobs == 1:
            # Sequential prediction
            predictions = []
            for estimator in self.estimators_:
                pred = estimator.forward(batch)
                predictions.append(pred)
        else:
            # Parallel prediction using threads (good for GPU operations)
            with ThreadPoolExecutor(max_workers=min(self.n_jobs, len(self.estimators_))) as executor:
                predictions = list(executor.map(lambda est: est.forward(batch), self.estimators_))
        
        return torch.stack(predictions, dim=1)
    
    def _make_estimator(self, random_state: int):
        """Create a base estimator (to be overridden)."""
        raise NotImplementedError("Must be implemented by subclasses")
    
    def _aggregate_predictions(self, predictions: torch.Tensor) -> torch.Tensor:
        """Aggregate predictions from all trees (to be overridden)."""
        raise NotImplementedError("Must be implemented by subclasses")
    
    def enable_prediction_cache(self, enable: bool = True):
        """Enable or disable prediction caching."""
        self._enable_cache = enable
        if not enable:
            self._cached_predictions.clear()
    
    def __del__(self):
        """Cleanup when object is destroyed."""
        try:
            self._clear_memory_cache()
        except:
            pass


class RandomForestRegressor(RandomForestBase):
    """Optimized Random Forest Regressor with GPU acceleration and parallel processing."""
    
    def __init__(self, 
                 n_estimators: int = 100,
                 max_depth: Optional[int] = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 max_features: Optional[Union[int, float, str]] = "sqrt",
                 bootstrap: bool = True,
                 random_state: Optional[int] = None,
                 max_nodes: int = 1000,
                 n_jobs: int = -1,
                 batch_size: int = 1000,
                 memory_efficient: bool = True,
                 use_gpu_parallel: bool = True):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state,
            max_nodes=max_nodes,
            n_jobs=n_jobs,
            batch_size=batch_size,
            memory_efficient=memory_efficient,
            use_gpu_parallel=use_gpu_parallel
        )
    
    def _make_estimator(self, random_state: int) -> DecisionTreeRegressor:
        """Create a decision tree regressor."""
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=random_state,
            max_nodes=self.max_nodes
        )
    
    def _aggregate_predictions(self, predictions: torch.Tensor) -> torch.Tensor:
        """Average predictions from all trees (vectorized)."""
        return predictions.mean(dim=1)


class RandomForestClassifier(RandomForestBase):
    """Optimized Random Forest Classifier with GPU acceleration and parallel processing."""
    
    def __init__(self, 
                 n_estimators: int = 100,
                 max_depth: Optional[int] = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 max_features: Optional[Union[int, float, str]] = "sqrt",
                 bootstrap: bool = True,
                 criterion: str = "gini",
                 random_state: Optional[int] = None,
                 max_nodes: int = 1000,
                 n_jobs: int = -1,
                 batch_size: int = 1000,
                 memory_efficient: bool = True,
                 use_gpu_parallel: bool = True):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state,
            max_nodes=max_nodes,
            n_jobs=n_jobs,
            batch_size=batch_size,
            memory_efficient=memory_efficient,
            use_gpu_parallel=use_gpu_parallel
        )
        self.criterion = criterion
        self.classes_ = None
        self.n_classes_ = None
    
    def _make_estimator(self, random_state: int) -> DecisionTreeClassifier:
        """Create a decision tree classifier."""
        return DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            criterion=self.criterion,
            random_state=random_state,
            max_nodes=self.max_nodes
        )
    
    def _aggregate_predictions(self, predictions: torch.Tensor) -> torch.Tensor:
        """Optimized majority voting using vectorized operations."""
        predictions_int = predictions.long()
        batch_size = predictions.shape[0]
        
        # Use mode calculation for efficiency
        final_predictions, _ = torch.mode(predictions_int, dim=1)
        
        return final_predictions.float()
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            **kwargs) -> Dict[str, list]:
        """Fit the Random Forest classifier with memory management."""
        # Store class information
        X_tensor, y_tensor = self._validate_input(X, y)
        y_tensor = y_tensor.to(self.device)
        
        self.classes_ = torch.unique(y_tensor.flatten()).cpu().numpy()
        self.n_classes_ = len(self.classes_)
        
        result = super().fit(X, y, **kwargs)
        
        # Clear memory after fitting
        if self.memory_efficient:
            self._clear_memory_cache()
        
        return result
    
    def predict_proba(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Optimized probability prediction with batching."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X, _ = self._validate_input(X, check_fitted=True)
        X = X.to(self.device)
        
        n_samples = X.shape[0]
        all_probabilities = []
        
        # Process in batches
        for batch_start in range(0, n_samples, self.batch_size):
            batch_end = min(batch_start + self.batch_size, n_samples)
            batch = X[batch_start:batch_end]
            
            # Get predictions from all trees for this batch
            batch_predictions = self._predict_batch_parallel(batch)
            
            # Calculate probabilities for this batch
            batch_size_actual = batch_predictions.shape[0]
            probabilities = torch.zeros(batch_size_actual, self.n_classes_, device=self.device)
            
            for j, class_val in enumerate(self.classes_):
                counts = (batch_predictions == class_val).sum(dim=1).float()
                probabilities[:, j] = counts / self.n_estimators
            
            all_probabilities.append(probabilities.cpu())
            
            # Clear intermediate memory
            if self.memory_efficient:
                del batch_predictions
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        return torch.cat(all_probabilities, dim=0).numpy()
    
    def score(self, X: Union[torch.Tensor, np.ndarray], 
              y: Union[torch.Tensor, np.ndarray]) -> float:
        """Calculate accuracy with memory efficiency."""
        X, y = self._validate_input(X, y, check_fitted=True)
        X, y = X.to(self.device), y.to(self.device)
        
        with torch.no_grad():
            predictions = self.forward(X)
            y_flat = y.flatten()
            accuracy = (predictions == y_flat).float().mean()
        
        # Clear memory
        if self.memory_efficient:
            del predictions, y_flat
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return accuracy.item()


# Utility function for automatic memory management
def create_optimized_random_forest(task: str = "classification", 
                                  auto_optimize: bool = True,
                                  **kwargs) -> Union[RandomForestClassifier, RandomForestRegressor]:
    """
    Create an optimized Random Forest with automatic configuration.
    
    Args:
        task: 'classification' or 'regression'
        auto_optimize: Automatically optimize parameters based on system resources
        **kwargs: Additional parameters for the Random Forest
    
    Returns:
        Optimized Random Forest model
    """
    # Auto-optimize parameters based on system resources
    if auto_optimize:
        import psutil
        
        # Check available resources
        n_cpus = mp.cpu_count()
        available_memory_gb = psutil.virtual_memory().available / (1024**3)
        
        # Set optimal parameters
        if 'n_jobs' not in kwargs:
            kwargs['n_jobs'] = max(1, n_cpus - 1)  # Leave one CPU free
        
        if 'batch_size' not in kwargs:
            # Larger batches if more memory available
            if available_memory_gb > 16:
                kwargs['batch_size'] = 5000
            elif available_memory_gb > 8:
                kwargs['batch_size'] = 2000
            else:
                kwargs['batch_size'] = 1000
        
        if 'memory_efficient' not in kwargs:
            kwargs['memory_efficient'] = available_memory_gb < 8
        
        if torch.cuda.is_available():
            kwargs['use_gpu_parallel'] = True
    
    # Create model
    if task == "classification":
        return RandomForestClassifier(**kwargs)
    elif task == "regression":
        return RandomForestRegressor(**kwargs)
    else:
        raise ValueError(f"Unknown task: {task}. Use 'classification' or 'regression'.")