import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union, Dict, Any, List, Tuple
from abc import abstractmethod
import warnings
from .base_model import BaseModel

class GPUNode:
    """A GPU-compatible node in the decision tree."""
    def __init__(self, device: torch.device):
        self.device = device
        self.feature_idx = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.n_samples = 0
        self.impurity = 0.0
        self.is_leaf = False
        
        # Store as tensors for GPU compatibility
        self.threshold_tensor = None
        self.value_tensor = None


class GPUDecisionTreeModule(nn.Module):
    """Neural network module for GPU-accelerated decision tree inference."""
    
    def __init__(self, max_nodes: int = 1000, device: torch.device = None):
        super().__init__()
        self.max_nodes = max_nodes
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Pre-allocate tensors for tree structure (for GPU efficiency)
        self.register_buffer('feature_indices', torch.zeros(max_nodes, dtype=torch.long))
        self.register_buffer('thresholds', torch.zeros(max_nodes))
        self.register_buffer('values', torch.zeros(max_nodes))
        self.register_buffer('left_children', torch.zeros(max_nodes, dtype=torch.long))
        self.register_buffer('right_children', torch.zeros(max_nodes, dtype=torch.long))
        self.register_buffer('is_leaf_mask', torch.zeros(max_nodes, dtype=torch.bool))
        
        self.n_nodes = 0
        
    def add_node(self, feature_idx: Optional[int], threshold: Optional[float], 
                value: float, is_leaf: bool, left_child: Optional[int] = None, 
                right_child: Optional[int] = None) -> int:
        """Add a node to the GPU tree structure."""
        if self.n_nodes >= self.max_nodes:
            raise ValueError(f"Maximum number of nodes ({self.max_nodes}) exceeded")
        
        node_idx = self.n_nodes
        
        if is_leaf:
            self.is_leaf_mask[node_idx] = True
            self.values[node_idx] = value
        else:
            self.feature_indices[node_idx] = feature_idx
            self.thresholds[node_idx] = threshold
            if left_child is not None:
                self.left_children[node_idx] = left_child
            if right_child is not None:
                self.right_children[node_idx] = right_child
        
        self.n_nodes += 1
        return node_idx
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """GPU-accelerated tree traversal for batch prediction."""
        batch_size = x.shape[0]
        
        # Start at root node (index 0) for all samples
        current_nodes = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        predictions = torch.zeros(batch_size, device=self.device)
        active_mask = torch.ones(batch_size, dtype=torch.bool, device=self.device)
        
        max_iterations = 50  # Prevent infinite loops
        iteration = 0
        
        while active_mask.any() and iteration < max_iterations:
            # Get current node information for active samples
            active_indices = torch.where(active_mask)[0]
            current_node_indices = current_nodes[active_indices]
            
            # Check if current nodes are leaves
            is_leaf = self.is_leaf_mask[current_node_indices]
            
            # Update predictions for leaf nodes
            leaf_mask = is_leaf
            if leaf_mask.any():
                leaf_indices = active_indices[leaf_mask]
                leaf_node_indices = current_node_indices[leaf_mask]
                predictions[leaf_indices] = self.values[leaf_node_indices]
                active_mask[leaf_indices] = False
            
            # Process non-leaf nodes
            non_leaf_mask = ~is_leaf
            if non_leaf_mask.any():
                non_leaf_indices = active_indices[non_leaf_mask]
                non_leaf_node_indices = current_node_indices[non_leaf_mask]
                
                # Get feature values and thresholds
                feature_indices = self.feature_indices[non_leaf_node_indices]
                thresholds = self.thresholds[non_leaf_node_indices]
                
                # Gather feature values
                batch_indices = non_leaf_indices.unsqueeze(1)
                feature_indices = feature_indices.unsqueeze(1)
                feature_values = torch.gather(x[non_leaf_indices], 1, feature_indices).squeeze(1)
                
                # Decide left or right child
                go_left = feature_values <= thresholds
                
                # Update current nodes
                left_children = self.left_children[non_leaf_node_indices]
                right_children = self.right_children[non_leaf_node_indices]
                
                new_nodes = torch.where(go_left, left_children, right_children)
                current_nodes[non_leaf_indices] = new_nodes
            
            iteration += 1
        
        return predictions


class BaseGPUDecisionTree(BaseModel):
    """GPU-accelerated base class for Decision Tree models."""
    
    def __init__(self, max_depth: Optional[int] = None, 
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 min_impurity_decrease: float = 0.0,
                 max_features: Optional[Union[int, float, str]] = None,
                 random_state: Optional[int] = None,
                 max_nodes: int = 1000):
        super().__init__(random_state=random_state)
        
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.max_nodes = max_nodes
        
        self.tree_module = GPUDecisionTreeModule(max_nodes, self.device)
        self.tree_ = None  # Keep original tree structure for feature importance calculation
        self.feature_importances_ = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """GPU-accelerated forward pass."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions.")
        
        return self.tree_module(x)
    
    def _get_max_features(self, n_features: int) -> int:
        """Calculate the maximum number of features to consider."""
        if self.max_features is None:
            return n_features
        elif isinstance(self.max_features, str):
            if self.max_features == "sqrt":
                return max(1, int(np.sqrt(n_features)))
            elif self.max_features == "log2":
                return max(1, int(np.log2(n_features)))
            else:
                raise ValueError(f"Unknown max_features value: {self.max_features}")
        elif isinstance(self.max_features, float):
            return max(1, int(self.max_features * n_features))
        else:
            return min(self.max_features, n_features)
    
    def _calculate_impurity_gpu(self, y: torch.Tensor) -> torch.Tensor:
        """GPU-accelerated impurity calculation."""
        if len(y) == 0:
            return torch.tensor(0.0, device=self.device)
        return self._impurity_criterion(y)
    
    @abstractmethod
    def _impurity_criterion(self, y: torch.Tensor) -> torch.Tensor:
        """GPU-accelerated impurity criterion (implemented by subclasses)."""
        pass
    
    @abstractmethod
    def _leaf_value_gpu(self, y: torch.Tensor) -> torch.Tensor:
        """Calculate leaf value on GPU."""
        pass
    
    def _find_best_split_gpu(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[Optional[int], Optional[float], float]:
        """GPU-accelerated best split finding."""
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None, 0.0
        
        current_impurity = self._calculate_impurity_gpu(y)
        best_gain = torch.tensor(0.0, device=self.device)
        best_feature = None
        best_threshold = None
        
        # Get features to consider
        max_features = self._get_max_features(n_features)
        if max_features < n_features:
            feature_indices = torch.randperm(n_features, device=self.device)[:max_features]
        else:
            feature_indices = torch.arange(n_features, device=self.device)
        
        for feature_idx in feature_indices:
            # Get unique thresholds for this feature
            feature_values = X[:, feature_idx]
            unique_values = torch.unique(feature_values, sorted=True)
            
            # Use midpoints between unique values as potential thresholds
            if len(unique_values) > 1:
                thresholds = (unique_values[:-1] + unique_values[1:]) / 2
            else:
                continue
            
            for threshold in thresholds:
                # Split the data
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                
                n_left = left_mask.sum()
                n_right = right_mask.sum()
                
                # Check minimum samples per leaf
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                
                # Calculate weighted impurity after split
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                left_impurity = self._calculate_impurity_gpu(y_left)
                right_impurity = self._calculate_impurity_gpu(y_right)
                
                weighted_impurity = (n_left.float() / n_samples) * left_impurity + \
                                  (n_right.float() / n_samples) * right_impurity
                
                # Calculate information gain
                gain = current_impurity - weighted_impurity
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx.item()
                    best_threshold = threshold.item()
        
        return best_feature, best_threshold, best_gain.item()
    
    def _build_tree_gpu(self, X: torch.Tensor, y: torch.Tensor, depth: int = 0) -> GPUNode:
        """Build tree using GPU operations."""
        node = GPUNode(self.device)
        node.n_samples = len(y)
        node.impurity = self._calculate_impurity_gpu(y).item()
        
        # Check stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           len(y) < self.min_samples_split or \
           node.impurity == 0.0:
            node.is_leaf = True
            node.value = self._leaf_value_gpu(y).item()
            node.value_tensor = torch.tensor(node.value, device=self.device)
            return node
        
        # Find best split
        feature_idx, threshold, gain = self._find_best_split_gpu(X, y)
        
        if feature_idx is None or gain < self.min_impurity_decrease:
            node.is_leaf = True
            node.value = self._leaf_value_gpu(y).item()
            node.value_tensor = torch.tensor(node.value, device=self.device)
            return node
        
        # Create split
        node.feature_idx = feature_idx
        node.threshold = threshold
        node.threshold_tensor = torch.tensor(threshold, device=self.device)
        
        # Split data
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask
        
        X_left, y_left = X[left_mask], y[left_mask]
        X_right, y_right = X[right_mask], y[right_mask]
        
        # Recursively build child nodes
        node.left = self._build_tree_gpu(X_left, y_left, depth + 1)
        node.right = self._build_tree_gpu(X_right, y_right, depth + 1)
        
        return node
    
    def _convert_tree_to_module(self, node: GPUNode, node_id: int = 0) -> int:
        """Convert tree structure to GPU module format."""
        if node.is_leaf:
            self.tree_module.add_node(
                feature_idx=None, 
                threshold=None, 
                value=node.value,
                is_leaf=True
            )
            return node_id
        
        # Add current node (will be updated with children indices)
        current_node_idx = self.tree_module.add_node(
            feature_idx=node.feature_idx,
            threshold=node.threshold,
            value=0.0,
            is_leaf=False
        )
        
        # Add children
        left_idx = self._convert_tree_to_module(node.left, self.tree_module.n_nodes)
        right_idx = self._convert_tree_to_module(node.right, self.tree_module.n_nodes)
        
        # Update current node with children indices
        self.tree_module.left_children[current_node_idx] = left_idx
        self.tree_module.right_children[current_node_idx] = right_idx
        
        return current_node_idx
    
    def _calculate_feature_importances(self, X: torch.Tensor, y: torch.Tensor):
        """Calculate feature importances."""
        importances = torch.zeros(X.shape[1], device=self.device)
        
        def _accumulate_importance(node: GPUNode, n_samples: int):
            if node.is_leaf:
                return
            
            # Calculate importance for this split
            importance = (node.n_samples / n_samples) * node.impurity
            
            if node.left:
                importance -= (node.left.n_samples / n_samples) * node.left.impurity
            if node.right:
                importance -= (node.right.n_samples / n_samples) * node.right.impurity
            
            importances[node.feature_idx] += importance
            
            # Recursively calculate for children
            if node.left:
                _accumulate_importance(node.left, n_samples)
            if node.right:
                _accumulate_importance(node.right, n_samples)
        
        if self.tree_ is not None:
            _accumulate_importance(self.tree_, len(y))
            
            # Normalize
            if importances.sum() > 0:
                importances = importances / importances.sum()
        
        return importances.cpu().numpy()
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            **kwargs) -> Dict[str, list]:
        """Fit the GPU decision tree."""
        # Validate inputs and move to GPU
        X, y = self._validate_input(X, y)
        X, y = X.to(self.device), y.to(self.device)
        
        # Store feature information
        self.n_features_ = X.shape[1]
        
        # Flatten y for decision trees
        y = y.flatten()
        
        # Build the tree using GPU operations
        self.tree_ = self._build_tree_gpu(X, y)
        
        # Convert tree to GPU module format
        self.tree_module = GPUDecisionTreeModule(self.max_nodes, self.device)
        self.tree_module.to(self.device)
        self._convert_tree_to_module(self.tree_)
        
        # Calculate feature importances
        self.feature_importances_ = self._calculate_feature_importances(X, y)
        
        self.is_fitted = True
        return {'train_loss': [0.0]}


class DecisionTreeRegressor(BaseGPUDecisionTree):
    """GPU-accelerated Decision Tree Regressor."""
    
    def __init__(self, max_depth: Optional[int] = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 min_impurity_decrease: float = 0.0,
                 max_features: Optional[Union[int, float, str]] = None,
                 random_state: Optional[int] = None,
                 max_nodes: int = 1000):
        super().__init__(max_depth=max_depth,
                        min_samples_split=min_samples_split,
                        min_samples_leaf=min_samples_leaf,
                        min_impurity_decrease=min_impurity_decrease,
                        max_features=max_features,
                        random_state=random_state,
                        max_nodes=max_nodes)
    
    def _impurity_criterion(self, y: torch.Tensor) -> torch.Tensor:
        """Calculate MSE (variance) for regression on GPU."""
        if len(y) == 0:
            return torch.tensor(0.0, device=self.device)
        return torch.var(y, unbiased=False)
    
    def _leaf_value_gpu(self, y: torch.Tensor) -> torch.Tensor:
        """Return the mean value for regression on GPU."""
        return torch.mean(y)


class DecisionTreeClassifier(BaseGPUDecisionTree):
    """GPU-accelerated Decision Tree Classifier."""
    
    def __init__(self, max_depth: Optional[int] = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 min_impurity_decrease: float = 0.0,
                 max_features: Optional[Union[int, float, str]] = None,
                 criterion: str = "gini",
                 random_state: Optional[int] = None,
                 max_nodes: int = 1000):
        super().__init__(max_depth=max_depth,
                        min_samples_split=min_samples_split,
                        min_samples_leaf=min_samples_leaf,
                        min_impurity_decrease=min_impurity_decrease,
                        max_features=max_features,
                        random_state=random_state,
                        max_nodes=max_nodes)
        
        if criterion not in ["gini", "entropy"]:
            raise ValueError("Criterion must be 'gini' or 'entropy'")
        self.criterion = criterion
        
        self.classes_ = None
        self.n_classes_ = None
    
    def _impurity_criterion(self, y: torch.Tensor) -> torch.Tensor:
        """Calculate Gini impurity or entropy on GPU."""
        if len(y) == 0:
            return torch.tensor(0.0, device=self.device)
        
        # Get unique values and counts
        unique_values, counts = torch.unique(y, return_counts=True)
        probabilities = counts.float() / len(y)
        
        if self.criterion == "gini":
            return 1.0 - torch.sum(probabilities ** 2)
        else:  # entropy
            # Avoid log(0) by adding small epsilon
            probabilities = torch.clamp(probabilities, min=1e-10)
            return -torch.sum(probabilities * torch.log2(probabilities))
    
    def _leaf_value_gpu(self, y: torch.Tensor) -> torch.Tensor:
        """Return the most frequent class on GPU."""
        unique_values, counts = torch.unique(y, return_counts=True)
        max_count_idx = torch.argmax(counts)
        return unique_values[max_count_idx].float()
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            **kwargs) -> Dict[str, list]:
        """Fit the GPU decision tree classifier."""
        # Store class information
        X_tensor, y_tensor = self._validate_input(X, y)
        y_tensor = y_tensor.to(self.device)
        
        self.classes_ = torch.unique(y_tensor.flatten()).cpu().numpy()
        self.n_classes_ = len(self.classes_)
        
        return super().fit(X, y, **kwargs)
    
    def predict_proba(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Predict class probabilities using GPU."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions.")
        
        X, _ = self._validate_input(X, check_fitted=True)
        X = X.to(self.device)
        
        # Get predictions
        predictions = self.forward(X).cpu().numpy()
        
        # Convert to one-hot encoded probabilities
        probabilities = np.zeros((len(predictions), self.n_classes_))
        for i, pred in enumerate(predictions):
            class_idx = np.where(self.classes_ == pred)[0][0]
            probabilities[i, class_idx] = 1.0
        
        return probabilities
    
    def score(self, X: Union[torch.Tensor, np.ndarray], 
              y: Union[torch.Tensor, np.ndarray]) -> float:
        """Calculate accuracy for classification using GPU."""
        X, y = self._validate_input(X, y, check_fitted=True)
        X, y = X.to(self.device), y.to(self.device)
        
        with torch.no_grad():
            predictions = self.forward(X)
            y_flat = y.flatten()
            accuracy = (predictions == y_flat).float().mean()
        
        return accuracy.item()
