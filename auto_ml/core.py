"""
Auto ML Core System - FIXED VERSION
Provides automated machine learning with GPU/CPU fallback and hyperparameter optimization.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional, Any, Callable
import warnings
import time
import json
import pickle
from dataclasses import dataclass, asdict
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_squared_error, r2_score, mean_absolute_error
import optuna
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc

from ml_module.base_model import BaseModel
from ml_module.linear_regression import LinearRegression
from ml_module.logistic_regression import LogisticRegression
from ml_module.ridge_regression import RidgeRegression
from ml_module.lasso_regression import LassoRegression
from ml_module.decision_tree import DecisionTreeRegressor, DecisionTreeClassifier
from ml_module.random_forest import RandomForestRegressor, RandomForestClassifier
from ml_module.bagging import BaggingRegressor, BaggingClassifier
from ml_module.svm import SVMRegressor, SVMClassifier

from .gpu_manager import GPUMemoryManager, FallbackConfig, gpu_manager


@dataclass
class ModelResult:
    """Container for model training results."""
    model_name: str
    model_instance: BaseModel
    score: float
    training_time: float
    hyperparameters: Dict[str, Any]
    cross_val_scores: List[float]
    feature_importance: Optional[np.ndarray] = None
    device_used: str = "cpu"
    memory_usage: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = asdict(self)
        # Remove non-serializable model instance
        result.pop('model_instance', None)
        if self.feature_importance is not None:
            result['feature_importance'] = self.feature_importance.tolist()
        return result


@dataclass
class AutoMLConfig:
    """Configuration for AutoML system."""
    task_type: str = "auto"  # "classification", "regression", "auto"
    time_budget: float = 300.0  # seconds
    n_trials: int = 100
    cv_folds: int = 5
    test_size: float = 0.2
    random_state: int = 42
    gpu_memory_threshold: float = 0.85  # GPU memory usage threshold
    enable_dynamic_batching: bool = True
    min_batch_size: int = 32
    max_batch_size: int = 1024
    auto_cleanup: bool = True
    enable_memory_profiling: bool = True
    enable_feature_selection: bool = True
    enable_preprocessing: bool = True
    metric: Optional[str] = None  # Will be auto-selected based on task
    early_stopping: bool = True
    ensemble_models: bool = True
    verbose: bool = True


class HyperparameterOptimizer:
    """Handles hyperparameter optimization for different models."""
    
    @staticmethod
    def get_search_space(model_name: str, task_type: str) -> Dict[str, Any]:
        """Get hyperparameter search space for a model."""
        spaces = {
            "LinearRegression": {},
            
            "LogisticRegression": {
                "epochs": ("int", 50, 500),
                "lr": ("float", 1e-4, 1e-1, True),  # log scale
                "batch_size": ("categorical", [16, 32, 64, 128]),
            },
            
            "RidgeRegression": {
                "alpha": ("float", 1e-4, 1e2, True),  # log scale
                "solver": ("categorical", ["auto", "cholesky", "svd"]),
            },
            
            "LassoRegression": {
                "alpha": ("float", 1e-4, 1e2, True),
                "max_iter": ("int", 100, 2000),
            },
            
            "DecisionTreeRegressor": {
                "max_depth": ("int", 3, 20),
                "min_samples_split": ("int", 2, 20),
                "min_samples_leaf": ("int", 1, 10),
                "max_features": ("categorical", ["sqrt", "log2", None]),
            },
            
            "DecisionTreeClassifier": {
                "max_depth": ("int", 3, 20),
                "min_samples_split": ("int", 2, 20),
                "min_samples_leaf": ("int", 1, 10),
                "max_features": ("categorical", ["sqrt", "log2", None]),
                "criterion": ("categorical", ["gini", "entropy"]),
            },
            
            "RandomForestRegressor": {
                "n_estimators": ("int", 10, 200),
                "max_depth": ("int", 3, 20),
                "min_samples_split": ("int", 2, 20),
                "min_samples_leaf": ("int", 1, 10),
                "max_features": ("categorical", ["sqrt", "log2", None]),
            },
            
            "RandomForestClassifier": {
                "n_estimators": ("int", 10, 200),
                "max_depth": ("int", 3, 20),
                "min_samples_split": ("int", 2, 20),
                "min_samples_leaf": ("int", 1, 10),
                "max_features": ("categorical", ["sqrt", "log2", None]),
                "criterion": ("categorical", ["gini", "entropy"]),
            },
            
            "BaggingRegressor": {
                "n_estimators": ("int", 5, 50),
                "max_samples": ("float", 0.5, 1.0),
                "max_features": ("float", 0.5, 1.0),
                "epochs": ("int", 50, 200),
                "lr": ("float", 1e-4, 1e-1, True),
            },
            
            "BaggingClassifier": {
                "n_estimators": ("int", 5, 50),
                "max_samples": ("float", 0.5, 1.0),
                "max_features": ("float", 0.5, 1.0),
                "epochs": ("int", 50, 200),
                "lr": ("float", 1e-4, 1e-1, True),
            },
            
            "SVMRegressor": {
                "C": ("float", 1e-3, 1e3, True),
                "gamma": ("categorical", ["scale", "auto"]),
                "kernel": ("categorical", ["rbf", "linear", "poly"]),
                "epochs": ("int", 100, 1000),
            },
            
            "SVMClassifier": {
                "C": ("float", 1e-3, 1e3, True),
                "gamma": ("categorical", ["scale", "auto"]),
                "kernel": ("categorical", ["rbf", "linear", "poly"]),
                "epochs": ("int", 100, 1000),
            },
        }
        
        return spaces.get(model_name, {})
    
    @staticmethod
    def get_neural_network_params(model_name: str) -> Dict[str, Any]:
        """Get neural network specific parameters (epochs, lr, batch_size)."""
        neural_models = {
            "LogisticRegression": {
                "epochs": ("int", 50, 500),
                "lr": ("float", 1e-4, 1e-1, True),
                "batch_size": ("categorical", [16, 32, 64, 128]),
            },
            "BaggingRegressor": {
                "epochs": ("int", 50, 200),
                "lr": ("float", 1e-4, 1e-1, True),
            },
            "BaggingClassifier": {
                "epochs": ("int", 50, 200),
                "lr": ("float", 1e-4, 1e-1, True),
            },
            "SVMRegressor": {
                "epochs": ("int", 100, 1000),
            },
            "SVMClassifier": {
                "epochs": ("int", 100, 1000),
            },
        }
        return neural_models.get(model_name, {})
    
    @staticmethod
    def suggest_hyperparameters(trial: optuna.Trial, model_name: str, task_type: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Suggest hyperparameters for a trial. Returns (model_params, fit_params)."""
        search_space = HyperparameterOptimizer.get_search_space(model_name, task_type)
        neural_params = HyperparameterOptimizer.get_neural_network_params(model_name)
        
        model_params = {}
        fit_params = {}
        
        # Handle model construction parameters
        for param_name, param_config in search_space.items():
            param_type = param_config[0]
            
            # Skip neural network specific params for model construction
            if param_name in ["epochs", "lr", "batch_size"] and model_name in ["LogisticRegression", "BaggingRegressor", "BaggingClassifier", "SVMRegressor", "SVMClassifier"]:
                continue
                
            if param_type == "int":
                model_params[param_name] = trial.suggest_int(param_name, param_config[1], param_config[2])
            elif param_type == "float":
                if len(param_config) > 3 and param_config[3]:  # log scale
                    model_params[param_name] = trial.suggest_float(param_name, param_config[1], param_config[2], log=True)
                else:
                    model_params[param_name] = trial.suggest_float(param_name, param_config[1], param_config[2])
            elif param_type == "categorical":
                model_params[param_name] = trial.suggest_categorical(param_name, param_config[1])
        
        # Handle neural network training parameters (go to fit_params)
        for param_name, param_config in neural_params.items():
            param_type = param_config[0]
            
            if param_type == "int":
                fit_params[param_name] = trial.suggest_int(f"fit_{param_name}", param_config[1], param_config[2])
            elif param_type == "float":
                if len(param_config) > 3 and param_config[3]:  # log scale
                    fit_params[param_name] = trial.suggest_float(f"fit_{param_name}", param_config[1], param_config[2], log=True)
                else:
                    fit_params[param_name] = trial.suggest_float(f"fit_{param_name}", param_config[1], param_config[2])
            elif param_type == "categorical":
                fit_params[param_name] = trial.suggest_categorical(f"fit_{param_name}", param_config[1])
        
        return model_params, fit_params


class AutoML:
    """
    Automated Machine Learning system with GPU/CPU fallback and hyperparameter optimization.
    """
    
    def __init__(self, config: Optional[AutoMLConfig] = None):
        self.config = config or AutoMLConfig()
        self.results: List[ModelResult] = []
        self.best_model: Optional[ModelResult] = None
        self.scaler: Optional[StandardScaler] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_names: Optional[List[str]] = None
        self.task_type: Optional[str] = None
        
        fallback_config = FallbackConfig(
            gpu_memory_threshold=self.config.gpu_memory_threshold,
            enable_dynamic_batching=self.config.enable_dynamic_batching,
            min_batch_size=self.config.min_batch_size,
            max_batch_size=self.config.max_batch_size,
            auto_cleanup=self.config.auto_cleanup,
            enable_memory_profiling=self.config.enable_memory_profiling
        )
        self.gpu_manager = GPUMemoryManager(fallback_config)
        
        # Model registry
        self.regression_models = {
            "LinearRegression": LinearRegression,
            "RidgeRegression": RidgeRegression,
            "LassoRegression": LassoRegression,
            "DecisionTreeRegressor": DecisionTreeRegressor,
            "RandomForestRegressor": RandomForestRegressor,
            "BaggingRegressor": BaggingRegressor,
            "SVMRegressor": SVMRegressor,
        }
        
        self.classification_models = {
            "LogisticRegression": LogisticRegression,
            "DecisionTreeClassifier": DecisionTreeClassifier,
            "RandomForestClassifier": RandomForestClassifier,
            "BaggingClassifier": BaggingClassifier,
            "SVMClassifier": SVMClassifier,
        }

    def _get_model_registry(self):
        """Get the appropriate model registry based on task type."""
        if self.task_type == "classification":
            return self.classification_models
        elif self.task_type == "regression":
            return self.regression_models
        else:
            # Return both for auto detection
            combined = {}
            combined.update(self.regression_models)
            combined.update(self.classification_models)
            return combined

    def _detect_task_type(self, y: np.ndarray) -> str:
        """Automatically detect if task is classification or regression."""
        if self.config.task_type != "auto":
            return self.config.task_type
        
        # Check if target is continuous or discrete
        unique_values = np.unique(y)
        
        # If target has few unique values and they're integers, likely classification
        if len(unique_values) <= 20 and np.all(unique_values == unique_values.astype(int)):
            return "classification"
        else:
            return "regression"
    
    def _preprocess_data(self, X: Union[np.ndarray, pd.DataFrame], 
                        y: Union[np.ndarray, pd.Series], 
                        fit_preprocessors: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess features and target."""
        # Convert to numpy arrays
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        
        # Handle missing values
        if np.any(np.isnan(X)):
            X = np.nan_to_num(X, nan=np.nanmean(X, axis=0))
        
        # Scale features for neural network based models
        if self.config.enable_preprocessing:
            if fit_preprocessors:
                self.scaler = StandardScaler()
                X = self.scaler.fit_transform(X)
            elif self.scaler is not None:
                X = self.scaler.transform(X)
        
        # Encode labels for classification
        if self.task_type == "classification":
            if fit_preprocessors:
                self.label_encoder = LabelEncoder()
                y = self.label_encoder.fit_transform(y)
            elif self.label_encoder is not None:
                y = self.label_encoder.transform(y)
        
        return X.astype(np.float32), y.astype(np.float32)
    
    def _get_metric_function(self, task_type: str) -> Callable:
        """Get appropriate metric function."""
        if self.config.metric:
            metric_functions = {
                "accuracy": accuracy_score,
                "f1": f1_score,
                "precision": precision_score,
                "recall": recall_score,
                "mse": mean_squared_error,
                "mae": mean_absolute_error,
                "r2": r2_score,
            }
            return metric_functions.get(self.config.metric, accuracy_score)
        
        # Default metrics
        if task_type == "classification":
            return accuracy_score
        else:
            return r2_score
    
    def _safe_tensor_conversion(self, data: np.ndarray, device: torch.device) -> torch.Tensor:
        """Safely convert numpy array to tensor with proper device handling."""
        try:
            tensor = torch.from_numpy(data)
            if device.type == "cuda":
                tensor = tensor.to(device, non_blocking=True)
            else:
                tensor = tensor.to(device)
            return tensor
        except Exception as e:
            # Fallback to CPU if GPU conversion fails
            tensor = torch.from_numpy(data)
            return tensor.to("cpu")
    
    def _fix_tensor_dtype_for_loss(self, y_tensor: torch.Tensor, task_type: str) -> torch.Tensor:
        """Fix tensor dtype for loss computation to avoid CUDA errors."""
        if task_type == "classification":
            # For classification, labels should be LongTensor for cross-entropy loss
            return y_tensor.long()
        else:
            # For regression, keep as FloatTensor
            return y_tensor.float()
    
    def _evaluate_model(self, model_class, model_name: str, X: np.ndarray, y: np.ndarray, 
                       model_params: Dict[str, Any], fit_params: Dict[str, Any]) -> float:
        """Evaluate a model with given hyperparameters using cross-validation."""
        try:
            # Force CPU for Bagging models to avoid CUDA tensor dtype issues
            if "Bagging" in model_name:
                device = torch.device("cpu")
            else:
                device = self.gpu_manager.get_optimal_device()
            
            # Optimize batch size if present
            if "batch_size" in fit_params:
                fit_params["batch_size"] = self.gpu_manager.optimize_batch_size(
                    fit_params["batch_size"], 
                    model_size_mb=50.0  # Rough estimate
                )
            
            with self.gpu_manager.memory_monitor(f"Evaluating {model_name}"):
                # Cross-validation
                if self.task_type == "classification":
                    cv = StratifiedKFold(n_splits=self.config.cv_folds, shuffle=True, random_state=self.config.random_state)
                else:
                    cv = KFold(n_splits=self.config.cv_folds, shuffle=True, random_state=self.config.random_state)
                
                scores = []
                for train_idx, val_idx in cv.split(X, y):
                    X_train, X_val = X[train_idx], X[val_idx]
                    y_train, y_val = y[train_idx], y[val_idx]
                    
                    # Create model instance
                    model = model_class(**model_params)
                    
                    # Set device for model if supported
                    if hasattr(model, 'device'):
                        model.device = device
                    
                    # Convert to tensors with safe device handling
                    X_train_tensor = self._safe_tensor_conversion(X_train, device)
                    y_train_tensor = self._safe_tensor_conversion(y_train, device)
                    X_val_tensor = self._safe_tensor_conversion(X_val, device)
                    
                    # Fix tensor dtypes for loss computation
                    y_train_tensor = self._fix_tensor_dtype_for_loss(y_train_tensor, self.task_type)
                    
                    # Fit model with appropriate parameters
                    try:
                        model.fit(X_train_tensor, y_train_tensor, verbose=False, **fit_params)
                    except TypeError as e:
                        # Handle parameter issues - try with minimal parameters
                        if "unexpected keyword argument" in str(e):
                            minimal_fit_params = {}
                            for param in ["epochs", "lr", "batch_size"]:
                                if param in fit_params:
                                    try:
                                        import inspect
                                        sig = inspect.signature(model.fit)
                                        if param in sig.parameters:
                                            minimal_fit_params[param] = fit_params[param]
                                    except:
                                        pass
                            model.fit(X_train_tensor, y_train_tensor, verbose=False, **minimal_fit_params)
                        else:
                            raise e
                    except Exception as e:
                        # Handle other fitting errors
                        if "argument after ** must be a mapping" in str(e):
                            # Try fitting without extra parameters
                            model.fit(X_train_tensor, y_train_tensor, verbose=False)
                        else:
                            raise e
                    
                    # Predict and score
                    y_pred = model.predict(X_val_tensor)
                    
                    # Ensure predictions are on CPU for metric calculation
                    if isinstance(y_pred, torch.Tensor):
                        y_pred = y_pred.cpu().numpy()
                    
                    # Calculate score
                    metric_func = self._get_metric_function(self.task_type)
                    if self.task_type == "classification":
                        y_pred = np.round(y_pred).astype(int)
                        # Clip predictions to valid range
                        y_pred = np.clip(y_pred, 0, len(np.unique(y)) - 1)
                        score = metric_func(y_val, y_pred)
                    else:
                        score = metric_func(y_val, y_pred)
                    
                    scores.append(score)
                
                return np.mean(scores)
            
        except Exception as e:
            if self.config.verbose:
                print(f"Error evaluating {model_name}: {str(e)}")
            self.gpu_manager.clear_gpu_cache()
            return -np.inf if self.task_type == "regression" else 0.0
    
    def _optimize_model(self, model_class, model_name: str, X: np.ndarray, y: np.ndarray) -> ModelResult:
        """Optimize hyperparameters for a single model."""
        if self.config.verbose:
            print(f"Optimizing {model_name}...")
        
        start_time = time.time()
        
        def objective(trial):
            model_params, fit_params = HyperparameterOptimizer.suggest_hyperparameters(trial, model_name, self.task_type)
            return self._evaluate_model(model_class, model_name, X, y, model_params, fit_params)
        
        # Create study
        direction = "maximize" if self.task_type == "classification" or self.config.metric == "r2" else "minimize"
        study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=self.config.random_state))
        
        # Optimize
        n_trials_per_model = min(self.config.n_trials // len(self._get_model_registry()), 10)
        study.optimize(objective, n_trials=max(n_trials_per_model, 5), timeout=self.config.time_budget / len(self._get_model_registry()))
        
        # Get best hyperparameters
        best_model_params, best_fit_params = HyperparameterOptimizer.suggest_hyperparameters(study.best_trial, model_name, self.task_type)
        best_score = study.best_value
        
        # Train final model with best parameters
        try:
            # Force CPU for Bagging models to avoid CUDA tensor dtype issues
            if "Bagging" in model_name:
                device = torch.device("cpu")
                device_used = "cpu (forced for stability)"
            else:
                device = self.gpu_manager.get_optimal_device()
                device_used = str(device)
            
            # Optimize batch size if present
            if "batch_size" in best_fit_params:
                best_fit_params["batch_size"] = self.gpu_manager.optimize_batch_size(
                    best_fit_params["batch_size"], 
                    model_size_mb=100.0  # Larger estimate for final model
                )
            
            model = model_class(**best_model_params)
            if hasattr(model, 'device'):
                model.device = device
            
            with self.gpu_manager.memory_monitor(f"Final training {model_name}"):
                # Fit on full training data
                X_tensor = self._safe_tensor_conversion(X, device)
                y_tensor = self._safe_tensor_conversion(y, device)
                
                # Fix tensor dtypes for loss computation
                y_tensor = self._fix_tensor_dtype_for_loss(y_tensor, self.task_type)
                
                # Fit model with error handling
                try:
                    model.fit(X_tensor, y_tensor, verbose=False, **best_fit_params)
                except TypeError as e:
                    if "unexpected keyword argument" in str(e):
                        # Try with minimal parameters
                        minimal_fit_params = {}
                        for param in ["epochs", "lr", "batch_size"]:
                            if param in best_fit_params:
                                try:
                                    import inspect
                                    sig = inspect.signature(model.fit)
                                    if param in sig.parameters:
                                        minimal_fit_params[param] = best_fit_params[param]
                                except:
                                    pass
                        model.fit(X_tensor, y_tensor, verbose=False, **minimal_fit_params)
                    else:
                        raise e
                except Exception as e:
                    if "argument after ** must be a mapping" in str(e):
                        # Try fitting without extra parameters
                        model.fit(X_tensor, y_tensor, verbose=False)
                    else:
                        raise e
            
            # Get feature importance if available
            feature_importance = None
            if hasattr(model, 'feature_importances_'):
                feature_importance = model.feature_importances_
            elif hasattr(model, 'coef_'):
                feature_importance = np.abs(model.coef_)
            
            training_time = time.time() - start_time
            
            # Cross-validation scores for the best model
            cv_scores = []
            if self.task_type == "classification":
                cv = StratifiedKFold(n_splits=self.config.cv_folds, shuffle=True, random_state=self.config.random_state)
            else:
                cv = KFold(n_splits=self.config.cv_folds, shuffle=True, random_state=self.config.random_state)
            
            for train_idx, val_idx in cv.split(X, y):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                temp_model = model_class(**best_model_params)
                if hasattr(temp_model, 'device'):
                    temp_model.device = device
                
                X_train_tensor = self._safe_tensor_conversion(X_train, device)
                y_train_tensor = self._safe_tensor_conversion(y_train, device)
                X_val_tensor = self._safe_tensor_conversion(X_val, device)
                
                # Fix tensor dtypes
                y_train_tensor = self._fix_tensor_dtype_for_loss(y_train_tensor, self.task_type)
                
                try:
                    temp_model.fit(X_train_tensor, y_train_tensor, verbose=False, **best_fit_params)
                except (TypeError, Exception):
                    try:
                        temp_model.fit(X_train_tensor, y_train_tensor, verbose=False)
                    except:
                        continue  # Skip this fold if fitting fails
                
                y_pred = temp_model.predict(X_val_tensor)
                
                if isinstance(y_pred, torch.Tensor):
                    y_pred = y_pred.cpu().numpy()
                
                metric_func = self._get_metric_function(self.task_type)
                if self.task_type == "classification":
                    y_pred = np.round(y_pred).astype(int)
                    y_pred = np.clip(y_pred, 0, len(np.unique(y)) - 1)
                    score = metric_func(y_val, y_pred)
                else:
                    score = metric_func(y_val, y_pred)
                cv_scores.append(score)
            
            memory_stats = self.gpu_manager.get_memory_stats()
            
            return ModelResult(
                model_name=model_name,
                model_instance=model,
                score=best_score,
                training_time=training_time,
                hyperparameters={**best_model_params, **best_fit_params},
                cross_val_scores=cv_scores,
                feature_importance=feature_importance,
                device_used=device_used,
                memory_usage=memory_stats.get('gpu', {}).get('utilization', 0.0)
            )
            
        except Exception as e:
            if self.config.verbose:
                print(f"Error training final {model_name}: {str(e)}")
            self.gpu_manager.clear_gpu_cache()
            return None

    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: Union[np.ndarray, pd.Series]) -> 'AutoML':
        """
        Fit AutoML system to find the best model.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            self: Fitted AutoML instance
        """
        if self.config.verbose:
            print("Starting AutoML training...")
            memory_stats = self.gpu_manager.get_memory_stats()
            if memory_stats['cuda_available']:
                print(f"GPU available: {memory_stats['device_count']} device(s)")
                if 'gpu' in memory_stats:
                    print(f"GPU memory: {memory_stats['gpu']['free']:.1f}GB free / {memory_stats['gpu']['total']:.1f}GB total")
            else:
                print("Using CPU only")
        
        if self.config.enable_memory_profiling:
            self.gpu_manager.start_monitoring()
        
        try:
            # Detect task type
            y_array = y.values if isinstance(y, pd.Series) else y
            self.task_type = self._detect_task_type(y_array)
            
            if self.config.verbose:
                print(f"Detected task type: {self.task_type}")
            
            # Preprocess data
            X_processed, y_processed = self._preprocess_data(X, y, fit_preprocessors=True)
            
            if self.config.verbose:
                print(f"Data shape: {X_processed.shape}, Target shape: {y_processed.shape}")
            
            # Get model registry
            model_registry = self._get_model_registry()
            
            # Train models sequentially to avoid memory issues
            self.results = []
            
            for model_name, model_class in model_registry.items():
                try:
                    result = self._optimize_model(model_class, model_name, X_processed, y_processed)
                    if result is not None:
                        self.results.append(result)
                        if self.config.verbose:
                            print(f"Completed {model_name}: Score = {result.score:.4f}, Device = {result.device_used}")
                except Exception as e:
                    if self.config.verbose:
                        print(f"Failed to train {model_name}: {str(e)}")
                    # Clear memory and continue
                    self.gpu_manager.clear_gpu_cache()
                    gc.collect()
            
            # Select best model
            if self.results:
                self.best_model = max(self.results, key=lambda x: x.score)
                
                if self.config.verbose:
                    print(f"\nBest model: {self.best_model.model_name}")
                    print(f"Best score: {self.best_model.score:.4f}")
                    print(f"Training time: {self.best_model.training_time:.2f}s")
                    print(f"Device used: {self.best_model.device_used}")
                    print(f"Memory usage: {self.best_model.memory_usage:.1%}")
            else:
                raise RuntimeError("No models were successfully trained!")
        
        finally:
            if self.config.enable_memory_profiling:
                self.gpu_manager.stop_monitoring()
        
        return self
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Make predictions using the best model."""
        if self.best_model is None:
            raise ValueError("AutoML must be fitted before making predictions!")
        
        # Preprocess data
        X_processed, _ = self._preprocess_data(X, np.array([]), fit_preprocessors=False)
        
        # Convert to tensor with safe device handling
        device = torch.device("cpu")  # Use CPU for predictions to avoid device issues
        if hasattr(self.best_model.model_instance, 'device'):
            device = getattr(self.best_model.model_instance, 'device', torch.device("cpu"))
        
        X_tensor = self._safe_tensor_conversion(X_processed, device)
        
        # Make predictions
        predictions = self.best_model.model_instance.predict(X_tensor)
        
        # Ensure predictions are numpy array
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        
        # Decode labels for classification
        if self.task_type == "classification" and self.label_encoder is not None:
            predictions = np.round(predictions).astype(int)
            predictions = self.label_encoder.inverse_transform(predictions)
        
        return predictions
    
    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Predict class probabilities (classification only)."""
        if self.task_type != "classification":
            raise ValueError("predict_proba is only available for classification tasks!")
        
        if self.best_model is None:
            raise ValueError("AutoML must be fitted before making predictions!")
        
        # Preprocess data
        X_processed, _ = self._preprocess_data(X, np.array([]), fit_preprocessors=False)
        
        # Convert to tensor with safe device handling
        device = torch.device("cpu")
        if hasattr(self.best_model.model_instance, 'device'):
            device = getattr(self.best_model.model_instance, 'device', torch.device("cpu"))
        
        X_tensor = self._safe_tensor_conversion(X_processed, device)
        
        # Make probability predictions
        if hasattr(self.best_model.model_instance, 'predict_proba'):
            probabilities = self.best_model.model_instance.predict_proba(X_tensor)
        else:
            # Fallback to binary probabilities
            predictions = self.best_model.model_instance.predict(X_tensor)
            if isinstance(predictions, torch.Tensor):
                predictions = predictions.cpu().numpy()
            probabilities = np.column_stack([1 - predictions, predictions])
        
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
        
        return probabilities
    
    def get_leaderboard(self) -> pd.DataFrame:
        """Get leaderboard of all trained models."""
        if not self.results:
            return pd.DataFrame()
        
        data = []
        for result in sorted(self.results, key=lambda x: x.score, reverse=True):
            data.append({
                'Model': result.model_name,
                'Score': result.score,
                'CV_Mean': np.mean(result.cross_val_scores),
                'CV_Std': np.std(result.cross_val_scores),
                'Training_Time': result.training_time,
                'Device': result.device_used,
                'Memory_Usage': f"{result.memory_usage:.1%}",  # Format as percentage
                'Hyperparameters': str(result.hyperparameters)
            })
        
        return pd.DataFrame(data)
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get feature importance from the best model."""
        if self.best_model is None or self.best_model.feature_importance is None:
            return None
        
        feature_names = self.feature_names or [f"feature_{i}" for i in range(len(self.best_model.feature_importance))]
        
        return pd.DataFrame({
            'Feature': feature_names,
            'Importance': self.best_model.feature_importance
        }).sort_values('Importance', ascending=False)
    
    def save_model(self, filepath: str):
        """Save the best model and AutoML state."""
        if self.best_model is None:
            raise ValueError("No model to save!")
        
        save_data = {
            'best_model_name': self.best_model.model_name,
            'best_model_hyperparameters': self.best_model.hyperparameters,
            'task_type': self.task_type,
            'config': asdict(self.config),
            'feature_names': self.feature_names,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'results': [result.to_dict() for result in self.results]
        }
        
        # Save model weights
        self.best_model.model_instance.save_model(f"{filepath}_model.pth")
        
        # Save AutoML state
        with open(f"{filepath}_automl.pkl", 'wb') as f:
            pickle.dump(save_data, f)
        
        if self.config.verbose:
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a saved AutoML model."""
        # Load AutoML state
        with open(f"{filepath}_automl.pkl", 'rb') as f:
            save_data = pickle.load(f)
        
        # Restore state
        self.task_type = save_data['task_type']
        self.feature_names = save_data['feature_names']
        self.scaler = save_data['scaler']
        self.label_encoder = save_data['label_encoder']
        
        # Recreate best model
        model_registry = self._get_model_registry()
        model_class = model_registry[save_data['best_model_name']]
        model_instance = model_class(**save_data['best_model_hyperparameters'])
        model_instance.load_model(f"{filepath}_model.pth")
        
        # Create ModelResult
        self.best_model = ModelResult(
            model_name=save_data['best_model_name'],
            model_instance=model_instance,
            score=0.0,  # Will be loaded from results if available
            training_time=0.0,
            hyperparameters=save_data['best_model_hyperparameters'],
            cross_val_scores=[]
        )
        
        if self.config.verbose:
            print(f"Model loaded from {filepath}")
    
    def get_memory_report(self) -> Dict[str, Any]:
        """Get comprehensive memory usage report."""
        return self.gpu_manager.get_memory_stats()


# AI Agent Interface Functions
def train_classification_model(X_train: Union[np.ndarray, pd.DataFrame], 
                             y_train: Union[np.ndarray, pd.Series],
                             X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
                             y_test: Optional[Union[np.ndarray, pd.Series]] = None,
                             time_budget: float = 300.0,
                             config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    AI Agent interface for classification tasks.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features (optional)
        y_test: Test labels (optional)
        time_budget: Time budget in seconds
        config: Additional configuration
        
    Returns:
        Dictionary with model results and predictions
    """
    # Create config
    automl_config = AutoMLConfig(
        task_type="classification",
        time_budget=time_budget,
        verbose=True
    )
    
    if config:
        for key, value in config.items():
            if hasattr(automl_config, key):
                setattr(automl_config, key, value)
    
    # Train model
    automl = AutoML(automl_config)
    automl.fit(X_train, y_train)
    
    # Prepare results
    results = {
        'best_model_name': automl.best_model.model_name,
        'best_score': automl.best_model.score,
        'training_time': automl.best_model.training_time,
        'hyperparameters': automl.best_model.hyperparameters,
        'device_used': automl.best_model.device_used,
        'leaderboard': automl.get_leaderboard().to_dict('records'),
        'model_instance': automl.best_model.model_instance
    }
    
    # Add test predictions if test data provided
    if X_test is not None:
        test_predictions = automl.predict(X_test)
        test_probabilities = automl.predict_proba(X_test)
        results['test_predictions'] = test_predictions
        results['test_probabilities'] = test_probabilities
        
        if y_test is not None:
            test_accuracy = accuracy_score(y_test, test_predictions)
            results['test_accuracy'] = test_accuracy
    
    # Add feature importance
    feature_importance = automl.get_feature_importance()
    if feature_importance is not None:
        results['feature_importance'] = feature_importance.to_dict('records')
    
    return results


def train_regression_model(X_train: Union[np.ndarray, pd.DataFrame], 
                          y_train: Union[np.ndarray, pd.Series],
                          X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
                          y_test: Optional[Union[np.ndarray, pd.Series]] = None,
                          time_budget: float = 300.0,
                          config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    AI Agent interface for regression tasks.
    
    Args:
        X_train: Training features
        y_train: Training targets
        X_test: Test features (optional)
        y_test: Test targets (optional)
        time_budget: Time budget in seconds
        config: Additional configuration
        
    Returns:
        Dictionary with model results and predictions
    """
    # Create config
    automl_config = AutoMLConfig(
        task_type="regression",
        time_budget=time_budget,
        verbose=True
    )
    
    if config:
        for key, value in config.items():
            if hasattr(automl_config, key):
                setattr(automl_config, key, value)
    
    # Train model
    automl = AutoML(automl_config)
    automl.fit(X_train, y_train)
    
    # Prepare results
    results = {
        'best_model_name': automl.best_model.model_name,
        'best_score': automl.best_model.score,
        'training_time': automl.best_model.training_time,
        'hyperparameters': automl.best_model.hyperparameters,
        'device_used': automl.best_model.device_used,
        'leaderboard': automl.get_leaderboard().to_dict('records'),
        'model_instance': automl.best_model.model_instance
    }
    
    # Add test predictions if test data provided
    if X_test is not None:
        test_predictions = automl.predict(X_test)
        results['test_predictions'] = test_predictions
        
        if y_test is not None:
            test_r2 = r2_score(y_test, test_predictions)
            test_mse = mean_squared_error(y_test, test_predictions)
            test_mae = mean_absolute_error(y_test, test_predictions)
            results['test_r2'] = test_r2
            results['test_mse'] = test_mse
            results['test_mae'] = test_mae
    
    # Add feature importance
    feature_importance = automl.get_feature_importance()
    if feature_importance is not None:
        results['feature_importance'] = feature_importance.to_dict('records')
    
    return results


def auto_train_model(X_train: Union[np.ndarray, pd.DataFrame], 
                    y_train: Union[np.ndarray, pd.Series],
                    X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
                    y_test: Optional[Union[np.ndarray, pd.Series]] = None,
                    time_budget: float = 300.0,
                    config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    AI Agent interface for automatic task detection and model training.
    
    Args:
        X_train: Training features
        y_train: Training targets
        X_test: Test features (optional)
        y_test: Test targets (optional)
        time_budget: Time budget in seconds
        config: Additional configuration
        
    Returns:
        Dictionary with model results and predictions
    """
    # Create config
    automl_config = AutoMLConfig(
        task_type="auto",
        time_budget=time_budget,
        verbose=True
    )
    
    if config:
        for key, value in config.items():
            if hasattr(automl_config, key):
                setattr(automl_config, key, value)
    
    # Train model
    automl = AutoML(automl_config)
    automl.fit(X_train, y_train)
    
    # Prepare results
    results = {
        'task_type': automl.task_type,
        'best_model_name': automl.best_model.model_name,
        'best_score': automl.best_model.score,
        'training_time': automl.best_model.training_time,
        'hyperparameters': automl.best_model.hyperparameters,
        'device_used': automl.best_model.device_used,
        'leaderboard': automl.get_leaderboard().to_dict('records'),
        'model_instance': automl.best_model.model_instance
    }
    
    # Add test predictions if test data provided
    if X_test is not None:
        test_predictions = automl.predict(X_test)
        results['test_predictions'] = test_predictions
        
        if automl.task_type == "classification":
            test_probabilities = automl.predict_proba(X_test)
            results['test_probabilities'] = test_probabilities
            
            if y_test is not None:
                test_accuracy = accuracy_score(y_test, test_predictions)
                results['test_accuracy'] = test_accuracy
        else:
            if y_test is not None:
                test_r2 = r2_score(y_test, test_predictions)
                test_mse = mean_squared_error(y_test, test_predictions)
                test_mae = mean_absolute_error(y_test, test_predictions)
                results['test_r2'] = test_r2
                results['test_mse'] = test_mse
                results['test_mae'] = test_mae
    
    # Add feature importance
    feature_importance = automl.get_feature_importance()
    if feature_importance is not None:
        results['feature_importance'] = feature_importance.to_dict('records')
    
    return results