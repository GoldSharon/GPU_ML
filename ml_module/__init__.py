""" 
GPU-accelerated Machine Learning Models Module 
 
This module provides PyTorch-based implementations of common machine learning algorithms 
optimized for GPU acceleration with a consistent scikit-learn-like interface. 
""" 
 
from .base_model import BaseModel 
from .linear_regression import LinearRegression 
from .decision_tree import DecisionTreeRegressor, DecisionTreeClassifier 
from .lasso_regression import LassoRegression 
from .ridge_regression import RidgeRegression
from .logistic_regression import LogisticRegression
from .bagging import BaggingClassifier, BaggingRegressor 
from .random_forest import RandomForestClassifier, RandomForestRegressor   
from .svm import SVMRegressor, SVMClassifier
 
# Version info 
__version__ = "1.0.0" 
__author__ = "ML Module Team" 
 
# Define what gets imported with "from ml_module import *" 
__all__ = [ 
    'BaseModel', 
    'LinearRegression', 
    'LogisticRegression', 
    'RidgeRegression',  
    'LassoRegression', 
    'DecisionTreeRegressor', 
    'DecisionTreeClassifier', 
    'RandomForestClassifier', 
    'RandomForestRegressor',   
    'BaggingClassifier', 
    'BaggingRegressor', 
    'SVMRegressor',
    'SVMClassifier',       
] 
 
# Model categories for easy access 
REGRESSION_MODELS = [ 
    'LinearRegression', 
    'RidgeRegression', 
    'LassoRegression', 
    'DecisionTreeRegressor',  
    'RandomForestRegressor',
    'BaggingRegressor',
    'SVMRegressor'
] 
 
CLASSIFICATION_MODELS = [ 
    'LogisticRegression', 
    'DecisionTreeClassifier', 
    'RandomForestClassifier', 
    'BaggingClassifier', 
    'SVMClassifier'
] 
 
ENSEMBLE_MODELS = [ 
    'RandomForestClassifier', 
    'RandomForestRegressor',    
    'BaggingClassifier', 
    'BaggingRegressor', 
] 
 
# Convenience function to check GPU availability 
def gpu_available(): 
    """Check if CUDA GPU is available.""" 
    import torch 
    return torch.cuda.is_available() 
 
def get_device_info(): 
    """Get information about available devices.""" 
    import torch 
    if torch.cuda.is_available(): 
        return { 
            'gpu_available': True, 
            'gpu_count': torch.cuda.device_count(), 
            'gpu_name': torch.cuda.get_device_name(0), 
            'current_device': torch.cuda.current_device() 
        } 
    else: 
        return { 
            'gpu_available': False, 
            'gpu_count': 0, 
            'gpu_name': None, 
            'current_device': 'cpu' 
        }

