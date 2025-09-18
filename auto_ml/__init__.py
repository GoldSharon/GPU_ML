"""
Auto ML Package
Automated machine learning with GPU/CPU fallback and hyperparameter optimization.
"""

from .core import (
    AutoML,
    AutoMLConfig,
    ModelResult,
    HyperparameterOptimizer,
    train_classification_model,
    train_regression_model,
    auto_train_model
)

from .gpu_manager import (
    GPUMemoryManager,
    FallbackConfig,
    GPUMemoryInfo,
    gpu_manager,
    get_optimal_device,
    should_use_gpu,
    clear_gpu_cache,
    get_memory_stats
)

__version__ = "1.0.0"
__author__ = "Auto ML System"

__all__ = [
    # Core AutoML components
    'AutoML',
    'AutoMLConfig', 
    'ModelResult',
    'HyperparameterOptimizer',
    'train_classification_model',
    'train_regression_model',
    'auto_train_model',
    
    # GPU Manager components
    'GPUMemoryManager',
    'FallbackConfig',
    'GPUMemoryInfo',
    'gpu_manager',
    'get_optimal_device',
    'should_use_gpu',
    'clear_gpu_cache',
    'get_memory_stats'
]
