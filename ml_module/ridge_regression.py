import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union, Dict, Any
from .base_model import BaseModel


class RidgeRegression(BaseModel):
    """
    Ridge Regression (L2 regularized linear regression) using PyTorch.
    
    Ridge regression adds L2 penalty to the ordinary least squares objective:
    Loss = MSE + alpha * ||w||₂²
    
    Features:
    - L2 regularization to prevent overfitting
    - Closed-form solution available
    - GPU acceleration support
    - Multiple solver options
    """
    
    def __init__(self, 
                 alpha: float = 1.0,
                 fit_intercept: bool = True,
                 solver: str = "auto",
                 random_state: Optional[int] = None):
        """
        Initialize Ridge Regression model.
        
        Args:
            alpha: Regularization strength (must be positive)
            fit_intercept: Whether to fit an intercept term
            solver: Solver to use ('auto', 'cholesky', 'svd', 'sgd')
            random_state: Random seed for reproducibility
        """
        super().__init__(random_state=random_state)
        
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
            
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver.lower()
        
        # Model parameters
        self.weights = None
        self.bias = None
        self.coef_ = None
        self.intercept_ = None
        
        # Validation
        valid_solvers = ['auto', 'cholesky', 'svd', 'sgd']
        if self.solver not in valid_solvers:
            raise ValueError(f"solver must be one of {valid_solvers}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: y = Xw + b"""
        if self.weights is None:
            raise ValueError("Model must be fitted before making predictions")
        return x @ self.weights + (self.bias if self.bias is not None else 0)
    
    def _solve_cholesky(self, X: torch.Tensor, y: torch.Tensor) -> tuple:
        """Solve using Cholesky decomposition."""
        n_samples, n_features = X.shape
        
        if self.fit_intercept:
            # Add bias column
            ones = torch.ones(n_samples, 1, device=self.device)
            X_extended = torch.cat([ones, X], dim=1)
            
            # Ridge regression normal equation: (X^T X + alpha * I) theta = X^T y
            XtX = X_extended.T @ X_extended
            # Add regularization (don't regularize bias term)
            reg_matrix = torch.eye(n_features + 1, device=self.device) * self.alpha
            reg_matrix[0, 0] = 0  # Don't regularize bias
            XtX += reg_matrix
            
            Xty = X_extended.T @ y
            theta = torch.linalg.solve(XtX, Xty)
            
            bias = theta[0].reshape(1, -1)
            weights = theta[1:].reshape(n_features, -1)
        else:
            # No intercept
            XtX = X.T @ X + self.alpha * torch.eye(n_features, device=self.device)
            Xty = X.T @ y
            weights = torch.linalg.solve(XtX, Xty).reshape(n_features, -1)
            bias = None
        
        return weights, bias
    
    def _solve_svd(self, X: torch.Tensor, y: torch.Tensor) -> tuple:
        """Solve using SVD decomposition."""
        n_samples, n_features = X.shape
        
        if self.fit_intercept:
            # Center the data
            X_mean = torch.mean(X, dim=0, keepdim=True)
            y_mean = torch.mean(y)
            X_centered = X - X_mean
            y_centered = y - y_mean
        else:
            X_centered = X
            y_centered = y
            y_mean = 0.0
        
        # SVD: X = U S V^T
        U, S, Vt = torch.linalg.svd(X_centered, full_matrices=False)
        
        # Ridge solution: w = V (S^2 + alpha I)^(-1) S U^T y
        S_reg = S**2 + self.alpha
        weights = Vt.T @ torch.diag(S / S_reg) @ U.T @ y_centered
        weights = weights.reshape(n_features, -1)
        
        if self.fit_intercept:
            bias = torch.tensor([[y_mean]], device=self.device)
        else:
            bias = None
        
        return weights, bias
    
    def _solve_sgd(self, X: torch.Tensor, y: torch.Tensor, 
                   epochs: int = 1000, lr: float = 0.01) -> tuple:
        """Solve using stochastic gradient descent."""
        n_samples, n_features = X.shape
        
        # Initialize parameters
        weights = torch.randn(n_features, 1, device=self.device, requires_grad=True) * 0.01
        if self.fit_intercept:
            bias = torch.zeros(1, 1, device=self.device, requires_grad=True)
        else:
            bias = None
        
        # Optimizer
        params = [weights] + ([bias] if bias is not None else [])
        optimizer = torch.optim.Adam(params, lr=lr)
        
        # Training loop
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            # Forward pass
            if bias is not None:
                predictions = X @ weights + bias
            else:
                predictions = X @ weights
            
            # Ridge loss: MSE + L2 regularization
            mse_loss = torch.mean((predictions.squeeze() - y) ** 2)
            l2_reg = self.alpha * torch.sum(weights ** 2)
            loss = mse_loss + l2_reg
            
            # Backward pass
            loss.backward()
            optimizer.step()
        
        return weights.detach(), bias.detach() if bias is not None else None
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            epochs: int = 1000,
            lr: float = 0.01,
            **kwargs) -> Dict[str, list]:
        """
        Fit the Ridge regression model.
        
        Args:
            X: Feature matrix
            y: Target vector
            epochs: Number of epochs (for SGD solver)
            lr: Learning rate (for SGD solver)
            **kwargs: Additional arguments
            
        Returns:
            Training history dictionary
        """
        # Validate inputs
        X, y = self._validate_input(X, y)
        
        # Store feature information
        self.n_features_ = X.shape[1]
        
        # Move to device
        X, y = X.to(self.device), y.to(self.device)
        
        # Ensure y is 1D
        if y.dim() > 1:
            y = y.squeeze()
        
        # Choose solver
        solver = self.solver
        if solver == "auto":
            # Choose based on problem size and alpha
            n_samples, n_features = X.shape
            if n_samples > n_features and self.alpha > 0:
                solver = "cholesky"
            else:
                solver = "svd"
        
        # Solve
        if solver == "cholesky":
            self.weights, self.bias = self._solve_cholesky(X, y)
        elif solver == "svd":
            self.weights, self.bias = self._solve_svd(X, y)
        elif solver == "sgd":
            self.weights, self.bias = self._solve_sgd(X, y, epochs, lr)
        else:
            raise ValueError(f"Unknown solver: {solver}")
        
        # Store coefficients for sklearn compatibility
        self.coef_ = self.weights.detach().cpu().numpy().flatten()
        self.intercept_ = self.bias.detach().cpu().item() if self.bias is not None else 0.0
        
        self.is_fitted = True
        return {'train_loss': [0.0]}
    
    def predict(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Make predictions using the fitted model."""
        X, _ = self._validate_input(X, check_fitted=True)
        X = X.to(self.device)
        
        with torch.no_grad():
            predictions = self.forward(X)
        
        return predictions.cpu().numpy().flatten()
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        params = super().get_params()
        params.update({
            'alpha': self.alpha,
            'fit_intercept': self.fit_intercept,
            'solver': self.solver,
            'coef_': self.coef_,
            'intercept_': self.intercept_
        })
        return params
    
    def __repr__(self):
        return (f"RidgeRegression(alpha={self.alpha}, fit_intercept={self.fit_intercept}, "
                f"solver='{self.solver}')")


# Utility function for quick Ridge regression
def ridge_regression(X: Union[torch.Tensor, np.ndarray], 
                    y: Union[torch.Tensor, np.ndarray],
                    alpha: float = 1.0,
                    **kwargs) -> RidgeRegression:
    """
    Quick utility function for Ridge regression.
    
    Args:
        X: Feature matrix
        y: Target vector
        alpha: Regularization strength
        **kwargs: Additional arguments for RidgeRegression
        
    Returns:
        Fitted RidgeRegression model
    """
    model = RidgeRegression(alpha=alpha, **kwargs)
    model.fit(X, y, verbose=False)
    return model
