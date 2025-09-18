import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union, Dict, Any
from .base_model import BaseModel


class LinearRegression(BaseModel):
    """
    Linear Regression using closed-form solution (Normal Equation).
    GPU-accelerated with automatic fallback to CPU if needed.
    """
    
    def __init__(self, fit_intercept: bool = True, random_state: Optional[int] = None):
        super().__init__(random_state=random_state)
        self.fit_intercept = fit_intercept
        
        # Model parameters (learned during fit)
        self.weights = None
        self.bias = None
        self.coef_ = None
        self.intercept_ = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: y = Xw + b"""
        if self.weights is None:
            raise ValueError("Model must be fitted before making predictions")
        
        output = torch.matmul(x, self.weights)
        if self.fit_intercept and self.bias is not None:
            output = output + self.bias
        
        return output.squeeze(-1) if output.shape[-1] == 1 else output
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            **kwargs) -> Dict[str, list]:
        """
        Fit linear regression using the normal equation.
        θ = (X^T X)^(-1) X^T y
        """
        # Validate inputs
        X, y = self._validate_input(X, y)
        
        # Store feature information
        self.n_features_ = X.shape[1]
        
        # Move to device
        X, y = X.to(self.device), y.to(self.device)
        self.to_device()
        
        # Ensure y is 2D for matrix operations
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        
        # Add bias column if needed
        if self.fit_intercept:
            ones = torch.ones(X.shape[0], 1, device=self.device)
            X_with_bias = torch.cat([ones, X], dim=1)
        else:
            X_with_bias = X
        
        try:
            # Solve using normal equation: θ = (X^T X)^(-1) X^T y
            XtX = torch.matmul(X_with_bias.T, X_with_bias)
            Xty = torch.matmul(X_with_bias.T, y)
            
            # Use pseudo-inverse for numerical stability
            theta = torch.linalg.pinv(XtX) @ Xty
            
            # Extract weights and bias
            if self.fit_intercept:
                self.bias = theta[0:1]  # Keep as 2D tensor
                self.weights = theta[1:]
                self.intercept_ = self.bias.cpu().numpy().flatten()[0]
            else:
                self.bias = None
                self.weights = theta
                self.intercept_ = 0.0
            
            # Store coefficients for sklearn compatibility
            self.coef_ = self.weights.cpu().numpy().flatten()
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # Fall back to CPU
                X, y = X.cpu(), y.cpu()
                self.device = torch.device('cpu')
                self.to_device()
                
                # Retry on CPU
                if self.fit_intercept:
                    ones = torch.ones(X.shape[0], 1)
                    X_with_bias = torch.cat([ones, X], dim=1)
                else:
                    X_with_bias = X
                
                XtX = torch.matmul(X_with_bias.T, X_with_bias)
                Xty = torch.matmul(X_with_bias.T, y)
                theta = torch.linalg.pinv(XtX) @ Xty
                
                if self.fit_intercept:
                    self.bias = theta[0:1]
                    self.weights = theta[1:]
                    self.intercept_ = self.bias.cpu().numpy().flatten()[0]
                else:
                    self.bias = None
                    self.weights = theta
                    self.intercept_ = 0.0
                
                self.coef_ = self.weights.cpu().numpy().flatten()
            else:
                raise e
        
        self.is_fitted = True
        return {'train_loss': [0.0]}  # No iterative training, so loss is just final MSE
    
    def predict(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Make predictions using the fitted model."""
        X, _ = self._validate_input(X, check_fitted=True)
        X = X.to(self.device)
        
        with torch.no_grad():
            predictions = self.forward(X)
        
        return predictions.cpu().numpy()
    
    def score(self, X: Union[torch.Tensor, np.ndarray], 
              y: Union[torch.Tensor, np.ndarray]) -> float:
        """Calculate R² score for regression."""
        X, y = self._validate_input(X, y, check_fitted=True)
        
        y_pred = torch.from_numpy(self.predict(X))
        y_cpu = y.cpu() if isinstance(y, torch.Tensor) else torch.from_numpy(y)
        
        # R² = 1 - SS_res / SS_tot
        ss_res = torch.sum((y_cpu - y_pred) ** 2)
        ss_tot = torch.sum((y_cpu - torch.mean(y_cpu)) ** 2)
        
        if ss_tot == 0:
            return 1.0  # Perfect prediction when all targets are the same
        
        r2 = 1 - (ss_res / ss_tot)
        return r2.item()
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        params = super().get_params()
        params.update({
            'fit_intercept': self.fit_intercept,
            'coef_': self.coef_,
            'intercept_': self.intercept_
        })
        return params
    
    def __repr__(self):
        return f"LinearRegression(fit_intercept={self.fit_intercept})"