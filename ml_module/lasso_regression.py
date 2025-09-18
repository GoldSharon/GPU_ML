# lasso_regression.py
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union, Dict, Any, Callable
from .base_model import BaseModel

class LassoRegression(BaseModel):
    """
    Lasso Regression (L1 regularized linear regression) model.
    
    Lasso regression adds L1 penalty to the ordinary least squares objective:
    Loss = MSE + alpha * ||w||₁
    
    Features:
    - L1 regularization for feature selection (sparsity)
    - Proximal gradient descent with soft thresholding
    - Coordinate descent algorithm option
    - GPU acceleration support
    - Automatic feature selection capabilities
    - Cross-validation for alpha selection
    """
    
    def __init__(self, 
                 alpha: float = 1.0,
                 fit_intercept: bool = True,
                 solver: str = 'coordinate_descent',
                 max_iter: int = 1000,
                 tol: float = 1e-4,
                 positive: bool = False,
                 random_state: Optional[int] = None):
        """
        Initialize Lasso Regression model.
        
        Args:
            alpha: Regularization strength (must be positive)
            fit_intercept: Whether to fit an intercept term
            solver: 'coordinate_descent', 'sgd', or 'proximal_sgd'
            max_iter: Maximum number of iterations
            tol: Tolerance for convergence
            positive: Constrain coefficients to be positive
            random_state: Random seed for reproducibility
        """
        super().__init__(random_state)
        
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
            
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver.lower()
        self.max_iter = max_iter
        self.tol = tol
        self.positive = positive
        
        # Model parameters
        self.linear = None
        self.coef_ = None
        self.intercept_ = None
        self.n_iter_ = None
        self.dual_gap_ = None
        
        # Validation
        valid_solvers = ['coordinate_descent', 'sgd', 'proximal_sgd']
        if self.solver not in valid_solvers:
            raise ValueError(f"solver must be one of {valid_solvers}")
    
    def _init_parameters(self, n_features: int):
        """Initialize model parameters."""
        if self.linear is None:
            self.linear = nn.Linear(n_features, 1, bias=self.fit_intercept)
            # Initialize with small random weights
            nn.init.xavier_normal_(self.linear.weight)
            if self.positive:
                # Initialize with positive weights if constraint is active
                self.linear.weight.data = torch.abs(self.linear.weight.data)
            if self.fit_intercept:
                nn.init.zeros_(self.linear.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the linear layer."""
        if self.linear is None:
            raise ValueError("Model parameters not initialized. Call fit() first.")
        return self.linear(x).squeeze(-1)
    
    def _soft_threshold(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        """Apply soft thresholding operator for L1 regularization."""
        return torch.sign(x) * torch.clamp(torch.abs(x) - threshold, min=0.0)
    
    def _coordinate_descent(self, X: torch.Tensor, y: torch.Tensor, 
                          verbose: bool = True) -> Dict[str, list]:
        """
        Solve using coordinate descent algorithm (most efficient for Lasso).
        """
        n_samples, n_features = X.shape
        
        # Center data if fitting intercept
        if self.fit_intercept:
            X_mean = torch.mean(X, dim=0, keepdim=True)
            y_mean = torch.mean(y)
            X_centered = X - X_mean
            y_centered = y - y_mean
        else:
            X_centered = X
            y_centered = y
            y_mean = 0.0
        
        # Initialize coefficients
        beta = torch.zeros(n_features, device=self.device)
        
        # Precompute X^T X diagonal (for efficiency)
        XtX_diag = torch.sum(X_centered ** 2, dim=0)
        
        # Training history
        losses = []
        dual_gaps = []
        
        for iteration in range(self.max_iter):
            beta_old = beta.clone()
            
            # Update each coefficient
            for j in range(n_features):
                if XtX_diag[j] < 1e-12:  # Skip if feature has no variance
                    continue
                
                # Compute residual without j-th feature
                residual = y_centered - torch.mv(X_centered, beta) + beta[j] * X_centered[:, j]
                
                # Compute the update
                rho = torch.dot(X_centered[:, j], residual)
                
                # Soft thresholding
                threshold = self.alpha / XtX_diag[j]
                beta_new = self._soft_threshold(rho / XtX_diag[j], threshold)
                
                # Apply positivity constraint if required
                if self.positive:
                    beta_new = torch.clamp(beta_new, min=0.0)
                
                beta[j] = beta_new
            
            # Check convergence
            diff = torch.norm(beta - beta_old)
            
            # Calculate current loss
            if iteration % 10 == 0 or iteration == self.max_iter - 1:
                residual = y_centered - torch.mv(X_centered, beta)
                mse_loss = 0.5 * torch.mean(residual ** 2)
                l1_reg = self.alpha * torch.sum(torch.abs(beta))
                total_loss = mse_loss + l1_reg
                losses.append(total_loss.item())
                
                # Compute dual gap (approximate)
                dual_gap = self._compute_dual_gap(X_centered, y_centered, beta)
                dual_gaps.append(dual_gap)
                
                if verbose and iteration % 100 == 0:
                    print(f"Iter {iteration}: Loss={total_loss:.6f}, Dual Gap={dual_gap:.6f}")
            
            if diff < self.tol:
                if verbose:
                    print(f"Converged at iteration {iteration}")
                break
        
        # Store results
        self.coef_ = beta.detach().cpu().numpy()
        self.intercept_ = y_mean.item() if self.fit_intercept else 0.0
        self.n_iter_ = iteration + 1
        self.dual_gap_ = dual_gaps[-1] if dual_gaps else None
        
        return {'train_loss': losses, 'dual_gap': dual_gaps}
    
    def _compute_dual_gap(self, X: torch.Tensor, y: torch.Tensor, 
                         beta: torch.Tensor) -> float:
        """Compute the duality gap for convergence checking."""
        residual = y - torch.mv(X, beta)
        
        # Dual variables (simplified)
        dual_scale = min(1.0, self.alpha / (torch.norm(torch.mv(X.t(), residual), float('inf')) + 1e-12))
        theta = dual_scale * residual
        
        # Primal objective
        primal_obj = 0.5 * torch.sum(residual ** 2) + self.alpha * torch.sum(torch.abs(beta))
        
        # Dual objective
        dual_obj = 0.5 * torch.sum((y - theta) ** 2) - 0.5 * torch.sum(y ** 2)
        
        return (primal_obj - dual_obj).item()
    
    def _proximal_sgd(self, X: torch.Tensor, y: torch.Tensor,
                     epochs: int, batch_size: int,
                     validation_split: float, verbose: bool,
                     early_stopping_patience: Optional[int]) -> Dict[str, list]:
        """Solve using proximal stochastic gradient descent."""
        self._init_parameters(X.shape[1])
        
        # Custom optimizer that applies proximal operator
        class ProximalSGD(torch.optim.Optimizer):
            def __init__(self, params, lr=0.01, alpha=1.0, positive=False):
                defaults = dict(lr=lr, alpha=alpha, positive=positive)
                super().__init__(params, defaults)
            
            def step(self, closure=None):
                for group in self.param_groups:
                    for p in group['params']:
                        if p.grad is None:
                            continue
                        
                        # Standard gradient step
                        p.data.add_(p.grad, alpha=-group['lr'])
                        
                        # Apply proximal operator (soft thresholding) to weights only
                        if len(p.shape) > 1:  # This is a weight matrix
                            threshold = group['lr'] * group['alpha']
                            p.data = torch.sign(p.data) * torch.clamp(
                                torch.abs(p.data) - threshold, min=0.0
                            )
                            
                            # Apply positivity constraint
                            if group['positive']:
                                p.data = torch.clamp(p.data, min=0.0)
        
        optimizer = ProximalSGD(
            self.parameters(), 
            lr=0.01, 
            alpha=self.alpha, 
            positive=self.positive
        )
        
        # Standard MSE loss (L1 regularization handled by proximal operator)
        criterion = nn.MSELoss()
        
        return super().fit(
            X, y, optimizer, criterion, epochs, batch_size,
            validation_split, verbose, early_stopping_patience
        )
    
    def _sgd_with_l1(self, X: torch.Tensor, y: torch.Tensor,
                    epochs: int, batch_size: int,
                    validation_split: float, verbose: bool,
                    early_stopping_patience: Optional[int]) -> Dict[str, list]:
        """Solve using standard SGD with L1 penalty in loss."""
        self._init_parameters(X.shape[1])
        
        def lasso_loss(y_pred, y_true):
            mse_loss = nn.MSELoss()(y_pred, y_true)
            # L1 regularization on weights only
            l1_reg = self.alpha * torch.sum(torch.abs(self.linear.weight))
            return mse_loss + l1_reg
        
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        
        return super().fit(
            X, y, optimizer, lasso_loss, epochs, batch_size,
            validation_split, verbose, early_stopping_patience
        )
    
    def fit(self, X: Union[torch.Tensor, np.ndarray], 
            y: Union[torch.Tensor, np.ndarray],
            optimizer: Optional[torch.optim.Optimizer] = None,
            criterion: Optional[nn.Module] = None,
            epochs: int = 1000,
            batch_size: int = 32,
            validation_split: float = 0.0,
            verbose: bool = True,
            early_stopping_patience: Optional[int] = None) -> Dict[str, list]:
        """
        Fit the Lasso regression model.
        
        Args:
            X: Feature matrix
            y: Target vector
            optimizer: Optimizer (ignored for coordinate descent)
            criterion: Loss function (ignored for coordinate descent)
            epochs: Maximum number of epochs/iterations
            batch_size: Batch size (only for SGD-based solvers)
            validation_split: Validation split fraction
            verbose: Whether to print progress
            early_stopping_patience: Patience for early stopping
            
        Returns:
            Training history dictionary
        """
        # Validate inputs
        X, y = self._validate_input(X, y)
        
        # Store feature information
        self.n_features_ = X.shape[1]
        
        # Move to device
        X, y = X.to(self.device), y.to(self.device)
        self.to_device()
        
        # Ensure y is 1D
        if y.dim() > 1:
            y = y.squeeze()
        
        if verbose:
            print(f"Fitting Lasso Regression with alpha={self.alpha}")
            print(f"Using solver: {self.solver}")
            if self.positive:
                print("Positive constraint active")
        
        # Choose solving method
        if self.solver == 'coordinate_descent':
            history = self._coordinate_descent(X, y, verbose)
        elif self.solver == 'proximal_sgd':
            history = self._proximal_sgd(
                X, y, epochs, batch_size, validation_split, 
                verbose, early_stopping_patience
            )
        elif self.solver == 'sgd':
            history = self._sgd_with_l1(
                X, y, epochs, batch_size, validation_split,
                verbose, early_stopping_patience
            )
        else:
            raise ValueError(f"Unknown solver: {self.solver}")
        
        # Update linear layer with final coefficients (for coordinate descent)
        if self.solver == 'coordinate_descent':
            self._init_parameters(X.shape[1])
            with torch.no_grad():
                self.linear.weight.data = torch.from_numpy(self.coef_).float().unsqueeze(0).to(self.device)
                if self.fit_intercept:
                    self.linear.bias.data = torch.tensor(self.intercept_).float().to(self.device)
        else:
            # Extract coefficients from the linear layer
            self.coef_ = self.linear.weight.detach().cpu().numpy().flatten()
            self.intercept_ = self.linear.bias.detach().cpu().item() if self.fit_intercept else 0.0
        
        self.is_fitted = True
        return history
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance based on absolute coefficient values."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        return np.abs(self.coef_)
    
    def get_active_features(self, threshold: float = 1e-5) -> np.ndarray:
        """Get indices of features with non-zero coefficients."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        return np.where(np.abs(self.coef_) > threshold)[0]
    
    def get_sparsity_ratio(self) -> float:
        """Get the fraction of coefficients that are exactly zero."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        return np.mean(self.coef_ == 0.0)
    
    @classmethod
    def cross_validate_alpha(cls, X: Union[torch.Tensor, np.ndarray], 
                           y: Union[torch.Tensor, np.ndarray],
                           alphas: Optional[np.ndarray] = None,
                           cv_folds: int = 5,
                           scoring: str = 'mse',
                           **kwargs) -> Dict[str, Any]:
        """
        Perform cross-validation to select the best alpha parameter.
        
        Args:
            X: Feature matrix
            y: Target vector
            alphas: Array of alpha values to test
            cv_folds: Number of cross-validation folds
            scoring: Scoring metric ('mse', 'mae', 'r2')
            **kwargs: Additional arguments for LassoRegression
            
        Returns:
            Dictionary with results including best alpha and scores
        """
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X).float()
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y).float()
        
        if alphas is None:
            alphas = np.logspace(-4, 2, 50)
        
        n_samples = X.shape[0]
        fold_size = n_samples // cv_folds
        
        scores = []
        sparsity_ratios = []
        
        for alpha in alphas:
            fold_scores = []
            fold_sparsity = []
            
            # Shuffle indices
            indices = torch.randperm(n_samples)
            
            for fold in range(cv_folds):
                # Create train/validation split
                start_idx = fold * fold_size
                end_idx = start_idx + fold_size if fold < cv_folds - 1 else n_samples
                
                val_indices = indices[start_idx:end_idx]
                train_indices = torch.cat([indices[:start_idx], indices[end_idx:]])
                
                X_train, X_val = X[train_indices], X[val_indices]
                y_train, y_val = y[train_indices], y[val_indices]
                
                # Train model
                model = cls(alpha=alpha, **kwargs)
                model.fit(X_train, y_train, verbose=False)
                
                # Evaluate
                y_pred = model.predict(X_val)
                y_val_np = y_val.numpy()
                
                if scoring == 'mse':
                    score = np.mean((y_val_np - y_pred) ** 2)
                elif scoring == 'mae':
                    score = np.mean(np.abs(y_val_np - y_pred))
                elif scoring == 'r2':
                    score = model.score(X_val, y_val)
                else:
                    raise ValueError(f"Unknown scoring: {scoring}")
                
                fold_scores.append(score)
                fold_sparsity.append(model.get_sparsity_ratio())
            
            scores.append(np.mean(fold_scores))
            sparsity_ratios.append(np.mean(fold_sparsity))
        
        # Find best alpha
        if scoring == 'r2':
            best_idx = np.argmax(scores)
        else:
            best_idx = np.argmin(scores)
        
        return {
            'alphas': alphas,
            'scores': np.array(scores),
            'sparsity_ratios': np.array(sparsity_ratios),
            'best_alpha': alphas[best_idx],
            'best_score': scores[best_idx],
            'scoring': scoring
        }
    
    def regularization_path(self, X: Union[torch.Tensor, np.ndarray], 
                          y: Union[torch.Tensor, np.ndarray],
                          alphas: Optional[np.ndarray] = None,
                          **kwargs) -> Dict[str, np.ndarray]:
        """
        Compute the regularization path (coefficients vs alpha).
        
        Args:
            X: Feature matrix
            y: Target vector
            alphas: Array of alpha values
            **kwargs: Additional arguments for fitting
            
        Returns:
            Dictionary with alphas and coefficient paths
        """
        if alphas is None:
            alphas = np.logspace(-4, 2, 100)
        
        n_features = X.shape[1] if isinstance(X, np.ndarray) else X.shape[1]
        coef_path = np.zeros((len(alphas), n_features))
        intercepts = np.zeros(len(alphas))
        
        for i, alpha in enumerate(alphas):
            model = LassoRegression(alpha=alpha, **{k: v for k, v in kwargs.items() 
                                                   if k not in ['alpha']})
            model.fit(X, y, verbose=False)
            coef_path[i] = model.coef_
            intercepts[i] = model.intercept_
        
        return {
            'alphas': alphas,
            'coef_path': coef_path,
            'intercepts': intercepts
        }
    
    def predict(self, X: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Make predictions using the fitted model."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X, _ = self._validate_input(X, check_fitted=True)
        
        # Manual prediction for coordinate descent (more accurate)
        if self.solver == 'coordinate_descent':
            X_np = X.cpu().numpy() if isinstance(X, torch.Tensor) else X
            predictions = X_np @ self.coef_ + self.intercept_
            return predictions
        else:
            return super().predict(X)
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        params = super().get_params()
        params.update({
            'alpha': self.alpha,
            'fit_intercept': self.fit_intercept,
            'solver': self.solver,
            'max_iter': self.max_iter,
            'tol': self.tol,
            'positive': self.positive,
            'coef_': self.coef_,
            'intercept_': self.intercept_,
            'n_iter_': self.n_iter_
        })
        return params
    
    def __repr__(self):
        return (f"LassoRegression(alpha={self.alpha}, fit_intercept={self.fit_intercept}, "
                f"solver='{self.solver}', max_iter={self.max_iter}, tol={self.tol}, "
                f"positive={self.positive})")


# Utility function for quick Lasso regression
def lasso_regression(X: Union[torch.Tensor, np.ndarray], 
                    y: Union[torch.Tensor, np.ndarray],
                    alpha: float = 1.0,
                    **kwargs) -> LassoRegression:
    """
    Quick utility function for Lasso regression.
    
    Args:
        X: Feature matrix
        y: Target vector
        alpha: Regularization strength
        **kwargs: Additional arguments for LassoRegression
        
    Returns:
        Fitted LassoRegression model
    """
    model = LassoRegression(alpha=alpha, **kwargs)
    model.fit(X, y, verbose=False)
    return model
