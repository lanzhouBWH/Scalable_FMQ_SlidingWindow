import cvxpy as cp
import numpy as np

def quantile_regression_multi_tau(X, y, taus=[0.1, 0.5, 0.9]):
    """
    Estimate quantile regression for multiple taus in one optimization call.
    
    Parameters
    ----------
    X : array-like, shape (n, p)
    y : array-like, shape (n,)
    taus : list of float
        List of quantiles (0 < tau < 1)
    
    Returns
    -------
    beta_all : ndarray, shape (len(taus), p)
        Estimated coefficients for each tau
    """
    n, p = X.shape
    T = len(taus)
    
    # One beta variable for each tau (stacked)
    betas = [cp.Variable(p) for _ in range(T)]
    
    # Total loss = sum of quantile losses for each tau
    total_loss = 0
    for t, tau in enumerate(taus):
        residuals = y - X @ betas[t]
        total_loss += cp.sum(cp.maximum(tau * residuals, (tau - 1) * residuals))
    
    # Solve one problem (no interaction between quantiles)
    problem = cp.Problem(cp.Minimize(total_loss))
    problem.solve(solver=cp.MOSEK,verbose=False)
    
    # Extract results
    beta_all = np.vstack([b.value for b in betas])
    return beta_all
