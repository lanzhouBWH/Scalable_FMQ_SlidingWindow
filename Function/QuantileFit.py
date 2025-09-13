import cvxpy as cp
import numpy as np

def quantile_regression(X, y, tau=0.5):
    """
    Quantile regression using CVXPY.
    
    Parameters
    ----------
    X : array-like, shape (n, p)
        Design matrix (should include a column of 1s for intercept if needed)
    y : array-like, shape (n,)
        Response vector
    tau : float
        Quantile level (0 < tau < 1)
    
    Returns
    -------
    beta_hat : ndarray, shape (p,)
        Estimated regression coefficients
    """
    
    n, p = X.shape
    beta = cp.Variable(p)
    residuals = y - X @ beta
    
    # Quantile (pinball) loss
    loss = cp.sum(cp.maximum(tau * residuals, (tau - 1) * residuals))
    
    problem = cp.Problem(cp.Minimize(loss))
    problem.solve(solver=cp.MOSEK, verbose=False)
    
    return beta.value

