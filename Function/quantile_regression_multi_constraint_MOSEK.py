import cvxpy as cp
import numpy as np


def quantile_regression_multi_constraint_MOSEK(X, y, taus=[0.1, 0.5, 0.9]):
    n, p = X.shape
    T = len(taus)
    
    betas = [cp.Variable(p) for _ in range(T)]
    
    # Total quantile loss
    total_loss = 0
    for t, tau in enumerate(taus):
        residuals = y - X @ betas[t]
        total_loss += cp.sum(cp.maximum(tau * residuals, (tau - 1) * residuals))
    
    # ✅ Cross-quantile constraints (DCP-compliant)
    constraints = []
    for t in range(T - 1):
        a = betas[t+1][0] - betas[t][0]  # affine
        neg_part = cp.sum(cp.pos(-(betas[t+1][1:p] - betas[t][1:p])))  # convex
        constraints.append(neg_part <= a)
    
    
    problem = cp.Problem(cp.Minimize(total_loss), constraints)
    problem.solve(solver=cp.MOSEK, verbose=False)
    
    beta_all = np.vstack([b.value for b in betas])
    return beta_all
