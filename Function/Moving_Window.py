import cvxpy as cp
import numpy as np
from joblib import Parallel, delayed

def fit_window(point, tau_all, window_size, X, Y):
    taus = tau_all[point: point + window_size]
    Beta = quantile_regression_multi_constraint_MOSEK(X, Y, taus=taus)
    return point, Beta


def Moving_Window(X, y, tau_all,window_size,n_job):
    results = Parallel(n_jobs=n_job)(   # -1 = use all cores
    delayed(fit_window)(point, tau_all, window_size, X, Y)
    for point in range(0, len(tau_all) - window_size + 1))
    return results
    
  
