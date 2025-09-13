class QuantReg:
    def __init__(self, Y, X):
        """
        Initialize the Quantile Regression model.
        Parameters:
        -----------
        Y : array-like or pandas Series (n x 1)
            Dependent variable.
        X : array-like or pandas DataFrame (n x p)
            Independent variables (should already include constant if needed).
        """
        self.Y = np.asarray(Y)
        self.X = np.asarray(X)
        self.n, self.p = self.X.shape
        self.results = {}
    
    def QR_fit(self, tau):
        """
        Fit the quantile regression model for given quantiles.
        Parameters:
        -----------
        tau : list of floats
            Quantile levels (e.g., [0.1, 0.5, 0.9]).
        Returns:
        --------
        self (stores results internally and returns itself).
        """
        self.results=quantile_regression_multi_tau(self.X, self.Y, taus)
        return self
    
    def QR_fit_CSTR(self, taus):
        """
        Fit the quantile regression model for given quantiles.
        Parameters:
        -----------
        tau : list of floats
            Quantile levels (e.g., [0.1, 0.5, 0.9]).
        Returns:
        --------
        self (stores results internally and returns itself).
        """
        self.results=quantile_regression_multi_constraint_MOSEK(self.X, self.Y, taus)
        return self
    
    def QR_fit_scalable_CSTR(self, taus, window_size,n_job):
        """
        Fit the quantile regression model for given quantiles wihh constraints.
        Parameters:
        -----------
        tau : list of floats
            Quantile levels (e.g., [0.1, 0.5, 0.9]).
        Returns:
        --------
        self (stores results internally and returns itself).
        """
        MW_results=Moving_Window(self.X, self.Y, taus,window_size,n_job)
        QR_results=quantile_regression_multi_tau(self.X, self.Y, taus)
        self.results=defined_algorithm(MW_results,QR_results,taus)
        return self
    
    

