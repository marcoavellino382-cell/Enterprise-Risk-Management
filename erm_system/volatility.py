import numpy as np
import pandas as pd

class VolatilityAnalyzer:
    def __init__(self, portfolio_returns: pd.Series):
        self.returns = portfolio_returns

    def rolling_volatility(self, window: int = 30) -> pd.Series:
        """Volatilità storica mobile annualizzata."""
        return self.returns.rolling(window=window).std() * np.sqrt(252)

    def ewma_volatility(self, lambda_param: float = 0.94) -> pd.Series:
        """
        Modello EWMA (RiskMetrics) con fattore di decadimento lambda (default 0.94).
        Dà maggiore peso agli shock di mercato più recenti.
        """
        n = len(self.returns)
        ewma_var = np.zeros(n)
        # Inizializza con la varianza campionaria dei primi 30 giorni
        ewma_var[0] = self.returns.iloc[:30].var()
        
        returns_sq = self.returns.values ** 2
        for t in range(1, n):
            ewma_var[t] = lambda_param * ewma_var[t-1] + (1 - lambda_param) * returns_sq[t-1]
            
        ewma_vol_ann = np.sqrt(ewma_var * 252)
        return pd.Series(ewma_vol_ann, index=self.returns.index)
