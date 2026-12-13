import numpy as np
import pandas as pd
from scipy import stats

class RiskMetrics:
    def __init__(self, portfolio_returns: pd.Series, portfolio_value: float):
        self.returns = portfolio_returns
        self.value = portfolio_value

    def historical_var_cvar(self, confidence_level: float = 0.95, horizon_days: int = 1) -> tuple[float, float]:
        """VaR e CVaR basati sui quantili empirici storici."""
        alpha = 1 - confidence_level
        var_pct = np.percentile(self.returns, alpha * 100)
        cvar_pct = self.returns[self.returns <= var_pct].mean()
        
        # Scaling temporale (regola della radice del tempo)
        scale = np.sqrt(horizon_days)
        var_val = abs(var_pct) * self.value * scale
        cvar_val = abs(cvar_pct) * self.value * scale
        return var_val, cvar_val

    def parametric_var_cvar(self, confidence_level: float = 0.95, horizon_days: int = 1, dist: str = "normal") -> tuple[float, float]:
        """VaR e CVaR parametrici (distribuzione Normale o t-Student)."""
        mu = self.returns.mean()
        sigma = self.returns.std()
        alpha = 1 - confidence_level
        scale = np.sqrt(horizon_days)

        if dist == "normal":
            z_score = stats.norm.ppf(alpha)
            var_pct = mu + z_score * sigma
            # Formula analitica del CVaR per la normale
            cvar_pct = mu - sigma * (stats.norm.pdf(z_score) / alpha)
        elif dist == "t":
            # Stima dei gradi di libertà (df) dai dati storici
            df, loc, scale_t = stats.t.fit(self.returns)
            t_score = stats.t.ppf(alpha, df)
            var_pct = loc + t_score * scale_t
            # Formula analitica del CVaR per t-Student
            pdf_val = stats.t.pdf(t_score, df)
            cvar_pct = loc - scale_t * (pdf_val / alpha) * ((df + t_score**2) / (df - 1))
        else:
            raise ValueError("Distribuzione non supportata. Usa 'normal' o 't'.")

        var_val = abs(var_pct) * self.value * scale
        cvar_val = abs(cvar_pct) * self.value * scale
        return var_val, cvar_val

    def monte_carlo_var_cvar(self, simulated_end_values: np.ndarray, confidence_level: float = 0.95) -> tuple[float, float]:
        """VaR e CVaR calcolati sull'output della simulazione Monte Carlo."""
        pnl = simulated_end_values - self.value
        alpha = 1 - confidence_level
        var_pnl = np.percentile(pnl, alpha * 100)
        cvar_pnl = pnl[pnl <= var_pnl].mean()
        return abs(var_pnl), abs(cvar_pnl)
