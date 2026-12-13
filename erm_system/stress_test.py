import numpy as np
import pandas as pd

class StressTester:
    HISTORICAL_SCENARIOS = {
        "Crisi Subprime 2008 (Picco)": ("2008-09-01", "2008-11-30"),
        "Crollo COVID-19 (Marzo 2020)": ("2020-02-19", "2020-03-23"),
        "Shock Inflazione e Tassi 2022": ("2022-01-03", "2022-06-16"),
    }

    def __init__(self, returns: pd.DataFrame, weights: np.ndarray, portfolio_value: float):
        self.returns = returns
        self.weights = weights
        self.value = portfolio_value

    def run_historical_stress(self) -> pd.DataFrame:
        """Applica i rendimenti cumulati delle crisi storiche al portafoglio attuale."""
        results = []
        for name, (start, end) in self.HISTORICAL_SCENARIOS.items():
            # Filtra i dati storici disponibili per lo scenario
            scenario_data = self.returns.loc[start:end]
            if scenario_data.empty:
                results.append({"Scenario": name, "Impatto %": np.nan, "Perdita Stimata ($)": np.nan})
                continue
                
            # Rendimento cumulato logaritmico convertito in semplice
            cum_asset_returns = np.exp(scenario_data.sum()) - 1
            port_impact_pct = np.dot(cum_asset_returns, self.weights)
            loss_dollars = self.value * port_impact_pct
            
            results.append({
                "Scenario": name,
                "Impatto %": round(port_impact_pct * 100, 2),
                "Perdita Stimata ($)": round(loss_dollars, 2)
            })
        return pd.DataFrame(results)

    def run_hypothetical_shock(self, asset_shocks: list[float]) -> dict:
        """
        Simula uno shock percentuale istantaneo definito dall'utente.
        Es. asset_shocks = [-0.20, 0.05, -0.10]
        """
        if len(asset_shocks) != len(self.weights):
            raise ValueError("Fornisci uno shock per ogni asset in portafoglio.")
            
        port_impact_pct = np.dot(np.array(asset_shocks), self.weights)
        new_value = self.value * (1 + port_impact_pct)
        
        return {
            "Impatto %": round(port_impact_pct * 100, 2),
            "Variazione ($)": round(new_value - self.value, 2),
            "Nuovo Valore Portafoglio ($)": round(new_value, 2)
        }
