import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import date

from erm_system.portfolio import Portfolio
from erm_system.risk_metrics import RiskMetrics
from erm_system.monte_carlo import MonteCarloSimulator
from erm_system.volatility import VolatilityAnalyzer
from erm_system.stress_test import StressTester

# --- CONFIGURAZIONE PAGINA ---
st.set_page_config(
    page_title="Enterprise Risk Management System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .stMetric {
        background-color: #161B22;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #30363D;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛡️ Enterprise Risk Management System")
st.caption("Analisi quantitativa del rischio di portafoglio: VaR, CVaR, Simulazione Monte Carlo, Volatilità Dinamica & Stress Testing.")

# --- SIDEBAR: PARAMETRI DI INPUT ---
st.sidebar.header("⚙️ Configurazione Portafoglio")

tickers_input = st.sidebar.text_input(
    "Ticker (separati da virgola)", 
    value="SPY, TLT, GLD, QQQ"
)
weights_input = st.sidebar.text_input(
    "Pesi (separati da virgola, somma = 1.0)", 
    value="0.40, 0.30, 0.15, 0.15"
)
initial_value = st.sidebar.number_input(
    "Valore Portafoglio ($)", 
    min_value=1000.0, value=100000.0, step=5000.0
)

col_d1, col_d2 = st.sidebar.columns(2)
start_date = col_d1.date_input("Data Inizio", value=date(2008, 1, 1))
end_date = col_d2.date_input("Data Fine", value=date.today())

st.sidebar.markdown("---")
st.sidebar.header("📊 Parametri di Rischio")

confidence_level = st.sidebar.select_slider(
    "Livello di Confidenza", 
    options=[0.90, 0.95, 0.99], 
    value=0.95,
    format_func=lambda x: f"{int(x*100)}%"
)
horizon_days = st.sidebar.slider("Orizzonte Temporale (Giorni)", min_value=1, max_value=60, value=10)
num_simulations = st.sidebar.selectbox("Simulazioni Monte Carlo", options=[1000, 5000, 10000, 25000], index=2)

# Validazione Input
try:
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    weights = [float(w.strip()) for w in weights_input.split(",") if w.strip()]
    
    if len(tickers) != len(weights):
        st.sidebar.error("Il numero di ticker e pesi deve coincidere.")
        st.stop()
    if not np.isclose(sum(weights), 1.0, atol=1e-3):
        st.sidebar.error(f"La somma dei pesi è {sum(weights):.2f}. Deve essere 1.0.")
        st.stop()
except ValueError:
    st.sidebar.error("Formato pesi non valido. Usa numeri separati da virgola.")
    st.stop()

# Download Dati con Cache
@st.cache_data(ttl=3600)
def load_portfolio_data(tickers_list, weights_list, init_val, start, end):
    p = Portfolio(tickers_list, weights_list, initial_value=init_val)
    p.fetch_data(start_date=str(start), end_date=str(end))
    return p

with st.spinner("Scaricamento dati e calcolo modelli quantitativi..."):
    try:
        port = load_portfolio_data(tickers, weights, initial_value, start_date, end_date)
        stats_summary = port.get_summary_stats()
    except Exception as e:
        st.error(f"Errore nel caricamento dati: {e}")
        st.stop()

# Calcolo Metriche
rm = RiskMetrics(port.portfolio_returns, port.initial_value)
hist_var, hist_cvar = rm.historical_var_cvar(confidence_level, horizon_days)
param_var, param_cvar = rm.parametric_var_cvar(confidence_level, horizon_days, dist="t")

mc = MonteCarloSimulator(port.returns, port.weights, port.initial_value)
mc_paths = mc.run_simulation(days=horizon_days, num_simulations=num_simulations)
mc_var, mc_cvar = rm.monte_carlo_var_cvar(mc_paths[-1], confidence_level)

# --- SEZIONE 1: KPI CARDS ---
st.subheader(f"Metriche di Rischio Chiave (Orizzonte: {horizon_days}g | Confidenza: {int(confidence_level*100)}%)")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric(
    label="VaR Monte Carlo",
    value=f"${mc_var:,.2f}",
    delta=f"-{(mc_var/initial_value)*100:.2f}% del portafoglio",
    delta_color="inverse"
)
kpi2.metric(
    label="CVaR / Expected Shortfall (MC)",
    value=f"${mc_cvar:,.2f}",
    delta=f"-{(mc_cvar/initial_value)*100:.2f}% media coda",
    delta_color="inverse"
)
kpi3.metric(
    label="Volatilità Annualizzata",
    value=f"{stats_summary['annual_volatility']*100:.2f}%",
    delta=f"Rendimento atteso: {stats_summary['annual_return']*100:.2f}%",
    delta_color="normal"
)
sharpe = stats_summary['annual_return'] / stats_summary['annual_volatility']
kpi4.metric(
    label="Sharpe Ratio (Rf=0%)",
    value=f"{sharpe:.2f}",
    delta="Rendimento / Rischio",
    delta_color="off"
)

with st.expander("🔍 Confronto Dettagliato Metodologie VaR & CVaR (Storico vs t-Student vs Monte Carlo)"):
    comp_df = pd.DataFrame({
        "Metodologia": ["Simulazione Storica", "Parametrico (t-Student)", "Monte Carlo (Cholesky)"],
        f"VaR {int(confidence_level*100)}% ($)": [f"${hist_var:,.2f}", f"${param_var:,.2f}", f"${mc_var:,.2f}"],
        "VaR %": [f"{(hist_var/initial_value)*100:.2f}%", f"{(param_var/initial_value)*100:.2f}%", f"{(mc_var/initial_value)*100:.2f}%"],
        f"CVaR {int(confidence_level*100)}% ($)": [f"${hist_cvar:,.2f}", f"${param_cvar:,.2f}", f"${mc_cvar:,.2f}"],
        "CVaR %": [f"{(hist_cvar/initial_value)*100:.2f}%", f"{(param_cvar/initial_value)*100:.2f}%", f"{(mc_cvar/initial_value)*100:.2f}%"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

st.markdown("---")

# --- SEZIONE 2: GRAFICI PRINCIPALI ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Distribuzione P&L Simulato (VaR & CVaR)")
    pnl_final = mc_paths[-1] - initial_value
    
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=pnl_final,
        nbinsx=60,
        name="Simulazioni P&L",
        marker_color="#3B82F6",
        opacity=0.75
    ))
    fig_hist.add_vline(x=-mc_var, line_width=2, line_dash="dash", line_color="#F59E0B",
                       annotation_text=f"VaR: -${mc_var:,.0f}", annotation_position="top left")
    fig_hist.add_vline(x=-mc_cvar, line_width=2, line_dash="solid", line_color="#EF4444",
                       annotation_text=f"CVaR: -${mc_cvar:,.0f}", annotation_position="bottom left")
    
    fig_hist.update_layout(
        template="plotly_dark",
        xaxis_title="Profitto / Perdita ($)",
        yaxis_title="Frequenza",
        showlegend=False,
        margin=dict(l=20, r=20, t=30, b=20),
        height=400
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_right:
    st.subheader(f"Proiezione Monte Carlo ({horizon_days} Giorni)")
    days_axis = np.arange(horizon_days + 1)
    
    p5 = np.percentile(mc_paths, 5, axis=1)
    p25 = np.percentile(mc_paths, 25, axis=1)
    p50 = np.percentile(mc_paths, 50, axis=1)
    p75 = np.percentile(mc_paths, 75, axis=1)
    p95 = np.percentile(mc_paths, 95, axis=1)

    fig_fan = go.Figure()
    fig_fan.add_trace(go.Scatter(x=days_axis, y=p95, mode='lines', line=dict(width=0), showlegend=False))
    fig_fan.add_trace(go.Scatter(
        x=days_axis, y=p5, mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor='rgba(59, 130, 246, 0.15)', name='Intervallo 5°-95°'
    ))
    fig_fan.add_trace(go.Scatter(x=days_axis, y=p75, mode='lines', line=dict(width=0), showlegend=False))
    fig_fan.add_trace(go.Scatter(
        x=days_axis, y=p25, mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor='rgba(59, 130, 246, 0.35)', name='Intervallo 25°-75°'
    ))
    fig_fan.add_trace(go.Scatter(x=days_axis, y=p50, mode='lines', line=dict(color='#10B981', width=2.5), name='Mediana (50°)'))
    fig_fan.add_trace(go.Scatter(x=days_axis, y=p5, mode='lines', line=dict(color='#EF4444', width=1.5, dash='dot'), name='Worst Case (5°)'))

    fig_fan.update_layout(
        template="plotly_dark",
        xaxis_title="Giorni di Trading",
        yaxis_title="Valore Portafoglio ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=30, b=20),
        height=400
    )
    st.plotly_chart(fig_fan, use_container_width=True)
st.markdown("---")

# --- SEZIONE 3: ANALISI DELLA VOLATILITÀ & CORRELAZIONE ---
col_vol, col_corr = st.columns([1.4, 1])

with col_vol:
    st.subheader("📈 Analisi della Volatilità Dinamica (Rolling vs EWMA)")
    vol_analyzer = VolatilityAnalyzer(port.portfolio_returns)
    rolling_vol = vol_analyzer.rolling_volatility(window=30) * 100
    ewma_vol = vol_analyzer.ewma_volatility(lambda_param=0.94) * 100

    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(x=rolling_vol.index, y=rolling_vol, mode='lines', name='Rolling 30g (%)', line=dict(color='#94A3B8', width=1.5)))
    fig_vol.add_trace(go.Scatter(x=ewma_vol.index, y=ewma_vol, mode='lines', name='EWMA RiskMetrics (λ=0.94)', line=dict(color='#F59E0B', width=2)))
    
    fig_vol.update_layout(
        template="plotly_dark",
        yaxis_title="Volatilità Annualizzata (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=30, b=20),
        height=350
    )
    st.plotly_chart(fig_vol, use_container_width=True)

with col_corr:
    st.subheader("🔗 Matrice di Correlazione")
    corr_matrix = stats_summary["corr_matrix"]
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1
    )
    fig_corr.update_layout(
        template="plotly_dark",
        margin=dict(l=20, r=20, t=30, b=20),
        height=350
    )
    st.plotly_chart(fig_corr, use_container_width=True)

st.markdown("---")

# --- SEZIONE 4: STRESS TESTING ---
st.subheader("⚡ Stress Testing: Scenari di Crisi Storici e Ipotetici")
st_tester = StressTester(port.returns, port.weights, port.initial_value)

tab_hist, tab_hypo = st.tabs(["🏛️ Scenari Storici Reali", "🎛️ Simulatore Shock Ipotetico"])

with tab_hist:
    st.caption("Impatto stimato sul tuo portafoglio attuale se si ripetessero le condizioni delle principali crisi di mercato.")
    hist_stress_df = st_tester.run_historical_stress()
    
    col_t1, col_t2 = st.columns([1.2, 1])
    with col_t1:
        st.dataframe(hist_stress_df, use_container_width=True, hide_index=True)
    with col_t2:
        valid_df = hist_stress_df.dropna()
        if not valid_df.empty:
            fig_stress = px.bar(
                valid_df, x="Scenario", y="Perdita Stimata ($)",
                color="Impatto %", color_continuous_scale="Reds_r",
                text_auto="$.2s"
            )
            fig_stress.update_layout(template="plotly_dark", height=250, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_stress, use_container_width=True)
        else:
            st.info("Imposta una Data Inizio precedente al 2008 nella sidebar per visualizzare tutti gli scenari storici.")

with tab_hypo:
    st.caption("Applica uno shock percentuale istantaneo a ciascun asset in portafoglio per testarne la resilienza.")
    shock_cols = st.columns(len(tickers))
    custom_shocks = []
    for idx, ticker in enumerate(tickers):
        shock_pct = shock_cols[idx].slider(
            f"Shock {ticker} (%)", 
            min_value=-50, max_value=50, value=-15, step=1
        )
        custom_shocks.append(shock_pct / 100.0)
        
    hypo_res = st_tester.run_hypothetical_shock(custom_shocks)
    
    h1, h2, h3 = st.columns(3)
    h1.metric("Impatto Totale Portafoglio", f"{hypo_res['Impatto %']}%")
    h2.metric("Variazione Monetaria", f"${hypo_res['Variazione ($)']:,.2f}")
    h3.metric("Valore Post-Shock", f"${hypo_res['Nuovo Valore Portafoglio ($)']:,.2f}")
