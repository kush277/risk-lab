"""
Market risk proof-of-concept: real data -> calibrated mock data -> VaR / ES / backtest.

Usage:  python3 -I fx_var_demo.py <path-to-daily.csv>
Data:   Fed H.10 daily FX (public dataset on GitHub: datasets/exchange-rates), units of currency per USD.
Book:   illustrative INR-based FX desk of an Indian bank (positions are made up, not real).
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(7)
Z99 = stats.norm.ppf(0.99)

# ---------- 1. Extract: real market data ----------
raw = pd.read_csv(sys.argv[1], parse_dates=["Date"])
wide = raw.pivot_table(index="Date", columns="Country", values="Exchange rate")
names = {"India": "INR", "Euro": "EUR", "United Kingdom": "GBP", "Japan": "JPY", "Singapore": "SGD"}
w = wide[list(names)].rename(columns=names).dropna()
w = w[w.index > w.index.max() - pd.DateOffset(years=3)]

# INR value of one unit of each foreign currency
spot = pd.DataFrame({
    "USD": w["INR"],
    "EUR": w["INR"] / w["EUR"],
    "GBP": w["INR"] / w["GBP"],
    "JPY": w["INR"] / w["JPY"],
    "SGD": w["INR"] / w["SGD"],
})
rets = np.log(spot).diff().dropna()

positions = pd.Series({"USD": 50e6, "EUR": -20e6, "GBP": 10e6, "JPY": -2e9, "SGD": 15e6})
expo = positions * spot.iloc[-1] / 1e7          # exposure in INR crore
ccy = list(expo.index)


def pnl(r):  # full revaluation of today's book on a matrix of log-returns -> P&L in INR crore
    return (np.exp(r) - 1.0) @ expo.values


def var_es(p, var_q=0.99, es_q=0.975):
    p = np.sort(np.asarray(p))
    var = -np.quantile(p, 1 - var_q)
    tail = p[p <= np.quantile(p, 1 - es_q)]
    return var, -tail.mean()


# Calibration inputs extracted from the real sample
cov_full = np.cov(rets.values, rowvar=False)
vol_ann = rets.std() * np.sqrt(252)
corr = rets.corr()
dfs = [stats.t.fit(rets[c].values)[0] for c in ccy]
nu = float(np.clip(np.median(dfs), 3.0, 30.0))  # floor at 3 so the variance stays finite (INR crosses fit ~2)

# ---------- 2. Risk measures on REAL data (latest 250 days) ----------
last = rets.values[-250:]
hs_var, hs_es = var_es(pnl(last))

cov250 = np.cov(last, rowvar=False)
sig_p = float(np.sqrt(expo.values @ cov250 @ expo.values))
pn_var = Z99 * sig_p
pn_es = sig_p * stats.norm.pdf(stats.norm.ppf(0.975)) / 0.025


def mvt(n, cov, nu_):  # multivariate Student-t with the given covariance
    L = np.linalg.cholesky(cov * (nu_ - 2) / nu_)
    z = RNG.standard_normal((n, cov.shape[0])) @ L.T
    g = RNG.chisquare(nu_, size=(n, 1))
    return z / np.sqrt(g / nu_)


mc_var, mc_es = var_es(pnl(mvt(200_000, cov250, nu)))

# ---------- 3. Extrapolate: 6 years of mock history ----------
N, alpha, beta = 1500, 0.07, 0.91
omega = 1 - alpha - beta
Lc = np.linalg.cholesky(cov_full)
zt = mvt(N, np.eye(len(ccy)), nu)                 # unit-variance fat-tailed shocks
h = np.ones(N)
for t in range(1, N):                            # GARCH(1,1) volatility clustering
    h[t] = omega + alpha * np.mean(zt[t - 1] ** 2) + beta * h[t - 1]
stress = np.ones(N)
stress[900:960] = 2.5                            # one 60-day stress episode
mock = (np.sqrt(h) * stress)[:, None] * (zt @ Lc.T)
mock_pnl = pnl(mock)

# ---------- 4. Backtest: rolling 250-day historical VaR on mock history ----------
exc = []
for t in range(250, N):
    v = -np.quantile(mock_pnl[t - 250:t], 0.01)
    exc.append(mock_pnl[t] < -v)
exc = np.array(exc)


def zone(k):
    return "GREEN" if k <= 4 else ("AMBER" if k <= 9 else "RED")


# ---------- Report ----------
print(f"Real data: {rets.index.min().date()} -> {rets.index.max().date()}  ({len(rets)} daily returns)")
print("Annualised vol (real):  " + ", ".join(f"{c} {vol_ann[c]:.1%}" for c in ccy))
print(f"Fitted Student-t degrees of freedom (fat tails): {nu:.1f}")
print("Exposure (INR cr): " + ", ".join(f"{c} {expo[c]:+.0f}" for c in ccy))
print()
print("1-day risk on real data, INR crore      VaR 99%   ES 97.5%")
print(f"  Historical simulation (250d)        {hs_var:8.2f}  {hs_es:8.2f}")
print(f"  Parametric (normal)                 {pn_var:8.2f}  {pn_es:8.2f}")
print(f"  Monte Carlo (Student-t, 200k)       {mc_var:8.2f}  {mc_es:8.2f}")
print()
# Calibration check on calm mock days (the injected stress window is excluded on purpose)
calm = pd.DataFrame(np.delete(mock, np.s_[900:960], axis=0), columns=ccy)
mvol = calm.std() * np.sqrt(252)
mc = calm.corr()
print("Calibration check, mock (calm days) vs real")
print("  vol:  " + ", ".join(f"{c} {mvol[c]:.1%}/{vol_ann[c]:.1%}" for c in ccy))
print(f"  corr: USD-SGD {mc.loc['USD','SGD']:.2f}/{corr.loc['USD','SGD']:.2f}, "
      f"EUR-GBP {mc.loc['EUR','GBP']:.2f}/{corr.loc['EUR','GBP']:.2f}")
print("Backtest (99% HS VaR, 250-day years on mock history):")
for y in range(len(exc) // 250):
    k = int(exc[y * 250:(y + 1) * 250].sum())
    start, end = 250 + y * 250, 250 + (y + 1) * 250   # mock-day range of this backtest year
    tag = "  <- contains the stress episode" if (start < 960 and end > 900) else ""
    print(f"  Year {y + 1}: {k:2d} exceptions -> {zone(k)}{tag}")
