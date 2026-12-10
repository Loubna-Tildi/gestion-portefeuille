"""Partie 1.3-1.4 : Markowitz (notations du cours : pi, a, b, c, d)."""
import os, itertools
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from commun import *

R = charger_rendements(); tick = list(R.columns); n = len(tick)
mu = R.mean().values; S = R.cov().values; un = np.ones(n)
Si = np.linalg.inv(S)
a = mu @ Si @ mu; b = mu @ Si @ un; c = un @ Si @ un; d = a * c - b ** 2
print(f"a={a:.6e} b={b:.6e} c={c:.6e} d={d:.6e}")

def perf(p):  # rendement et écart-type quotidiens
    return float(p @ mu), float(np.sqrt(p @ S @ p))

def ann(m, s):
    return 100 * m * JOURS, 100 * s * np.sqrt(JOURS)

# --- Solution analytique (ventes à découvert autorisées)
pi_gmv = Si @ un / c
pi_tan = Si @ (mu - RF * un) / (b - c * RF)
def pi_m(m):
    return ((c * m - b) * Si @ mu + (a - b * m) * Si @ un) / d
def sigma_m(m):
    return np.sqrt((c * m ** 2 - 2 * b * m + a) / d)
assert np.isclose(perf(pi_gmv)[0], b / c) and np.isclose(perf(pi_gmv)[1] ** 2, 1 / c)

# --- Version sans vente à découvert (pi_i >= 0), résolue numériquement
cons = [{"type": "eq", "fun": lambda p: p.sum() - 1}]
bornes = [(0, 1)] * n
def opt(obj, extra=()):
    r = minimize(obj, un / n, method="SLSQP", bounds=bornes, constraints=cons + list(extra),
                 options={"ftol": 1e-14, "maxiter": 1000})
    assert r.success, r.message
    return np.where(r.x < 1e-8, 0, r.x) / np.where(r.x < 1e-8, 0, r.x).sum()
pi_gmv_pos = opt(lambda p: p @ S @ p)
pi_tan_pos = opt(lambda p: -(p @ mu - RF) / np.sqrt(p @ S @ p))
pi_eq = un / n

portef = {"Équipondéré": pi_eq, "PVM (avec VAD)": pi_gmv, "Tangent (avec VAD)": pi_tan,
          "PVM (sans VAD)": pi_gmv_pos, "Tangent (sans VAD)": pi_tan_pos}
lignes = []
for k, p in portef.items():
    m, s = perf(p); ma, sa = ann(m, s)
    lignes.append({"Portefeuille": k, "Rendement quotidien (%)": 100 * m, "Écart-type quotidien (%)": 100 * s,
                   "Rendement annualisé (%)": ma, "Volatilité annualisée (%)": sa,
                   "Sharpe annualisé": (ma - 100 * RF_ANNUEL) / sa})
perfs = pd.DataFrame(lignes).set_index("Portefeuille")
poids = pd.DataFrame({k: 100 * p for k, p in portef.items()}, index=tick)
print(poids.round(2).to_string()); print(perfs.round(3).to_string())
poids.to_csv(os.path.join(TAB, "poids.csv"), float_format="%.4f")
perfs.to_csv(os.path.join(TAB, "performances.csv"), float_format="%.4f")

# --- Frontières
m_grid = np.linspace(b / c, mu.max(), 200)
front = np.array([sigma_m(m) for m in m_grid])
m_low = np.linspace(mu.min() - 0.0005, b / c, 100); front_low = np.array([sigma_m(m) for m in m_low])
m_pos = np.linspace(perf(pi_gmv_pos)[0], mu.max(), 60); front_pos = []
for m in m_pos:
    p = opt(lambda p: p @ S @ p, [{"type": "eq", "fun": lambda p, m=m: p @ mu - m}])
    front_pos.append(perf(p)[1])
front_pos = np.array(front_pos)

# --- Diversification : variance moyenne d'un portefeuille équipondéré de N actions
div = []
for N in range(1, n + 1):
    v = [np.sqrt(np.ones(N) / N @ S[np.ix_(cmb, cmb)] @ np.ones(N) / N) for cmb in itertools.combinations(range(n), N)]
    div.append(100 * np.mean(v) * np.sqrt(JOURS))
moy_var = np.mean(np.diag(S)); moy_cov = (S.sum() - np.trace(S)) / (n * (n - 1))
print("Volatilité moyenne selon N :", np.round(div, 2))
print("Risque non diversifiable (vol. annualisée limite) :", round(100 * np.sqrt(moy_cov * JOURS), 2))

# --- Figures
plt = style()
def axe_frontiere(ax, xmax=45):
    ax.plot(*np.array([ann(m, s) for m, s in zip(m_grid, front)]).T[::-1], color="#1f4e79", lw=2, label="Frontière efficiente (avec VAD)")
    ax.plot(*np.array([ann(m, s) for m, s in zip(m_low, front_low)]).T[::-1], color="#1f4e79", lw=1, ls=":", label="Partie inefficiente")
    ax.plot(*np.array([ann(m, s) for m, s in zip(m_pos, front_pos)]).T[::-1], color="#c55a11", lw=2, label="Frontière sans VAD")
    sd_i = np.sqrt(np.diag(S))
    for i, t in enumerate(tick):
        ma, sa = ann(mu[i], sd_i[i]); ax.scatter(sa, ma, color="grey", s=15, zorder=3)
        ax.annotate(t, (sa, ma), xytext=(3, 3), textcoords="offset points", fontsize=7, color="grey")
    for k, mk, col in [("PVM (avec VAD)", "o", "#1f4e79"), ("Tangent (avec VAD)", "*", "#1f4e79"),
                       ("PVM (sans VAD)", "o", "#c55a11"), ("Tangent (sans VAD)", "*", "#c55a11"), ("Équipondéré", "s", "green")]:
        r_ = perfs.loc[k]; ax.scatter(r_["Volatilité annualisée (%)"], r_["Rendement annualisé (%)"], marker=mk,
                                      s=120 if mk == "*" else 50, color=col, edgecolor="black", zorder=4, label=k)
    ax.set_xlabel("Volatilité annualisée (%)"); ax.set_ylabel("Rendement annualisé (%)"); ax.set_xlim(0, xmax)

fig, ax = plt.subplots(figsize=(8, 5.5)); axe_frontiere(ax)
ax.set_ylim(-5, 90); ax.legend(fontsize=7, loc="lower right"); ax.set_title("Frontière efficiente de Markowitz")
fig.savefig(os.path.join(FIG, "frontiere.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5.5)); axe_frontiere(ax)
x = np.linspace(0, 45, 50)
for k, col in [("Tangent (avec VAD)", "#1f4e79"), ("Tangent (sans VAD)", "#c55a11")]:
    sh = perfs.loc[k, "Sharpe annualisé"]
    ax.plot(x, 100 * RF_ANNUEL + sh * x, color=col, ls="--", lw=1.3, label=f"CML {k.split(' ',1)[1]} (pente {sh:.2f})")
ax.scatter(0, 100 * RF_ANNUEL, color="black", zorder=5); ax.annotate(f"$r_f$ = {100*RF_ANNUEL:.3f} %".replace(".", ","), (0.5, 100 * RF_ANNUEL - 5), fontsize=8)
ax.set_ylim(-5, 90); ax.legend(fontsize=7, loc="lower right"); ax.set_title("Capital Market Line (CML)")
fig.savefig(os.path.join(FIG, "cml.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
poids[["Équipondéré", "PVM (avec VAD)", "PVM (sans VAD)", "Tangent (sans VAD)"]].plot.bar(ax=ax, width=0.8)
ax.axhline(0, color="black", lw=0.8); ax.set_ylabel("Poids (%)"); ax.set_title("Pondérations des portefeuilles")
ax.legend(fontsize=8); plt.xticks(rotation=0)
fig.savefig(os.path.join(FIG, "poids.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(range(1, n + 1), div, "o-", color="#1f4e79", label="Volatilité moyenne (équipondéré, N actions)")
ax.axhline(100 * np.sqrt(moy_cov * JOURS), color="#c55a11", ls="--", label="Limite : risque systématique")
ax.set_xlabel("Nombre d'actions N"); ax.set_ylabel("Volatilité annualisée (%)"); ax.legend(fontsize=8)
ax.set_title("Effet de la diversification")
fig.savefig(os.path.join(FIG, "diversification.png")); plt.close(fig)

sauver_json("markowitz.json", {"a": a, "b": b, "c": c, "d": d, "rf_annuel": RF_ANNUEL,
    "diversification": div, "vol_limite": 100 * np.sqrt(moy_cov * JOURS),
    "vol_moy_actions": float(np.mean(100 * np.sqrt(np.diag(S) * JOURS))),
    "poids": {k: dict(zip(tick, map(float, p))) for k, p in portef.items()}})
