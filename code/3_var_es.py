"""Partie 2 : VaR et ES (historique, normale, Monte Carlo) et backtesting.
Portefeuille retenu : PVM sans vente à découvert (partie 1). Pertes exprimées en % de la valeur.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from commun import *

R = charger_rendements(); tick = list(R.columns)
PORTEF = "PVM (sans VAD)"
pi = np.array([charger_json("markowitz.json")["poids"][PORTEF][t] for t in tick])
rp = pd.Series(R.values @ pi, index=R.index, name="r_p")
VALEUR = 1_000_000  # MAD, pour exprimer la VaR en dirhams
NIVEAUX = [0.95, 0.99]; NSIM = 10_000; rng = np.random.default_rng(2026)

# ---------- 1. Caractéristiques du portefeuille
car = {"n": len(rp), "moyenne_q": rp.mean(), "ecart_type_q": rp.std(), "asymetrie": rp.skew(),
       "kurtosis_exc": rp.kurt(), "min": rp.min(), "max": rp.max(),
       "jb_p": stats.jarque_bera(rp).pvalue, "rend_ann": rp.mean() * JOURS, "vol_ann": rp.std() * np.sqrt(JOURS),
       "rend_cumule": float(np.prod(1 + rp) - 1)}
print({k: round(v, 5) for k, v in car.items()})

# ---------- Fonctions de VaR / ES (renvoient des pertes positives)
def hist(r, al):
    v = -np.quantile(r, 1 - al)              # quantile empirique (interpolation linéaire)
    return v, -r[r <= -v].mean()
def normale(r, al):
    m, s = np.mean(r), np.std(r, ddof=1); z = stats.norm.ppf(al)
    return -m + s * z, -m + s * stats.norm.pdf(z) / (1 - al)
def monte_carlo(Rw, al, n=NSIM, rng=rng):
    m, S = Rw.mean(0), np.cov(Rw, rowvar=False)
    sim = rng.multivariate_normal(m, S, size=n) @ pi
    return hist(sim, al) + (sim,)

res = {}; sims = None
for al in NIVEAUX:
    h = hist(rp.values, al); nm = normale(rp.values, al); mc = monte_carlo(R.values, al)
    sims = mc[2]
    res[al] = {"Historique": h, "Normale": nm, "Monte Carlo": mc[:2]}
tab = pd.DataFrame({(m, f"{int(al*100)} %"): {"VaR (%)": 100 * res[al][m][0], "ES (%)": 100 * res[al][m][1],
                     "VaR (MAD)": VALEUR * res[al][m][0], "ES (MAD)": VALEUR * res[al][m][1]}
                    for al in NIVEAUX for m in res[al]}).T
print(tab.round(3).to_string()); tab.to_csv(os.path.join(TAB, "var_es.csv"), float_format="%.4f")

# Stabilité Monte Carlo : 200 répétitions de 10 000 scénarios
rep = np.array([[v for al in NIVEAUX for v in monte_carlo(R.values, al)[:2]] for _ in range(200)])
mc_stab = {"moyenne": (100 * rep.mean(0)).tolist(), "ecart_type": (100 * rep.std(0)).tolist()}
print("Stabilité MC (VaR95, ES95, VaR99, ES99) moy/sd %:", np.round(mc_stab["moyenne"], 3), np.round(mc_stab["ecart_type"], 4))

# Sensibilité : une action seule vs portefeuille (VaR95 historique)
var_actions = {t: 100 * hist(R[t].values, 0.95)[0] for t in tick}

# ---------- 6. Backtesting : fenêtre glissante de 250 séances, prévision pour le lendemain
W = 250; dates = R.index[W:]; prev = {m: {al: [] for al in NIVEAUX} for m in ["Historique", "Normale", "Monte Carlo"]}
rng_bt = np.random.default_rng(7)
for t in range(W, len(R)):
    Rw = R.values[t - W:t]; rw = Rw @ pi
    for al in NIVEAUX:
        prev["Historique"][al].append(hist(rw, al))
        prev["Normale"][al].append(normale(rw, al))
        prev["Monte Carlo"][al].append(monte_carlo(Rw, al, rng=rng_bt)[:2])

# ---------- Complément : volatilité EWMA (RiskMetrics, lambda = 0,94)
LAMBDA = 0.94
s2 = np.var(rp.values[:30]); sig = np.empty(len(rp))
for i in range(len(rp)):
    sig[i] = np.sqrt(s2)                 # volatilité prévue pour le jour i avec l'info jusqu'à i-1
    s2 = LAMBDA * s2 + (1 - LAMBDA) * rp.values[i] ** 2
prev["EWMA normale"] = {al: [] for al in NIVEAUX}; prev["EWMA historique filtrée"] = {al: [] for al in NIVEAUX}
for t in range(W, len(R)):
    z = rp.values[t - W:t] / sig[t - W:t]          # rendements standardisés de la fenêtre
    for al in NIVEAUX:
        q = stats.norm.ppf(al)
        prev["EWMA normale"][al].append((sig[t] * q, sig[t] * stats.norm.pdf(q) / (1 - al)))
        vz, ez = hist(z, al)
        prev["EWMA historique filtrée"][al].append((sig[t] * vz, sig[t] * ez))
perte = -rp.loc[dates].values; T = len(perte)

def kupiec(I, p):
    x = I.sum(); ph = x / len(I)
    l0 = (len(I) - x) * np.log(1 - p) + x * np.log(p)
    l1 = (len(I) - x) * np.log(1 - ph) + (x * np.log(ph) if x > 0 else 0)
    lr = -2 * (l0 - l1); return lr, 1 - stats.chi2.cdf(lr, 1)
def christoffersen(I):
    a, b = I[:-1], I[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    p01 = n01 / (n00 + n01); p11 = n11 / (n10 + n11) if n10 + n11 else 0; p = (n01 + n11) / len(a)
    L = lambda q, k0, k1: (k0 * np.log(1 - q) if k0 else 0) + (k1 * np.log(q) if k1 else 0)
    lr = -2 * (L(p, n00 + n10, n01 + n11) - L(p01, n00, n01) - L(p11, n10, n11))
    return lr, 1 - stats.chi2.cdf(lr, 1), int(n11)
def test_es(L, VaR, ES):
    """McNeil-Frey : les résidus (L-ES)/ES les jours de dépassement doivent être de moyenne nulle.
    Test unilatéral (H1 : ES sous-estimée), p-valeur par bootstrap."""
    I = L > VaR
    if I.sum() < 2: return np.nan, np.nan, np.nan
    e = (L[I] - ES[I]) / ES[I]; t0 = e.mean() / (e.std(ddof=1) / np.sqrt(len(e)))
    c = e - e.mean(); bs = rng_bt.choice(c, (5000, len(c)))
    tb = bs.mean(1) / (bs.std(1, ddof=1) / np.sqrt(len(c)) + 1e-12)
    return float(np.mean(L[I] / ES[I])), float(t0), float(np.mean(tb >= t0))

bt = []
for m in prev:
    for al in NIVEAUX:
        v = np.array(prev[m][al]); VaR, ES = v[:, 0], v[:, 1]; I = (perte > VaR).astype(int)
        lk, pk = kupiec(I, 1 - al); lc, pc, n11 = christoffersen(I)
        lcc = lk + lc; pcc = 1 - stats.chi2.cdf(lcc, 2)
        ratio, tes, pes = test_es(perte, VaR, ES)
        bt.append({"Méthode": m, "Niveau": f"{int(al*100)} %", "Dépassements": int(I.sum()),
                   "Attendus": round(T * (1 - al), 1), "Taux (%)": 100 * I.mean(),
                   "LR Kupiec": lk, "p Kupiec": pk, "LR indép.": lc, "p indép.": pc, "Dépassements consécutifs": n11,
                   "p couverture cond.": pcc, "Perte moy./ES": ratio, "p test ES": pes})
bt = pd.DataFrame(bt); print(bt.round(3).to_string()); bt.to_csv(os.path.join(TAB, "backtesting.csv"), index=False, float_format="%.4f")

# ---------- Figures
plt = style()
fig, ax = plt.subplots(figsize=(8, 4))
x = np.linspace(rp.min() * 100 - 1, rp.max() * 100 + 1, 400)
ax.hist(100 * rp, bins=60, density=True, alpha=0.6, color="#1f4e79", label="Rendements observés")
ax.plot(x, stats.norm.pdf(x, 100 * rp.mean(), 100 * rp.std()), color="#c55a11", lw=2, label="Loi normale ajustée")
for al, ls in zip(NIVEAUX, ["--", ":"]):
    ax.axvline(-100 * res[al]["Historique"][0], color="black", ls=ls, lw=1.2, label=f"− VaR historique {int(al*100)} %")
ax.set_xlabel("Rendement quotidien du portefeuille (%)"); ax.legend(fontsize=8); ax.set_title("Distribution des rendements du portefeuille")
fig.savefig(os.path.join(FIG, "distribution_portefeuille.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
(osm, osr), (pente, orig, _) = stats.probplot(rp.values, dist="norm")
ax.scatter(osm, 100 * osr, s=6, color="#1f4e79"); ax.plot(osm, 100 * (pente * osm + orig), color="#c55a11")
ax.set_xlabel("Quantiles théoriques N(0,1)"); ax.set_ylabel("Quantiles observés (%)"); ax.set_title("QQ-plot contre la loi normale")
fig.savefig(os.path.join(FIG, "qqplot.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(-100 * sims, bins=80, color="#7f7f7f", alpha=0.7, density=True, label="Pertes simulées (10 000 scénarios)")
for al, col in zip(NIVEAUX, ["#1f4e79", "#c55a11"]):
    v, e = res[al]["Monte Carlo"]
    ax.axvline(100 * v, color=col, lw=1.5, label=f"VaR {int(al*100)} % = {100*v:.2f} %")
    ax.axvline(100 * e, color=col, lw=1.5, ls="--", label=f"ES {int(al*100)} % = {100*e:.2f} %")
ax.set_xlabel("Perte quotidienne (%)"); ax.legend(fontsize=8); ax.set_title("Distribution simulée des pertes (Monte Carlo)")
fig.savefig(os.path.join(FIG, "pertes_monte_carlo.png")); plt.close(fig)

fig, axs = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
for ax, al in zip(axs, NIVEAUX):
    ax.plot(dates, 100 * perte, color="lightgrey", lw=0.8, label="Perte réalisée")
    for m, col in zip(["Historique", "Normale", "Monte Carlo", "EWMA historique filtrée"], ["#1f4e79", "#c55a11", "green", "purple"]):
        ax.plot(dates, 100 * np.array(prev[m][al])[:, 0], color=col, lw=1, label=f"VaR {m}")
    v = np.array(prev["Historique"][al])[:, 0]; I = perte > v
    ax.scatter(dates[I], 100 * perte[I], color="red", s=12, zorder=4, label="Dépassement (historique)")
    ax.set_ylabel("Perte (%)"); ax.set_title(f"Backtesting de la VaR à {int(al*100)} % (fenêtre glissante de 250 séances)")
axs[0].legend(fontsize=7, ncol=3)
fig.savefig(os.path.join(FIG, "backtesting.png")); plt.close(fig)

sauver_json("var_es.json", {"portefeuille": PORTEF, "caracteristiques": car, "valeur": VALEUR,
    "mc_stabilite": mc_stab, "var95_actions_hist": var_actions, "backtest_T": T,
    "vol_fenetre1": float(rp.values[:W].std()), "vol_apres": float(rp.values[W:].std()), "backtest_debut": str(dates[0].date()), "backtest_fin": str(dates[-1].date())})
