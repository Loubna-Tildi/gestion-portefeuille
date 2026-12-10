"""Partie 1.2 : analyse statistique des 10 actions."""
import os
import numpy as np
import pandas as pd
from scipy import stats
from commun import *

R = charger_rendements()
plt = style()

mu = R.mean(); var = R.var(ddof=1); sd = R.std(ddof=1)
tab = pd.DataFrame({
    "Rendement moyen quotidien (%)": 100 * mu,
    "Variance quotidienne (x1e-4)": 1e4 * var,
    "Écart-type quotidien (%)": 100 * sd,
    "Rendement annualisé (%)": 100 * mu * JOURS,
    "Volatilité annualisée (%)": 100 * sd * np.sqrt(JOURS),
    "Asymétrie": R.skew(),
    "Kurtosis excédentaire": R.kurt(),
    "Min (%)": 100 * R.min(), "Max (%)": 100 * R.max(),
    "p-valeur Jarque-Bera": [stats.jarque_bera(R[c]).pvalue for c in R],
})
tab.to_csv(os.path.join(TAB, "statistiques.csv"), float_format="%.6f")
print(tab.round(3).to_string())

S = R.cov(); C = R.corr()
S.to_csv(os.path.join(TAB, "covariance.csv"), float_format="%.8e")
C.to_csv(os.path.join(TAB, "correlation.csv"), float_format="%.4f")
print("\nCorrélations :\n", C.round(2).to_string())
tri = C.where(np.triu(np.ones(C.shape, bool), 1)).stack().dropna().sort_values()
print("\nPlus faibles :", tri.head(5).round(3).to_dict())
print("Plus fortes :", tri.tail(5).round(3).to_dict())
print("Corrélation moyenne :", round(tri.mean(), 3))

# Figures
prix = pd.read_csv(os.path.join(RACINE, "donnees", "prix_alignes.csv"), index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(8, 4))
(100 * prix / prix.iloc[0]).plot(ax=ax, lw=1)
ax.set_ylabel("Base 100"); ax.set_xlabel(""); ax.legend(ncol=5, fontsize=8)
ax.set_title("Évolution des cours (base 100 au 23/11/2023)")
fig.savefig(os.path.join(FIG, "cours_base100.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(10)); ax.set_xticklabels(C.columns, rotation=45)
ax.set_yticks(range(10)); ax.set_yticklabels(C.columns); ax.grid(False)
for i in range(10):
    for j in range(10):
        ax.text(j, i, f"{C.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(C.iloc[i, j]) > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Matrice de corrélation des rendements quotidiens")
fig.savefig(os.path.join(FIG, "correlation.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(100 * sd * np.sqrt(JOURS), 100 * mu * JOURS, color="#1f4e79")
for t in R.columns:
    ax.annotate(t, (100 * sd[t] * np.sqrt(JOURS), 100 * mu[t] * JOURS), xytext=(4, 3), textcoords="offset points", fontsize=8)
ax.set_xlabel("Volatilité annualisée (%)"); ax.set_ylabel("Rendement annualisé (%)")
ax.set_title("Rendement et risque des 10 actions")
fig.savefig(os.path.join(FIG, "rendement_risque_actions.png")); plt.close(fig)
