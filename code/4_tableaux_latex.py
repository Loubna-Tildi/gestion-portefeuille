"""Génère les tableaux LaTeX et les valeurs citées dans le rapport, à partir des résultats."""
import os
import numpy as np
import pandas as pd
from commun import *

def f(x, k=2):
    s = f"{x:,.{k}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "$-$") if s.startswith("-") else s
def ecrire(nom, txt):
    with open(os.path.join(TAB, nom), "w", encoding="utf-8") as fh: fh.write(txt)

tick = list(NOMS)
SECT = {"ATW": "Banque", "BCP": "Banque", "IAM": "Télécommunications", "TGC": "BTP",
        "LHM": "Matériaux de construction", "MSA": "Services portuaires", "MNG": "Mines",
        "TQM": "Énergie (électricité)", "CSR": "Agroalimentaire", "LBV": "Grande distribution"}

# Tableau 1 : entreprises
L = []
for t in tick:
    d = pd.read_csv(os.path.join(RACINE, "donnees", "cours_bruts", f"{t}.csv"), sep=";", encoding="utf-8-sig")
    L.append(f"{t} & {NOMS[t]} & {SECT[t]} & {f(float(d['Capitalisation'][0]) / 1e9, 1)} & {f(float(d['Dernier Cours'][0]), 2)} \\\\")
ecrire("t_entreprises.tex", "\n".join(L))

# Tableau 2 : statistiques
st = pd.read_csv(os.path.join(TAB, "statistiques.csv"), index_col=0)
L = [f"{t} & {f(r.iloc[0], 3)} & {f(r.iloc[1], 3)} & {f(r.iloc[2], 3)} & {f(r.iloc[3], 1)} & {f(r.iloc[4], 1)} & {f(r.iloc[5], 2)} & {f(r.iloc[6], 2)} \\\\"
     for t, r in st.iterrows()]
ecrire("t_statistiques.tex", "\n".join(L))

# Tableau 3 : covariance (x 1e-4)
S = pd.read_csv(os.path.join(TAB, "covariance.csv"), index_col=0) * 1e4
L = [f"{t} & " + " & ".join(f(v, 3) for v in r) + " \\\\" for t, r in S.iterrows()]
ecrire("t_covariance.tex", "\n".join(L))

# Tableau 4 : poids
P = pd.read_csv(os.path.join(TAB, "poids.csv"), index_col=0)
L = [f"{t} & " + " & ".join(f(v, 2) for v in r) + " \\\\" for t, r in P.iterrows()]
L.append("\\midrule Somme & " + " & ".join(f(v, 0) for v in P.sum()) + " \\\\")
ecrire("t_poids.tex", "\n".join(L))

# Tableau 5 : performances
pf = pd.read_csv(os.path.join(TAB, "performances.csv"), index_col=0)
L = [f"{k} & {f(r.iloc[0], 3)} & {f(r.iloc[1], 3)} & {f(r.iloc[2], 2)} & {f(r.iloc[3], 2)} & {f(r.iloc[4], 2)} \\\\" for k, r in pf.iterrows()]
ecrire("t_performances.tex", "\n".join(L))

# Tableau 7 : VaR / ES
v = pd.read_csv(os.path.join(TAB, "var_es.csv"), index_col=[0, 1])
L = []
for m in ["Historique", "Normale", "Monte Carlo"]:
    r95, r99 = v.loc[(m, "95 %")], v.loc[(m, "99 %")]
    L.append(f"{m} & {f(r95['VaR (%)'], 3)} & {f(r95['ES (%)'], 3)} & {f(r99['VaR (%)'], 3)} & {f(r99['ES (%)'], 3)} \\\\")
ecrire("t_var_pct.tex", "\n".join(L))
L = []
for m in ["Historique", "Normale", "Monte Carlo"]:
    r95, r99 = v.loc[(m, "95 %")], v.loc[(m, "99 %")]
    L.append(f"{m} & {f(r95['VaR (MAD)'], 0)} & {f(r95['ES (MAD)'], 0)} & {f(r99['VaR (MAD)'], 0)} & {f(r99['ES (MAD)'], 0)} \\\\")
ecrire("t_var_mad.tex", "\n".join(L))

# Tableau 8 : backtesting
bt = pd.read_csv(os.path.join(TAB, "backtesting.csv"))
L = []; prec = None
for _, r in bt.iterrows():
    ok = r["p Kupiec"] > 0.05 and r["p indép."] > 0.05
    oke = r["p test ES"] > 0.05
    if prec is not None and r["Méthode"] != prec: L.append("\\midrule")
    nom = r["Méthode"] if r["Méthode"] != prec else ""
    L.append(f"{nom} & {r['Niveau'].replace(' %', '~\\%')} & {int(r['Dépassements'])} / {f(r['Attendus'], 1)} & {f(r['p Kupiec'], 3)} & {f(r['p indép.'], 3)} & "
             f"{f(r['p couverture cond.'], 3)} & {'Validée' if ok else '\\textbf{Rejetée}'} & {f(r['Perte moy./ES'], 2)} & {f(r['p test ES'], 3)} & "
             f"{'Validée' if oke else '\\textbf{Rejetée}'} \\\\")
    prec = r["Méthode"]
ecrire("t_backtesting.tex", "\n".join(L))

# Valeurs citées dans le texte
mk = charger_json("markowitz.json"); ve = charger_json("var_es.json"); c = ve["caracteristiques"]
pfr = pf.to_dict("index")
def g(port, col): return pfr[port][col]
M = {
 "Ca": f"{mk['a']:.4e}".replace(".", ","), "Cb": f(mk["b"], 4), "Cc": f(mk["c"], 2), "Cd": f(mk["d"], 2),
 "VolLimite": f(mk["vol_limite"], 2), "VolMoyActions": f(mk["vol_moy_actions"], 2),
 "VolUne": f(mk["diversification"][0], 2), "VolDix": f(mk["diversification"][-1], 2),
 "RendEq": f(g("Équipondéré", "Rendement annualisé (%)")), "VolEq": f(g("Équipondéré", "Volatilité annualisée (%)")),
 "ShEq": f(g("Équipondéré", "Sharpe annualisé")),
 "RendPVM": f(g("PVM (avec VAD)", "Rendement annualisé (%)")), "VolPVM": f(g("PVM (avec VAD)", "Volatilité annualisée (%)")),
 "RendPVMp": f(g("PVM (sans VAD)", "Rendement annualisé (%)")), "VolPVMp": f(g("PVM (sans VAD)", "Volatilité annualisée (%)")),
 "ShPVMp": f(g("PVM (sans VAD)", "Sharpe annualisé")),
 "RendTan": f(g("Tangent (avec VAD)", "Rendement annualisé (%)")), "VolTan": f(g("Tangent (avec VAD)", "Volatilité annualisée (%)")),
 "ShTan": f(g("Tangent (avec VAD)", "Sharpe annualisé")),
 "RendTanp": f(g("Tangent (sans VAD)", "Rendement annualisé (%)")), "VolTanp": f(g("Tangent (sans VAD)", "Volatilité annualisée (%)")),
 "ShTanp": f(g("Tangent (sans VAD)", "Sharpe annualisé")),
 "PMoy": f(100 * c["moyenne_q"], 3), "PSd": f(100 * c["ecart_type_q"], 3), "PSkew": f(c["asymetrie"], 3),
 "PKurt": f(c["kurtosis_exc"], 2), "PMin": f(100 * c["min"], 2), "PMax": f(100 * c["max"], 2),
 "PCum": f(100 * c["rend_cumule"], 2), "BTn": str(ve["backtest_T"]),
 "VolAvant": f(100 * ve["vol_fenetre1"], 2), "VolApres": f(100 * ve["vol_apres"], 2),
 "McSdVarNf": f(ve["mc_stabilite"]["ecart_type"][0], 3), "McSdVarNn": f(ve["mc_stabilite"]["ecart_type"][2], 3),
 "VarAtwSeule": f(ve["var95_actions_hist"]["ATW"], 2), "VarMngSeule": f(ve["var95_actions_hist"]["MNG"], 2),
}
ecrire("valeurs.tex", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
print("Tableaux et valeurs générés.")

# --- Tableaux dans l'ordre de l'énoncé
def poids_tab(cols, nom):
    L = [f"{t} & " + " & ".join(f(P.loc[t, c], 2) for c in cols) + " \\\\" for t in P.index]
    L.append("\\midrule Somme & " + " & ".join(f(P[c].sum(), 0) for c in cols) + " \\\\")
    ecrire(nom, "\n".join(L))
poids_tab(["PVM (avec VAD)", "PVM (sans VAD)"], "t_poids_pvm.tex")
poids_tab(["Tangent (avec VAD)", "Tangent (sans VAD)"], "t_poids_tan.tex")
poids_tab(["Équipondéré", "PVM (sans VAD)", "Tangent (sans VAD)"], "t_poids_comp.tex")
def perf_tab(ports, nom):
    ecrire(nom, "\n".join(f"{k} & {f(pf.loc[k].iloc[0], 3)} & {f(pf.loc[k].iloc[1], 3)} & {f(pf.loc[k].iloc[2], 2)} & {f(pf.loc[k].iloc[3], 2)} & {f(pf.loc[k].iloc[4], 2)} \\\\" for k in ports))
perf_tab(["PVM (avec VAD)", "PVM (sans VAD)"], "t_perf_pvm.tex")
perf_tab(["Tangent (avec VAD)", "Tangent (sans VAD)"], "t_perf_tan.tex")
perf_tab(["Équipondéré", "PVM (avec VAD)", "PVM (sans VAD)", "Tangent (avec VAD)", "Tangent (sans VAD)"], "t_perf_comp.tex")
for m, nom in [("Historique", "hist"), ("Normale", "norm"), ("Monte Carlo", "mc")]:
    L = []
    for mes in ["VaR", "ES"]:
        r95, r99 = v.loc[(m, "95 %")], v.loc[(m, "99 %")]
        L.append(f"{mes} & {f(r95[mes + ' (%)'], 3)} & {f(r95[mes + ' (MAD)'], 0)} & {f(r99[mes + ' (%)'], 3)} & {f(r99[mes + ' (MAD)'], 0)} \\\\")
    ecrire(f"t_{nom}.tex", "\n".join(L))
print("Tableaux par question générés.")
