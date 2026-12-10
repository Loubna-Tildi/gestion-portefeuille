"""Étape 0 : lecture des cours bruts (Bourse de Casablanca), corrections, alignement.
Sorties : donnees/prix_alignes.csv, donnees/rendements.csv
"""
import glob, os
import numpy as np
import pandas as pd

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRUTS = os.path.join(RACINE, "donnees", "cours_bruts")
ORDRE = ["ATW", "BCP", "IAM", "TGC", "LHM", "MSA", "MNG", "TQM", "CSR", "LBV"]

prix = {}
for tk in ORDRE:
    df = pd.read_csv(os.path.join(BRUTS, f"{tk}.csv"), sep=";", encoding="utf-8-sig")
    df["Séance"] = pd.to_datetime(df["Séance"], dayfirst=True)
    df = df.sort_values("Séance").set_index("Séance")
    p = pd.to_numeric(df["Dernier Cours"], errors="coerce")
    manquants = p[p.isna()].index
    if len(manquants):
        print(f"{tk}: séances sans cotation -> report du dernier cours : {[d.date() for d in manquants]}")
    p = p.ffill()
    prix[tk] = p

prix = pd.DataFrame(prix)

# Managem : division du nominal 1 pour 10 le 27/07/2026 (12 500 MAD -> ~1 364 MAD)
date_split = pd.Timestamp("2026-07-27")
avant = prix.index < date_split
print("MNG avant ajustement, veille et jour du split :",
      prix.loc[prix.index[avant][-1], "MNG"], prix.loc[date_split, "MNG"])
prix.loc[avant, "MNG"] = prix.loc[avant, "MNG"] / 10

assert prix.isna().sum().sum() == 0
prix.index.name = "Date"
prix.to_csv(os.path.join(RACINE, "donnees", "prix_alignes.csv"), float_format="%.4f")

# Rendements arithmétiques quotidiens R_t = P_t / P_{t-1} - 1
R = prix.pct_change().dropna()
R.to_csv(os.path.join(RACINE, "donnees", "rendements.csv"), float_format="%.8f")
print(f"{len(prix)} séances, {len(R)} rendements, du {prix.index[0].date()} au {prix.index[-1].date()}")
print("Plus grands mouvements absolus :")
print(R.abs().max().round(4).to_string())
