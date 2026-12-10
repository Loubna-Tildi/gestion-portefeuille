"""Fonctions et paramètres communs aux scripts."""
import os, json
import numpy as np
import pandas as pd

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(RACINE, "resultats", "figures")
TAB = os.path.join(RACINE, "resultats", "tableaux")
JOURS = 252                      # séances par an
RF_ANNUEL = 0.02411               # Bons du Trésor 52 semaines (BAM, taux moyen pondéré, adjudication du 17/11/2026)
RF = RF_ANNUEL / JOURS           # taux sans risque quotidien

NOMS = {"ATW": "Attijariwafa Bank", "BCP": "Banque Centrale Populaire", "IAM": "Maroc Telecom",
        "TGC": "TGCC", "LHM": "Holcim Maroc", "MSA": "Marsa Maroc", "MNG": "Managem",
        "TQM": "Taqa Morocco", "CSR": "Cosumar", "LBV": "Label'Vie"}

def charger_rendements():
    return pd.read_csv(os.path.join(RACINE, "donnees", "rendements.csv"), index_col=0, parse_dates=True)

def sauver_json(nom, obj):
    with open(os.path.join(RACINE, "resultats", nom), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def charger_json(nom):
    with open(os.path.join(RACINE, "resultats", nom), encoding="utf-8") as f:
        return json.load(f)

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3})
    return plt
