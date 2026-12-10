# Optimisation de portefeuille et mesure du risque — Bourse de Casablanca

Projet du module *Gestion de portefeuille et mesure des risques* (ENSA Agadir, filière Finance et Ingénierie Décisionnelle, 2026-2027).

**Rapport :** [docs/rapport_gestion_portefeuille.pdf](docs/rapport_gestion_portefeuille.pdf)

## Contenu du projet
- Portefeuille de 10 actions cotées à la Bourse de Casablanca (ATW, BCP, IAM, TGC, LHM, MSA, MNG, TQM, CSR, LBV), cours quotidiens du 23/11/2023 au 20/11/2026 (735 séances).
- Modèle de Markowitz : portefeuille de variance minimale, frontière efficiente, portefeuille tangent et Capital Market Line, avec et sans vente à découvert ; effet de la diversification.
- Mesure du risque : Value-at-Risk et Expected Shortfall (historique, normale, Monte Carlo).
- Backtesting glissant sur 484 séances (tests de Kupiec et de Christoffersen) et piste d'amélioration par simulation historique filtrée (EWMA).

## Organisation
- `docs/` : le rapport (PDF)
- `code/` : scripts Python
- `donnees/cours_bruts/` : fichiers téléchargés sur casablanca-bourse.com
- `donnees/prix_alignes.csv`, `donnees/rendements.csv` : données préparées
- `resultats/` : figures, tableaux (CSV et LaTeX) et résultats (JSON)

## Reproduire les résultats
Depuis le dossier `code/`, avec Python 3 (numpy, pandas, scipy, matplotlib) :

    python 0_preparation.py      # correction Managem (division du nominal par 10 le 27/07/2026), rendements
    python 1_statistiques.py     # statistiques, covariance, corrélation
    python 2_markowitz.py        # PVM, frontière, tangent, CML, diversification
    python 3_var_es.py           # VaR et ES (historique, normale, Monte Carlo), backtesting
    python 4_tableaux_latex.py   # tableaux et valeurs du rapport

`python verifier_donnees.py ../donnees/cours_bruts` contrôle les fichiers bruts (dates, valeurs manquantes, gros mouvements).

## Paramètres
- Taux sans risque : bons du Trésor 52 semaines, 2,411 % (taux moyen pondéré de l'adjudication du 17/11/2026, Bank Al-Maghrib)
- 252 séances par an ; rendements arithmétiques
- VaR / ES : portefeuille de variance minimale sans vente à découvert, 1 000 000 MAD
- Monte Carlo : 10 000 scénarios, graine fixe (résultats reproductibles)
- Backtesting : fenêtre glissante de 250 séances, 484 jours de test

Auteure : Loubna Tildi
