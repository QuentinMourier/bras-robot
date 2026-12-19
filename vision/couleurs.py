"""Couleurs de la scène, distinguées quelle que soit la lumière.

Les seuils HSV fixes confondaient le capuchon rose avec les cases foncées du
damier (teintes 160-165 contre 176-179, marge de 8 : le capuchon au-dessus de
a8 se fondait dans la case, 16 décembre 2026) et dépendaient de la lumière.

Ici chaque pixel est rapporté à une référence prise dans la même image (la
médiane des cases claires du damier) : log(BGR + 4) - log(référence + 4). Une
lumière plus forte ou plus faible, ou plus chaude, multiplie pixel et
référence du même facteur par canal : le rapport ne bouge pas. Chaque classe
(case claire, case foncée, pièce noire, pièce blanche, capuchons rose et vert,
bras, fond : tout ce qui est hors du damier) est une ou plusieurs gaussiennes
dans cet espace, apprise sur des pixels
étiquetés par la géométrie (couleurs.json). Un pixel va à la classe la plus
vraisemblable, et à aucune s'il est à plus de REJET écarts-types d'elle.

Testé sur des photos non apprises, luminosité x0,5 à x1,5 : pièces noires
98 à 99 %, blanches 99 %, capuchons vert 95 %, rose 92 % (le reste « fond »,
jamais une autre couleur) ; fond pris pour un capuchon : 0,1 % au plus ;
cases prises pour une pièce noire : 0,6 % (pixels isolés, effacés par
l'ouverture).
"""
import json
from pathlib import Path

import numpy as np

FICHIER = Path(__file__).resolve().parent.parent / "couleurs.json"
REJET = 4.0             # écarts-types (distance de Mahalanobis)
_PAS = 4                # table de correspondance : 64 niveaux par canal


class Couleurs:
    def __init__(self, fichier: Path = FICHIER):
        donnees = json.loads(Path(fichier).read_text(encoding="utf-8"))
        self.noms = list(donnees["classes"])
        # Composantes (numéro de classe, moyenne, covariance inverse,
        # log du déterminant) : une classe peut en avoir plusieurs (le bras
        # au soleil et à l'ombre, le fond fait de tout le reste).
        self._composantes = []
        for i, liste in enumerate(donnees["classes"].values()):
            for c in liste:
                cov = np.array(c["covariance"], float)
                self._composantes.append((i + 1, np.array(c["moyenne"], float),
                                          np.linalg.inv(cov),
                                          float(np.log(np.linalg.det(cov)))))
        self._tables = {}

    def numero(self, nom: str) -> int:
        return self.noms.index(nom) + 1

    def _table(self, reference) -> np.ndarray:
        # Référence arrondie à 3 % près (bien moins que l'écart-type des
        # classes, 13 % au moins) : la table resservira d'une photo à l'autre.
        cle = tuple(int(round(np.log(c + 4.0) / 0.03)) for c in reference)
        if cle not in self._tables:
            niveaux = np.arange(_PAS // 2, 256, _PAS, dtype=float)
            b, g, r = np.meshgrid(niveaux, niveaux, niveaux, indexing="ij")
            px = np.stack([b.ravel(), g.ravel(), r.ravel()], 1)
            f = np.log(px + 4.0) - np.array(cle, float) * 0.03
            meilleur = np.full(len(f), np.inf)
            classe = np.zeros(len(f), np.uint8)
            mahal = np.zeros(len(f))
            for numero, m, ci, logdet in self._composantes:
                x = f - m
                d2 = np.einsum("ij,jk,ik->i", x, ci, x)
                score = d2 + logdet
                mieux = score < meilleur
                meilleur[mieux], classe[mieux], mahal[mieux] = \
                    score[mieux], numero, d2[mieux]
            classe[mahal > REJET ** 2] = 0
            if len(self._tables) > 32:
                self._tables.clear()
            self._tables[cle] = classe
        return self._tables[cle]

    def etiquettes(self, image, reference) -> np.ndarray:
        """Numéro de classe de chaque pixel (0 : aucune ; voir `numero`)."""
        q = (image >> 2).astype(np.int32)
        indice = (q[..., 0] << 12) | (q[..., 1] << 6) | q[..., 2]
        return self._table(reference)[indice]
