"""Le damier et les pièces, vus par la caméra.

    python -m apps.echecs --caler     # damier vide : recaler la grille
    python -m apps.echecs --lister    # pièces vues

La grille des 64 cases est calée sur les coins du damier, en pixels (calage
enregistré dans plateau.json, damier vide). Les pièces se repèrent à leur
couleur ; le bas de leur tache donne leur pied, sur le plateau. Prendre et
poser : apps.manipulation (une partie : apps.partie ; un coup seul :
python -m apps.partie --deplacer e7e5).
"""

import argparse
import json
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np

import vision.objets as objets
from apps.suivi import Application
from materiel.approche import aller_au_repos_asservi
from vision.etalonnage_3d import pixel_vers_point, point_vers_pixel

# Coins des 64 cases en pixels : haut-gauche, haut-droit, bas-gauche,
# bas-droit (colonnes H à A de gauche à droite, rangées 1 à 8 du fond vers la
# caméra). Valeur de secours : la grille est recalée à chaque photo, voir
# coins_du_damier.
COINS_PX = ((425, 336), (805, 356), (305, 682), (854, 712))
# Libellés le long du bord du haut (de gauche à droite) et du bord gauche (de
# haut en bas), vus de la caméra. Le 1er décembre 2026, le damier a été tourné
# d'un quart de tour : chiffres en haut, lettres à gauche.
BORD_HAUT = "87654321"
BORD_GAUCHE = "HGFEDCBA"
COLONNES = "ABCDEFGH"
RANGEES = "12345678"
Z_PLATEAU_M = 0.002
ACCORD_COINS_PX = 15
VUE_DESSUS_M = (0.08, 0.58, -0.32, 0.22)   # x min, x max, y min, y max
PAS_DESSUS_M = 0.001

# Repérage des pièces à la couleur : vision.couleurs (Echecs.masques).
AIRE_PIECE_MIN_PX = 150
# On ne garde que ce qui a la taille d'une pièce.
HAUTEUR_PIECE_M = (0.02, 0.10)
RAYON_PIECE_MAX_M = 0.025
DOUBLON_M = 0.02

# Position d'une pièce par ajustement de sa silhouette (Echecs.ajuster_piece) :
# socle puis corps (rayon, bas, haut ; haut None = sommet de la pièce).
# Rayons ajustés sur 9 pions vus (16 décembre 2026) : le dessin plus gros
# débordait de la tache et glissait.
PROFIL_AJUSTEMENT = ((0.007, 0.0, 0.010), (0.005, 0.010, None))
_ANGLES = np.linspace(0, 2 * np.pi, 20, endpoint=False)
AJUSTEMENT_MARGE_PX = 30
AJUSTEMENT_RAPPEL_M = 0.1
# Bras vu dans l'image (Echecs.masque_bras) : maillons (servos de 24 mm de
# section, plus les palonniers), et pince par ses capsules de collision.
RAYON_BRAS_IMAGE_M = 0.03
MARGE_BRAS_IMAGE_M = 0.004
AJUSTEMENT_PAS = ((0.003, 0.027), (0.001, 0.003), (0.0005, 0.001))
# Pince retrouvée sur l'image (Echecs.ajuster_pince) : doigts et capuchons.
PINCE_MARGE_PX = 70
PINCE_BOUT_DOIGT_M = 0.02    # bas du doigt dessiné au-dessus du capuchon
PINCE_RAPPEL_M = 0.2         # tout le dessin par 20 cm : le bras est souvent à 1 cm de ses codeurs
PINCE_POIDS_CAPUCHON = 2     # un pixel de capuchon vaut 3 pixels de doigt
RAYON_CAPUCHON_IMAGE_M = 0.0045
PINCE_DEMI_LARGEUR_M = 0.004   # + le rayon : 17 mm de large en tout
PROCHE_CASE_M = 0.028      # demi-diagonale de case (26 mm) : pièce entre 4 cases encore vue
MARGE_DAMIER_M = 0.01      # Plateau.contient : le damier, plus ce bord
# Le pied vu est le bord de la tache côté caméra : le centre du pied est un
# rayon plus loin.
RAYON_PIED_M = 0.011
IMAGES_VUES = 4
# Pieds d'une tache : les bosses de son bord bas (côté caméra). Deux pièces
# voisines se fondent souvent en une seule tache (d8-e8 ou g8-h8 au départ,
# un cavalier poussé contre une tour) : chacune y laisse sa bosse, on en
# tire un pied par pièce. Avant, une tache donnait un seul pied, son point
# le plus bas : l'autre pièce n'était pas vue, ou vue à 40 mm de sa place.
PIED_LARGEUR_M = 0.024
PIED_SAILLIE_PX = 3.0
# Pièce attendue mais pas vue à part (son pied ne fait pas bosse : une
# voisine plus proche de la caméra la chevauche, roi e8 derrière la dame
# d8) : on cherche le bord avant de son pied, demi-cercle entre la pièce
# (au-dedans) et le damier (au-dehors), décalé de BORD_RECHERCHE_M au plus.
BORD_RECHERCHE_M = 0.022
BORD_PAS_M = 0.001
BORD_ECART_M = 0.003          # points pris à ça de part et d'autre du bord
BORD_DEMI_ANGLE_DEG = 75.0
BORD_SCORE_MIN = 0.7          # rangée de pièces alignées sur l'axe de la caméra : 0,5-0,67, faux
# Pied caché : la pièce se repère au haut de sa tête (pion : ronde, 12 mm).
RAYON_TETE_PION_M = 0.006
TETE_SCORE_MIN = 0.8


def _vue_de_dessus(image, modele):
    """L'image ramenée sur le plan du damier, 1 pixel = PAS_DESSUS_M ; le
    pixel (ligne i, colonne j) est le point (X0 + j·pas, Y1 − i·pas)."""
    import cv2

    xs = np.arange(VUE_DESSUS_M[0], VUE_DESSUS_M[1], PAS_DESSUS_M)
    ys = np.arange(VUE_DESSUS_M[3], VUE_DESSUS_M[2], -PAS_DESSUS_M)
    gx, gy = np.meshgrid(xs, ys)
    points = np.stack([gx.ravel(), gy.ravel(),
                       np.full(gx.size, Z_PLATEAU_M)], axis=1)
    R, _ = cv2.Rodrigues(np.asarray(modele["rvec"], float))
    pixels, _ = cv2.projectPoints(points, R,
                                  np.asarray(modele["tvec"], float).reshape(3),
                                  np.asarray(modele["K"], float),
                                  np.asarray(modele["dist"], float))
    pixels = pixels.reshape(gx.shape + (2,)).astype(np.float32)
    return cv2.remap(image, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR)


def _coins_interieurs(image):
    """Les 7 × 7 coins intérieurs (49, 2) en pixels de `image`, ou None."""
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    canaux = (image[:, :, 1], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
              image[:, :, 0], 255 - hsv[:, :, 1])
    for canal in canaux:
        for clip in (3.0, 2.0, 5.0):
            trouve, coins = cv2.findChessboardCornersSB(
                cv2.createCLAHE(clip, (8, 8)).apply(canal), (7, 7),
                flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
            if trouve:
                return coins.reshape(-1, 2)
    return None


def _decalage(image, H):
    """(di, dj) dans {-1, 0, 1}² : où sont vraiment les 8 × 8 cases.

    OpenCV peut prendre la bordure imprimée, rouge foncé, pour une rangée de
    cases : le 2 décembre 2026, la grille trouvée était décalée d'une colonne
    (E1 calculé 4 cm trop loin, pièce posée à cheval sur deux cases). Le bon
    calage est celui où l'intérieur alterne clair et foncé et où la bande
    qui l'entoure, la bordure, n'alterne pas.
    """
    import cv2

    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    centres = np.array([(a + 0.5, b + 0.5) for b in range(-2, 10)
                        for a in range(-2, 10)], np.float32)
    pixels = cv2.perspectiveTransform(centres[None], H)[0]
    clarte = {}
    for (a, b), (u, v) in zip(centres - 0.5, pixels):
        u, v = int(round(u)), int(round(v))
        if 3 <= u < gris.shape[1] - 3 and 3 <= v < gris.shape[0] - 3:
            clarte[(int(a), int(b))] = gris[v - 3:v + 4, u - 3:u + 4].mean()

    def contraste(a, b):
        """Clarté de la case moins celle de ses voisines, ou None."""
        voisines = [clarte[v] for v in ((a - 1, b), (a + 1, b), (a, b - 1),
                                        (a, b + 1)) if v in clarte]
        if (a, b) not in clarte or len(voisines) < 2:
            return None
        return clarte[(a, b)] - np.mean(voisines)

    def accord(cases, parite):
        """Part des cases plus claires ou plus foncées que leurs voisines
        comme le veut un damier de cette parité."""
        signes = [np.sign(c) * parite * (-1) ** (a + b) for a, b in cases
                  if (c := contraste(a, b)) is not None]
        return np.mean([s > 0 for s in signes]) if signes else 0.5

    meilleur, retenu = -np.inf, (0, 0)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            dedans = [(a, b) for a in range(di, di + 8)
                      for b in range(dj, dj + 8)]
            tour = [(a, b) for a in range(di - 1, di + 9)
                    for b in range(dj - 1, dj + 9)
                    if a in (di - 1, di + 8) or b in (dj - 1, dj + 8)]
            parite = 1 if accord(dedans, 1) >= 0.5 else -1
            note = accord(dedans, parite) - accord(tour, parite)
            if note > meilleur:
                meilleur, retenu = note, (di, dj)
    return retenu


def coins_du_damier(image, modele=None):
    """Coins extérieurs des 64 cases en pixels (haut-gauche, haut-droit,
    bas-gauche, bas-droit), ou None si le damier n'est pas trouvé.

    OpenCV cherche les 7 × 7 coins intérieurs, sur le vert renforcé (CLAHE) :
    en niveaux de gris bruts, cases claires et foncées, toutes deux rousses,
    se distinguent trop peu, et les pièces en cachent une partie. Une
    homographie prolonge la grille d'une case de chaque côté.
    """
    import cv2

    # Selon la lumière, un prétraitement réussit là où l'autre échoue (1er
    # décembre 2026, plus sombre : vert renforcé seul en échec). Damier vu
    # très en biais (tourné, rapproché du bras) : on le cherche aussi sur la
    # vue de dessus, où il redevient carré, et l'on ramène ses coins dans
    # l'image.
    coins = _coins_interieurs(image)
    if coins is None and modele is not None:
        dessus = _coins_interieurs(_vue_de_dessus(image, modele))
        if dessus is not None:
            coins = np.array([point_vers_pixel(
                VUE_DESSUS_M[0] + j * PAS_DESSUS_M,
                VUE_DESSUS_M[3] - i * PAS_DESSUS_M, Z_PLATEAU_M, modele)
                for j, i in dessus], np.float32)
    if coins is None:
        return None
    ideal = np.array([(i + 1, j + 1) for j in range(7) for i in range(7)],
                     np.float32)
    H, _ = cv2.findHomography(ideal, coins)
    di, dj = _decalage(image, H)
    bords = cv2.perspectiveTransform(
        np.array([[(di, dj), (di + 8, dj), (di, dj + 8), (di + 8, dj + 8)]],
                 np.float32), H)[0]
    # L'ordre rendu par OpenCV dépend de l'image : on le refait d'après la
    # position à l'écran.
    hauts = sorted(bords, key=lambda p: p[1])
    haut = sorted(hauts[:2], key=lambda p: p[0])
    bas = sorted(hauts[2:], key=lambda p: p[0])
    return tuple(tuple(map(float, p)) for p in (*haut, *bas))


@dataclass
class Piece:
    couleur: str
    x: float
    y: float
    hauteur: float
    rayon: float
    # Centre estimé depuis le pied seul (bas de la tache, côté caméra) : la
    # pince noire au-dessus d'une pièce noire fond les deux taches et décale
    # le centre, pas le pied (g8, 2 décembre 2026 : 26 mm lus, 0 réel).
    par_le_pied: tuple = None


FICHIER_CALAGE = Path(__file__).resolve().parent.parent / "plateau.json"


def calage_enregistre():
    """Coins du damier enregistrés (pixels), ou None."""
    try:
        return tuple(map(tuple, json.loads(
            FICHIER_CALAGE.read_text(encoding="utf-8"))["coins_px"]))
    except (FileNotFoundError, KeyError, ValueError):
        return None


def enregistrer_calage(coins) -> None:
    FICHIER_CALAGE.write_text(json.dumps(
        {"date": time.strftime("%Y-%m-%d %H:%M:%S"),
         "note": "coins des 64 cases (haut-gauche, haut-droit, bas-gauche, "
                 "bas-droit), pixels ; à refaire damier vide s'il bouge",
         "coins_px": [[round(float(u), 1), round(float(v), 1)]
                      for u, v in coins]}, indent=2) + "\n", encoding="utf-8")


class Plateau:
    """Correspondance entre noms de case et points (x, y) du repère du bras."""

    def __init__(self, modele, coins_px=COINS_PX):
        self.modele = modele
        self.caler(coins_px)

    def caler(self, coins_px) -> None:
        self.coins_px = coins_px
        self.coins = [np.array(pixel_vers_point(u, v, Z_PLATEAU_M, self.modele))
                      for u, v in coins_px]

    def _point(self, a: float, b: float) -> np.ndarray:
        hg, hd, bg, bd = self.coins
        return ((1 - a) * (1 - b) * hg + a * (1 - b) * hd
                + (1 - a) * b * bg + a * b * bd)

    @staticmethod
    def indices(nom: str) -> tuple:
        """(colonne le long du bord du haut, rangée le long du bord gauche),
        de 0 à 7, pour la case `nom` (« E2 », « e2 »)."""
        nom = nom.upper()
        lettre = next(c for c in nom if c.isalpha())
        chiffre = next(c for c in nom if c.isdigit())
        if lettre in BORD_HAUT:
            return BORD_HAUT.index(lettre), BORD_GAUCHE.index(chiffre)
        return BORD_HAUT.index(chiffre), BORD_GAUCHE.index(lettre)

    def case(self, nom: str) -> np.ndarray:
        a, b = self.indices(nom)
        return self._point((a + 0.5) / 8, (b + 0.5) / 8)

    def sommets(self, nom: str) -> list:
        """Les quatre coins (x, y) de la case `nom`, dans l'ordre du tour."""
        a, b = self.indices(nom)
        return [self._point((a + i) / 8, (b + j) / 8)
                for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]

    def nom_de(self, x: float, y: float) -> str:
        """La case la plus proche de (x, y)."""
        return min((c + r for c in COLONNES for r in RANGEES),
                   key=lambda n: np.linalg.norm(self.case(n) - (x, y)))

    def contient(self, x: float, y: float) -> bool:
        """(x, y) sur le damier, à MARGE_DAMIER_M près ?"""
        hg, hd, bg, bd = self.coins
        bord = np.array([hg, hd, bd, bg])
        centre = bord.mean(axis=0)
        p = np.array([x, y])
        for a, b in zip(bord, np.roll(bord, -1, axis=0)):
            normale = np.array([b[1] - a[1], a[0] - b[0]])
            normale /= np.linalg.norm(normale)
            if (centre - a) @ normale > 0:
                normale = -normale            # normale sortante
            if (p - a) @ normale > MARGE_DAMIER_M:
                return False
        return True


class Echecs:
    def __init__(self, app: Application, coins_px=COINS_PX):
        self.app = app
        self.plateau = Plateau(app.modele, coins_px)
        self.recaler = False      # vrai : la prochaine détection fait foi
        from vision.couleurs import Couleurs
        self.couleurs = Couleurs()
        self._etiquettes = (None, None)

    def reference_couleur(self, image) -> np.ndarray:
        """Couleur (BGR) des cases claires sur `image` : médiane de leur
        milieu. Les pièces et le bras n'en couvrent qu'une petite part."""
        import cv2
        masque = np.zeros(image.shape[:2], np.uint8)
        for f in range(8):
            for r in range(8):
                if (f + r) % 2 == 0:
                    continue             # a1 (0, 0) est foncée
                nom = "abcdefgh"[f] + str(r + 1)
                s = np.array(self.plateau.sommets(nom))
                c = s.mean(axis=0)
                pts = [point_vers_pixel(x, y, 0.0, self.app.modele)
                       for x, y in c + 0.5 * (s - c)]
                cv2.fillConvexPoly(masque, np.array(pts, np.int32), 1)
        return np.median(image[masque > 0], axis=0)

    def classes_couleur(self, image) -> np.ndarray:
        """Classe de couleur de chaque pixel (vision.couleurs), calculée une
        fois par image."""
        if self._etiquettes[0] is not image:
            self._etiquettes = (image, self.couleurs.etiquettes(
                image, self.reference_couleur(image)))
        return self._etiquettes[1]

    def masque_couleur(self, image, nom: str) -> np.ndarray:
        """Pixels (uint8, 0/1) de la classe `nom` : claire, foncee, noire,
        blanche, rose, vert, table, bras."""
        return (self.classes_couleur(image) == self.couleurs.numero(nom)) \
            .astype(np.uint8)

    # ------------------------------------------------------------------
    def _camera_xy(self) -> np.ndarray:
        import cv2
        rotation, _ = cv2.Rodrigues(np.asarray(self.app.modele["rvec"]))
        return (-rotation.T @ np.asarray(self.app.modele["tvec"]).reshape(3))[:2]

    def masques(self, image) -> dict:
        """{"blanche", "noire"} : pixels des pièces de chaque couleur."""
        import cv2
        resultat = {}
        # Sur les 64 cases, pas de table : un pixel classé « fond » (table
        # claire) y est le flanc éclairé d'une pièce blanche (tour h3 rayée
        # blanche / fond, vue à 15 mm de sa place, 16 décembre 2026).
        hg, hd, bg, bd = self.plateau.coins_px
        damier = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(damier, np.array([hg, hd, bd, bg], np.int32), 1)
        fond = self.masque_couleur(image, "fond") & damier
        for couleur in ("blanche", "noire"):
            brut = self.masque_couleur(image, couleur)
            if couleur == "blanche":
                brut = brut | fond
            masque = cv2.morphologyEx(brut, cv2.MORPH_OPEN,
                                      np.ones((3, 3), np.uint8))
            masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE,
                                      np.ones((5, 5), np.uint8))
            # Trous bouchés : les reflets d'une pièce noire vernie sont gris,
            # pas noirs (h1, h5 troués, 16 décembre 2026) ; une pièce n'a pas
            # de trou.
            contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(masque, contours, -1, 1, -1)
            resultat[couleur] = masque
        return resultat

    # ------------------------------------------------------------------
    # Pièces attendues dessinées, comparées à l'image (4 décembre 2026)
    # ------------------------------------------------------------------
    # Les taches de couleur se fondent dès que les pièces se cachent : sur la
    # rangée 1 vue de biais, 3 blanches sur 16 étaient trouvées. On dessine
    # plutôt chaque pièce attendue (socle et corps cylindriques, de la plus
    # lointaine à la plus proche : les proches cachent les lointaines) et on
    # compte les pixels où le dessin et les couleurs de l'image s'accordent.
    def dessin(self, pieces, forme) -> np.ndarray:
        """Image des étiquettes (0 rien, 1 blanche, 2 noire) des `pieces`
        [(x, y, hauteur, blanche ?)], les proches devant les lointaines."""
        import cv2
        image = np.zeros(forme[:2], np.uint8)
        cam = self._camera_xy()
        for x, y, h, blanche in sorted(
                pieces, key=lambda p: -np.hypot(p[0] - cam[0], p[1] - cam[1])):
            cv2.fillConvexPoly(image, self.contour_piece((x, y), h),
                               1 if blanche else 2)
        return image

    def etiquettes(self, image) -> np.ndarray:
        """Étiquettes vues (0, 1 blanche, 2 noire ; la noire l'emporte)."""
        m = self.masques(image)
        vues = np.zeros(image.shape[:2], np.uint8)
        vues[m["blanche"] > 0] = 1
        vues[m["noire"] > 0] = 2
        return vues

    @staticmethod
    def accord(dessin, vues, inconnu=None) -> int:
        """Pixels où dessin et image s'accordent, moins ceux où ils
        diffèrent (là où l'un des deux montre une pièce). Les pixels à 1
        dans `inconnu` (le bras : ses servos sont noirs) ne comptent pas."""
        zone = (dessin > 0) | (vues > 0)
        if inconnu is not None:
            zone &= inconnu == 0
        egal = (dessin == vues) & zone
        return int(egal.sum() - (zone.sum() - egal.sum()))

    def contour_piece(self, xy, hauteur: float) -> np.ndarray:
        """Contour (pixels) d'une pièce debout en `xy` : socle et corps
        (PROFIL_AJUSTEMENT), projetés d'un coup."""
        import cv2
        m = self.app.modele
        points = []
        for rayon, bas, haut in PROFIL_AJUSTEMENT:
            haut = hauteur if haut is None else haut
            for z in (bas + Z_PLATEAU_M, haut + Z_PLATEAU_M):
                points += [(xy[0] + rayon * np.cos(a), xy[1] + rayon * np.sin(a), z)
                           for a in _ANGLES]
        px, _ = cv2.projectPoints(np.array(points), np.asarray(m["rvec"], float),
                                  np.asarray(m["tvec"], float),
                                  np.asarray(m["K"], float),
                                  np.asarray(m["dist"], float))
        return cv2.convexHull(px.reshape(-1, 2).astype(np.float32)) \
            .astype(np.int32)

    def masque_bras(self, q, forme, pince=None) -> np.ndarray:
        """Pixels (uint8, 1) où se trouve le bras dans la pose `q` (5 angles,
        rad) : chaque maillon, d'une articulation à la suivante, en boule de
        RAYON_BRAS_IMAGE_M promenée le long, et les doigts de la pince
        (`pince`, modèle Pince : ses capsules de collision, élargies de
        MARGE_BRAS_IMAGE_M). Le bras est à sa
        place connue, les pièces à la leur : ses pixels noirs (servos) ne
        sont pas des pièces (h8 lu 14 mm à côté, servo du bras au repos
        collé à lui dans l'image, 16 décembre 2026)."""
        import cv2
        from cinematique.jacobienne import reperes
        m = self.app.modele
        rvec, tvec = np.asarray(m["rvec"], float), np.asarray(m["tvec"], float)
        K, dist = np.asarray(m["K"], float), np.asarray(m["dist"], float)
        axe_x = cv2.Rodrigues(rvec)[0][0]     # axe x de l'image, repère bras
        rep = reperes(q)
        troncons = [(rep[i][:3, 3], rep[i + 1][:3, 3], RAYON_BRAS_IMAGE_M)
                    for i in range(len(rep) - 1)]
        if pince is not None:
            outil = rep[-1]
            for a, b, rayon in pince.capsules(20.0):
                troncons.append((outil[:3, :3] @ a + outil[:3, 3],
                                 outil[:3, :3] @ b + outil[:3, 3],
                                 rayon + MARGE_BRAS_IMAGE_M))
        masque = np.zeros(forme[:2], np.uint8)
        for a, b, rayon in troncons:
            n = max(2, int(np.linalg.norm(b - a) / 0.005) + 1)
            points = np.linspace(a, b, n)
            bords = points + rayon * axe_x
            px = cv2.projectPoints(np.vstack([points, bords]), rvec, tvec, K,
                                   dist)[0].reshape(-1, 2)
            for c, bord in zip(px[:n], px[n:]):
                r = int(np.ceil(np.linalg.norm(bord - c)))
                if -r < c[0] < forme[1] + r and -r < c[1] < forme[0] + r:
                    cv2.circle(masque, (int(c[0]), int(c[1])), r, 1, -1)
        return masque

    def _dessin_pince(self, q, ouverture, pince, decalage, origine, forme):
        """Pince projetée (repère image décalé de `origine`, taille `forme`) :
        0 rien, 1 doigts, 2 capuchon rose, 3 capuchon vert. Tout l'outil est
        décalé de `decalage` (x, y, m). Peinte du plus loin au plus près de
        la caméra : un capuchon derrière un doigt est caché par lui."""
        import cv2
        from cinematique.jacobienne import reperes
        m = self.app.modele
        rvec, tvec = np.asarray(m["rvec"], float), np.asarray(m["tvec"], float)
        K, dist = np.asarray(m["K"], float), np.asarray(m["dist"], float)
        R = cv2.Rodrigues(rvec)[0]
        T = reperes(q)[-1]
        d = np.array([decalage[0], decalage[1], 0.0])
        boules = []                       # (centre 3D, rayon, étiquette)
        # Le bas de chaque doigt seulement (au-dessus, sa forme s'écarte des
        # capsules de collision), et son capuchon.
        doigts = pince.capsules(ouverture)[:2]
        for (a, b, _), c, etiquette in zip(
                doigts, (pince.verte, pince.bout_mobile(ouverture)), (3, 2)):
            sens = (b - a) / np.linalg.norm(b - a)
            # Doigt et capuchon (un manchon) sont larges en travers des
            # mors (axe y de la pince) : 17 mm vus en b6 et h7.
            for w in np.linspace(-PINCE_DEMI_LARGEUR_M, PINCE_DEMI_LARGEUR_M, 5):
                c_w = c + np.array([0.0, w, 0.0])
                for t in np.linspace(2 * RAYON_CAPUCHON_IMAGE_M,
                                     PINCE_BOUT_DOIGT_M, 6):
                    boules.append((T[:3, :3] @ (c_w + t * sens) + T[:3, 3] + d,
                                   RAYON_CAPUCHON_IMAGE_M, 1))
                boules.append((T[:3, :3] @ c_w + T[:3, 3] + d,
                               RAYON_CAPUCHON_IMAGE_M, etiquette))
        centres = np.array([c for c, _, _ in boules])
        bords = centres + np.array([r for _, r, _ in boules])[:, None] * R[0]
        px = cv2.projectPoints(np.vstack([centres, bords]), rvec, tvec, K,
                               dist)[0].reshape(-1, 2) - origine
        n = len(boules)
        profondeur = (centres @ R.T + tvec.reshape(3))[:, 2]
        # Du plus loin au plus près de la caméra, boule par boule : en prise
        # penchée, le doigt passe devant son capuchon (g2 à 60°).
        ordre = np.argsort(-profondeur)
        dessin = np.zeros(forme, np.uint8)
        for i in ordre:
            r = max(1, int(round(np.linalg.norm(px[n + i] - px[i]))))
            cv2.circle(dessin, (int(round(px[i][0])), int(round(px[i][1]))),
                       r, int(boules[i][2]), -1)
        return dessin

    def ajuster_pince(self, image, q, ouverture, pince):
        """Décalage (x, y, m) de la pince vue sur `image` par rapport à son
        modèle (angles lus `q`, `ouverture`) : celui où doigts blancs et
        capuchons dessinés collent le mieux aux couleurs vues. Un capuchon
        caché par une pièce ne compte pas comme absent : les pixels des
        pièces (noires, blanches) ne disent rien, elles peuvent être devant.
        Le centre d'un bout de capuchon visible n'est plus pris pour le
        sien (h7 : rose et vert cachés par les pions, bord rose lu comme
        centre, pion poussé en fermant, 16 décembre 2026). Rend (décalage,
        part) : part des pixels de pince attendus non cachés qui ont leur
        couleur."""
        cl = self.classes_couleur(image)
        C = self.couleurs
        dessin0 = self._dessin_pince(q, ouverture, pince, (0.0, 0.0),
                                     np.zeros(2), cl.shape)
        v, u = np.nonzero(dessin0)
        if len(u) == 0:
            return np.zeros(2), 0.0
        marge = PINCE_MARGE_PX
        x0, y0 = max(u.min() - marge, 0), max(v.min() - marge, 0)
        x1 = min(u.max() + marge + 1, cl.shape[1])
        y1 = min(v.max() + marge + 1, cl.shape[0])
        vu = cl[y0:y1, x0:x1]
        attendu = {1: vu == C.numero("bras"), 2: vu == C.numero("rose"),
                   3: vu == C.numero("vert")}
        piece = (vu == C.numero("noire")) | (vu == C.numero("blanche"))
        # Hors du dessin, seul le rose et le vert vus comptent contre : le
        # blanc autour est le haut des doigts, le corps, ou le mur du fond.
        capuchon_vu = attendu[2] | attendu[3]
        origine = np.array([x0, y0], float)
        rappel = float((dessin0 > 0).sum()) / PINCE_RAPPEL_M

        def note(dxy, avec_part=False):
            d = self._dessin_pince(q, ouverture, pince, dxy, origine, vu.shape)
            bon = np.zeros(vu.shape, bool)
            for e, vrai in attendu.items():
                bon |= (d == e) & vrai
            dedans = (d > 0) & ~piece
            mauvais = (dedans & ~bon) | ((d == 0) & capuchon_vu)
            caps = (d >= 2) & bon
            s = int(bon.sum()) + PINCE_POIDS_CAPUCHON * int(caps.sum()) \
                - int(mauvais.sum()) - rappel * float(np.linalg.norm(dxy))
            if avec_part:
                # Part des capuchons attendus (hors pièces devant) qui ont
                # leur couleur : le blanc des doigts, à l'ombre, passe pour
                # la table et ne dit pas si la pince est bien vue.
                attendus = (d >= 2) & ~piece
                return s, float(caps.sum()) / max(int(attendus.sum()), 1)
            return s

        meilleur = np.zeros(2)
        for pas, portee in AJUSTEMENT_PAS:
            pas_ = np.arange(-portee, portee + 1e-9, pas)
            meilleur = max((meilleur + (dx, dy) for dx in pas_ for dy in pas_),
                           key=note)
        return meilleur, note(meilleur, True)[1]

    def ajuster_piece(self, masque, xy0, hauteur: float, autres=(),
                      inconnu=None) -> np.ndarray:
        """Position (x, y) de la pièce vue sur `masque` (sa couleur) près de
        `xy0` : celle où son contour dessiné colle le mieux au masque (pixels
        d'accord, dedans comme autour). Les pixels des `autres` pièces
        [(xy, hauteur)] proches, et ceux à 1 dans `inconnu` (le bras), sont
        écartés. Toute la silhouette compte, pas
        seulement le bord du pied : en a8, le pied seul était lu 11 mm à côté
        (pion posé au centre à la main, 16 décembre 2026)."""
        import cv2
        x, y, w, h = cv2.boundingRect(self.contour_piece(xy0, hauteur))
        m = AJUSTEMENT_MARGE_PX
        x0, y0 = max(x - m, 0), max(y - m, 0)
        x1 = min(x + w + m, masque.shape[1])
        y1 = min(y + h + m, masque.shape[0])
        vu = masque[y0:y1, x0:x1] > 0
        exclu = np.zeros(vu.shape, np.uint8)
        for xy, ha in autres:
            if np.linalg.norm(np.asarray(xy) - xy0) < 0.08:
                cv2.fillConvexPoly(exclu, self.contour_piece(xy, ha) - [x0, y0], 1)
        if inconnu is not None:
            exclu |= inconnu[y0:y1, x0:x1]
        zone = exclu == 0
        # Rappel vers xy0, faible : une silhouette entière par
        # AJUSTEMENT_RAPPEL_M d'écart. Une pièce poussée de 1 cm gagne bien
        # plus (sa silhouette entière se déplace) ; mais une pièce dont le
        # haut est caché (bras au repos devant g8) ne glisse plus de 29 mm
        # sur les pixels mal expliqués des voisines (16 décembre 2026).
        d0 = np.zeros(vu.shape, np.uint8)
        cv2.fillConvexPoly(d0, self.contour_piece(xy0, hauteur) - [x0, y0], 1)
        rappel = float(d0.sum()) / AJUSTEMENT_RAPPEL_M
        xy0 = np.asarray(xy0, dtype=float)

        def accord(xy):
            dessin = np.zeros(vu.shape, np.uint8)
            cv2.fillConvexPoly(dessin, self.contour_piece(xy, hauteur) - [x0, y0], 1)
            return int(((dessin > 0) == vu)[zone].sum()) \
                - rappel * float(np.linalg.norm(xy - xy0))

        meilleur = np.asarray(xy0, dtype=float)
        for pas, portee in AJUSTEMENT_PAS:
            pas_ = np.arange(-portee, portee + 1e-9, pas)
            meilleur = max((meilleur + (dx, dy) for dx in pas_ for dy in pas_),
                           key=accord)
        return meilleur

    def part_visible(self, masque, xy, hauteur: float, autres=(),
                     inconnu=None) -> float:
        """Part du contour de la pièce en `xy` (moins ce que cachent les
        `autres` plus proches de la caméra) qui a sa couleur sur `masque`."""
        import cv2
        cam = self._camera_xy()
        dessin = np.zeros(masque.shape[:2], np.uint8)
        cv2.fillConvexPoly(dessin, self.contour_piece(xy, hauteur), 1)
        d = np.linalg.norm(np.asarray(xy) - cam)
        for a, ha in autres:
            if np.linalg.norm(np.asarray(a) - cam) < d \
                    and np.linalg.norm(np.asarray(a) - xy) < 0.08:
                cv2.fillConvexPoly(dessin, self.contour_piece(a, ha), 0)
        if inconnu is not None:
            dessin[inconnu > 0] = 0
        visible = dessin > 0
        if visible.sum() < 30:
            return 0.0
        return float((masque[visible] > 0).mean())

    def pieces(self, image) -> list:
        """Pièces vues dans `image`, repérées à leur couleur.

        YOLOE voyait un pion à 0,014 de confiance, une image sur deux, et
        tronquait les masques : hauteur d'un pion lue 3,0 cm au lieu de 3,8,
        d'où des prises trop basses (1er décembre 2026). Couleurs :
        vision.couleurs (Echecs.masques).
        """
        import cv2

        hg, hd, bg, bd = self.plateau.coins_px
        damier = np.array([hg, hd, bd, bg], np.float32)
        # Les 64 cases, plus 4 % (13 mm) : une pièce poussée sur le bord du
        # damier (h7, 2 décembre 2026) reste vue, et le bras va la chercher.
        centre = damier.mean(axis=0)
        damier = centre + 1.04 * (damier - centre)
        trouvees, candidates = [], []
        for couleur, masque in self.masques(image).items():
            n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(masque)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < AIRE_PIECE_MIN_PX:
                    continue
                composante = etiquettes == i
                vs, us = np.nonzero(composante)
                pieds = [p for p in self._pieds(us, vs)
                         if cv2.pointPolygonTest(damier, p, False) >= 0]
                if not pieds:
                    continue          # hors du damier : câble, bras, ombre
                x, y, hauteur, rayon, *_ = objets.localiser(composante,
                                                            self.app.modele)
                for pied in pieds:
                    sol = self._sol(pied)
                    if len(pieds) == 1:
                        o = Piece(couleur, x, y, hauteur, rayon, sol)
                    else:             # tache de plusieurs pièces
                        o = Piece(couleur, sol[0], sol[1], hauteur, 0.0, sol)
                    candidates.append((int(stats[i, cv2.CC_STAT_AREA]), o))
        # Une même pièce vue des deux couleurs (pion noir en bois dont la
        # face éclairée par la lampe passe pour du bois clair, 4 décembre
        # 2026) : la noire l'emporte. Le masque noir (très sombre) ne prend
        # ni le damier ni le bois clair ; le masque clair, lui, prend aussi
        # les cases claires sous la lampe.
        for _, o in sorted(candidates,
                           key=lambda c: (c[1].couleur != "noire", -c[0])):
            trouvees.extend(self._retenir(o, trouvees))
        return trouvees

    def _sol(self, pied) -> tuple:
        """Centre (x, y) du pied d'une pièce dont le bord côté caméra est au
        pixel `pied`."""
        sol = np.array(pixel_vers_point(*pied, Z_PLATEAU_M,
                                        self.app.modele))[:2]
        vers_camera = self._camera_xy() - sol
        sol = sol - RAYON_PIED_M * vers_camera / np.linalg.norm(vers_camera)
        return float(sol[0]), float(sol[1])

    def _pieds(self, us, vs) -> list:
        """Pixels (u, v) du bord côté caméra de chaque pied d'une tache : les
        bosses de son bord bas, larges d'un pied au moins."""
        from scipy.signal import find_peaks

        u0 = int(us.min())
        bas = np.full(int(us.max()) - u0 + 1, -1.0)
        np.maximum.at(bas, us - u0, vs.astype(float))
        trous = bas < 0
        if trous.any():
            bas[trous] = np.interp(np.flatnonzero(trous),
                                   np.flatnonzero(~trous), bas[~trous])
        # Largeur d'un pied en pixels, là où est la tache.
        k = int(np.argmax(bas))
        sol = np.array(pixel_vers_point(u0 + k, bas[k], Z_PLATEAU_M,
                                        self.app.modele))[:2]
        vers_camera = self._camera_xy() - sol
        travers = np.array([-vers_camera[1], vers_camera[0]])
        travers *= PIED_LARGEUR_M / np.linalg.norm(travers)
        a = point_vers_pixel(sol[0], sol[1], Z_PLATEAU_M, self.app.modele)
        b = point_vers_pixel(sol[0] + travers[0], sol[1] + travers[1],
                             Z_PLATEAU_M, self.app.modele)
        largeur = max(6.0, float(np.hypot(b[0] - a[0], b[1] - a[1])))
        noyau = np.ones(max(1, int(largeur / 4))) / max(1, int(largeur / 4))
        lisse = np.convolve(np.pad(bas, len(noyau), mode="edge"), noyau,
                            mode="same")[len(noyau):-len(noyau)]
        pics, _ = find_peaks(np.concatenate([[-1e9], lisse, [-1e9]]),
                             distance=max(3, int(0.6 * largeur)),
                             prominence=PIED_SAILLIE_PX)
        pieds = []
        for pic in pics - 1:
            v = bas[pic]
            garde = (np.abs(us - (u0 + pic)) <= largeur / 2) & (vs >= v - 3)
            if garde.any():
                pieds.append((float(us[garde].mean()), float(v)))
        if not pieds:
            pieds = [(float(us[vs >= vs.max() - 3].mean()), float(vs.max()))]
        return pieds

    def _retenir(self, o, trouvees) -> list:
        """[o] si c'est une pièce plausible sur une case, sinon []."""
        if o.rayon > RAYON_PIECE_MAX_M \
                or not HAUTEUR_PIECE_M[0] <= o.hauteur <= HAUTEUR_PIECE_M[1]:
            return []
        centre = self.plateau.case(self.plateau.nom_de(o.x, o.y))
        if np.hypot(o.x - centre[0], o.y - centre[1]) > PROCHE_CASE_M:
            return []
        if any(np.hypot(o.x - p.x, o.y - p.y) < DOUBLON_M for p in trouvees):
            return []
        return [o]

    def regarder(self) -> list:
        """S'écarter (pince dressée, hors du champ), photographier, rendre
        les pièces vues."""
        aller_au_repos_asservi(self.app.asser)
        self.app._attendre_immobile()
        # Le plateau bouge (poussé par la pince, ou par la main) : recaler.
        # YOLOE, à seuil bas, voit une pièce sur une image et pas sur la
        # suivante (1er décembre 2026) : on réunit ce que voient IMAGES_VUES
        # images.
        images = []
        for _ in range(IMAGES_VUES):
            image = self.app.vision.image_apres(time.monotonic())
            if image is not None:
                images.append(image)
        # Une image sur trois peut donner une grille décalée d'une case (2
        # décembre 2026) : on retient le calage sur lequel la majorité
        # s'accorde, à ACCORD_COINS_PX près.
        calages = [np.array(c) for c in (coins_du_damier(i, self.app.modele)
                                         for i in images) if c]
        coins = None
        if calages:
            groupes = [[c for c in calages
                        if np.abs(c - ref).max() < ACCORD_COINS_PX]
                       for ref in calages]
            groupe = max(groupes, key=len)
            if len(groupe) >= 2 or len(calages) == 1:
                coins = tuple(map(tuple, np.median(groupe, axis=0)))
        # Plateau garni, les bords cachés par les pièces : la grille se cale
        # de travers (2 décembre 2026, décalée d'une rangée et d'une colonne
        # avec les 32 pièces). Le calage enregistré, pris damier vide, fait
        # foi ; une détection ne le remplace que si elle tombe dessus.
        enregistre = calage_enregistre()
        if coins is not None and enregistre is not None and np.abs(
                np.array(coins) - np.array(enregistre)).max() > ACCORD_COINS_PX:
            print("  grille vue ailleurs que le calage enregistré : calage "
                  "enregistré gardé (--caler si le damier a bougé)")
            coins = enregistre
        elif coins is None:
            coins = enregistre
        elif enregistre is None or self.recaler:
            enregistrer_calage(coins)
        if coins is not None:
            self.plateau.caler(coins)
            self.recaler = False
        else:
            print("  damier non trouvé : grille précédente gardée")
        vues = []
        for image in images:
            for p in self.pieces(image):
                if all(np.hypot(p.x - q.x, p.y - q.y) >= DOUBLON_M for q in vues):
                    vues.append(p)
        return vues

    def lister(self) -> None:
        for p in self.regarder():
            print(f"  {self.plateau.nom_de(p.x, p.y)} : pièce {p.couleur} de "
                  f"{p.hauteur * 100:.1f} cm ({p.x:+.3f}, {p.y:+.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lister", action="store_true",
                        help="pièces vues (défaut)")
    parser.add_argument("--caler", action="store_true",
                        help="recaler la grille (damier vide de préférence)")
    parser.add_argument("--port", default="/dev/ttyACM0")
    args = parser.parse_args()
    app = Application(argparse.Namespace(
        couleur="bleu", simu=False, hauteur=0.05, port=args.port,
        frequence=50.0, recul=0.015, lissage=0.45, vitesse=60.0))
    try:
        app.vision.start()
        app.asser.demarrer()
        jeu = Echecs(app)
        jeu.recaler = args.caler
        jeu.lister()
    finally:
        app.fermer()


if __name__ == "__main__":
    main()
