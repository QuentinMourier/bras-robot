"""Déplacer des pièces d'échecs sur le plateau, en les prenant par la tête.

    python -m apps.echecs --lister
    python -m apps.echecs --de E4 --vers G5

La caméra donne tout : la case de départ et d'arrivée (grille calée sur les
quatre coins du damier, en pixels, voir --coins), la pièce la plus proche de
la case de départ et la hauteur de son sommet. La hauteur vient du masque de
la pièce : son pied, sur le plateau, donne l'axe ; la ligne d'image de son
sommet, ramenée sur cet axe, donne la hauteur (vision.objets). Rien n'est
mesuré à la main.

Saisie (apps.suivi, Application.attraper avec `sommet`) : pince à peine
ouverte (OUVERTURE_PIECE_DEG) pour ne pas accrocher les voisines, bout des
mors sous le sommet, et serrage seulement quand la caméra voit le mors à sa
place et la pièce toujours là. Sinon on remonte, on regarde à nouveau et on
recommence (ESSAIS_SAISIE). La dépose pousse vers le bas jusqu'à sentir le
plateau, puis entrouvre.
"""

import argparse
import json
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np

import vision.objets as objets
from apps.suivi import Application
from apps.tournee import Tournee
from materiel.etalonnage import PINCE_FERMEE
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

# Repérage des pièces à la couleur (voir Echecs.pieces), HSV d'OpenCV.
TEINTE_BLANCHES = (9, 30)
SATURATION_BLANCHES_MIN = 50   # le bras, blanc, est bien moins saturé
VALEUR_BLANCHES_MIN = 70
VALEUR_NOIRES_MAX = 45
AIRE_PIECE_MIN_PX = 150
# On ne garde que ce qui a la taille d'une pièce.
HAUTEUR_PIECE_M = (0.02, 0.10)
RAYON_PIECE_MAX_M = 0.025
DOUBLON_M = 0.02

# Ouverture depuis PINCE_FERMEE, en degrés : assez pour entourer une tête,
# pas assez pour toucher les cases voisines.
OUVERTURE_PIECE_DEG = 32.0
PROCHE_CASE_M = 0.025      # une pièce à plus de ça du centre n'est pas sur la case
BOUGEE_M = 0.012           # pied déplacé de plus : un mors l'a poussée
# (8 mm étaient trop justes près de la base, la pince cachant le pied : 9 mm
# lus pour une pièce restée en place, D8, 2 décembre 2026)
TOUJOURS_LA_M = 0.03       # au-delà, ce n'est plus la même pièce
ESSAIS_SAISIE = 2
# Près de la base, seule une approche presque verticale passe (H8, E8, C7 :
# 0 à 4 mm d'erreur à 85-90°, contre 7 à 15 à 70°) ; au loin, il faut se coucher.
ANGLES_APPROCHE_DEG = (70.0, 80.0, 85.0, 90.0, 60.0, 50.0, 40.0, 30.0, 20.0)
MARGE_DAMIER_M = 0.01
# Levée : le pied de la pièce tenue passe DEGAGEMENT_M au-dessus de la plus
# haute des autres ; jamais moins que LEVEE_MIN_M.
DEGAGEMENT_M = 0.01
LEVEE_MIN_M = 0.04
IMAGES_VUES = 4
# Bois dur sur plastique : 2,5° au-delà du calage n'ont pas suffi, le pion est
# tombé au transport (1er décembre 2026). Serrer plus, transporter lentement.
SERRAGE_PIECE_DEG = 8.0
VITESSE_TRANSPORT_PIECE_DEG_S = 45.0   # 30 : sûr mais lent ; serrage de 8° suffisant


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
        self.tournee = Tournee(app, "bleu", app.hauteur)
        app.vitesse_transport = VITESSE_TRANSPORT_PIECE_DEG_S
        self.recaler = False      # vrai : la prochaine détection fait foi
        # Portée : la zone permise devient le damier repéré (la zone
        # étalonnée s'arrête à x = 34 cm, soit aux colonnes E à H), et
        # l'approche s'incline au besoin, jusqu'à 20°, pour aller plus loin.
        app.zone = self.plateau.contient
        app.angles_approche = ANGLES_APPROCHE_DEG

    # ------------------------------------------------------------------
    def pieces(self, image) -> list:
        """Pièces vues dans `image`, repérées à leur couleur.

        YOLOE voyait un pion à 0,014 de confiance, une image sur deux, et
        tronquait les masques : hauteur d'un pion lue 3,0 cm au lieu de 3,8,
        d'où des prises trop basses (1er décembre 2026). Sur ce damier roux
        (teinte 1 à 5), les pièces claires sont jaunes (teinte 15 à 17) et
        les foncées bien plus sombres (V < 40 contre plus de 90).
        """
        import cv2

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        teinte, saturation, valeur = cv2.split(hsv)
        hg, hd, bg, bd = self.plateau.coins_px
        damier = np.array([hg, hd, bd, bg], np.float32)
        trouvees = []
        for couleur, masque in (
                ("blanche", (teinte >= TEINTE_BLANCHES[0])
                 & (teinte <= TEINTE_BLANCHES[1])
                 & (saturation > SATURATION_BLANCHES_MIN)
                 & (valeur > VALEUR_BLANCHES_MIN)),
                ("noire", valeur < VALEUR_NOIRES_MAX)):
            masque = cv2.morphologyEx(masque.astype(np.uint8), cv2.MORPH_OPEN,
                                      np.ones((3, 3), np.uint8))
            masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE,
                                      np.ones((5, 5), np.uint8))
            n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(masque)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < AIRE_PIECE_MIN_PX:
                    continue
                composante = etiquettes == i
                vs, us = np.nonzero(composante)
                pied = (float(us[vs >= vs.max() - 3].mean()), float(vs.max()))
                if cv2.pointPolygonTest(damier, pied, False) < 0:
                    continue          # hors du damier : câble, bras, ombre
                x, y, hauteur, rayon, *_ = objets.localiser(composante,
                                                            self.app.modele)
                o = Piece(couleur, x, y, hauteur, rayon)
                trouvees.extend(self._retenir(o, trouvees))
        return trouvees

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
        """S'écarter, photographier, rendre les pièces vues."""
        self.tournee.observer()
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

    def faisable(self, point, sommet: float) -> bool:
        """Saisie ou dépose d'une pièce de dessus `sommet` possible en `point`,
        levée comprise ?"""
        if not self.app.zone(*point):   # le damier, plus le cimetière en partie
            return False
        hauteur = self.app.hauteur_pour_sommet(*point, sommet)
        if hauteur is None:
            return False
        plan = self.app._planifier((*point, hauteur), nom="essai")
        return plan is not None and self.app.peut_lever(plan)

    def regler_levee(self, pieces, tenue) -> float:
        """Levée telle que le pied de la pièce tenue passe au-dessus des
        autres, à DEGAGEMENT_M près ; rend la levée minimale."""
        autres = [p.hauteur for p in pieces if p is not tenue]
        levee = max(autres, default=0.0) + DEGAGEMENT_M
        levee = max(levee, LEVEE_MIN_M)
        self.app.hauteurs_levee = (levee + 0.02, levee + 0.01, levee)
        return levee

    def poser(self, case: str, sommet: float) -> bool:
        """Pose la pièce tenue (dessus à `sommet`) sur `case`."""
        self.regarder()
        cible = self.plateau.case(case)
        hauteur = self.app.hauteur_pour_sommet(*cible, sommet)
        if hauteur is None:
            return False
        self.app.hauteur = hauteur
        return self.app.deposer(*cible, hauteur_connue=True)

    def lister(self) -> None:
        for p in self.regarder():
            acces = "accessible" if self.faisable((p.x, p.y), p.hauteur) \
                else "hors de portée"
            print(f"  {self.plateau.nom_de(p.x, p.y)} : pièce {p.couleur} de "
                  f"{p.hauteur * 100:.1f} cm ({p.x:+.3f}, {p.y:+.3f}), {acces}")

    def _verificateur(self, piece):
        """piece_en_place(image) pour Application.attraper."""
        def piece_en_place(image):
            proches = [p for p in self.pieces(image)
                       if np.hypot(p.x - piece.x, p.y - piece.y) < TOUJOURS_LA_M]
            if not proches:
                return None          # cachée par la pince : on ne sait pas
            ecart = min(np.hypot(p.x - piece.x, p.y - piece.y) for p in proches)
            print(f"  pièce vue à {ecart * 1000:.0f} mm de sa place")
            return bool(ecart <= BOUGEE_M)   # pas un np.bool_ : testé par « is False »
        return piece_en_place

    def angles_possibles(self, point, sommet: float, parmi=None) -> list:
        """Inclinaisons d'approche (parmi ANGLES_APPROCHE_DEG) avec lesquelles
        saisir ou poser en `point` une pièce de dessus `sommet`, levée
        comprise."""
        gardes = self.app.angles_approche
        try:
            possibles = []
            for angle in (ANGLES_APPROCHE_DEG if parmi is None else parmi):
                self.app.angles_approche = (angle,)
                if self.faisable(point, sommet):
                    possibles.append(angle)
            return possibles
        finally:
            self.app.angles_approche = gardes

    def deplacer(self, depart: str, arrivee: str) -> bool:
        """Déplace la pièce de `depart` en `arrivee`, par un relais au besoin.

        La pièce tourne avec la pince : posée avec une autre inclinaison que
        celle de sa saisie, elle arrive penchée et tombe (D8 pris à 80°, posé
        en E1 à 40°, 2 décembre 2026). Saisie et dépose se font donc avec le
        même angle ; si aucun ne convient aux deux cases, la pièce passe par
        une case libre intermédiaire, où on la reprend avec le second angle.
        """
        vues = self.regarder()
        centre = self.plateau.case(depart)
        pieces = [p for p in vues
                  if np.hypot(p.x - centre[0], p.y - centre[1]) < PROCHE_CASE_M]
        if not pieces:
            print(f"  aucune pièce vue sur {depart}")
            return False
        piece = min(pieces, key=lambda p: np.hypot(p.x - centre[0],
                                                   p.y - centre[1]))
        self.regler_levee(vues, piece)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            au_depart = self.angles_possibles((piece.x, piece.y), piece.hauteur)
            a_l_arrivee = self.angles_possibles(self.plateau.case(arrivee),
                                                piece.hauteur)
        print(f"  angles possibles : {depart} {au_depart}, "
              f"{arrivee} {a_l_arrivee}")
        if not au_depart or not a_l_arrivee:
            print(f"  {depart if not au_depart else arrivee} inaccessible "
                  "pour cette pièce — rien pris")
            return False
        communs = [a for a in au_depart if a in a_l_arrivee]
        if communs:
            return self._deplacer_avec(depart, arrivee, communs[0])
        relais = self._relais(vues, piece, depart, arrivee, au_depart,
                              a_l_arrivee)
        if relais is None:
            print("  aucun angle commun ni case relais — rien pris")
            return False
        case, angle1, angle2 = relais
        print(f"  pas d'angle commun : relais par {case} "
              f"({angle1:.0f}° puis {angle2:.0f}°)")
        return self._deplacer_avec(depart, case, angle1) \
            and self._deplacer_avec(case, arrivee, angle2)

    def _relais(self, vues, piece, depart, arrivee, au_depart, a_l_arrivee):
        """(case libre, angle de dépose, angle de reprise), ou None. On essaie
        les cases libres de la plus proche du milieu du trajet à la plus
        loin."""
        import contextlib, io
        milieu = (self.plateau.case(depart) + self.plateau.case(arrivee)) / 2
        libres = [c + r for c in COLONNES for r in RANGEES
                  if c + r not in (depart, arrivee)
                  and all(np.hypot(*(self.plateau.case(c + r) - (p.x, p.y)))
                          > PROCHE_CASE_M for p in vues)]
        libres.sort(key=lambda n: np.linalg.norm(self.plateau.case(n) - milieu))
        for case in libres:
            with contextlib.redirect_stdout(io.StringIO()):
                ici = self.angles_possibles(
                    self.plateau.case(case), piece.hauteur,
                    parmi=[a for a in ANGLES_APPROCHE_DEG
                           if a in au_depart or a in a_l_arrivee])
            un = [a for a in au_depart if a in ici]
            deux = [a for a in a_l_arrivee if a in ici]
            if un and deux:
                return case, un[0], deux[0]
        return None

    def executer(self, depart_xy, arrivee_xy, sommet: float, angle: float,
                 verifier: bool = True) -> bool:
        """Déplace une pièce connue (position, hauteur) sans repérage
        préalable : saisie et dépose à l'inclinaison `angle`. Pour une partie,
        où le jeu connaît la position et où chaque détour par la pose
        d'observation coûtait plusieurs secondes."""
        gardes = self.app.angles_approche
        self.app.angles_approche = (angle,)
        piece = Piece("?", float(depart_xy[0]), float(depart_xy[1]), sommet,
                      0.009)
        try:
            for _ in range(ESSAIS_SAISIE):
                if self.app.attraper(
                        np.array(depart_xy, dtype=float), None, sommet=sommet,
                        ouverture=OUVERTURE_PIECE_DEG,
                        piece_en_place=self._verificateur(piece)
                        if verifier else None,
                        serrage=SERRAGE_PIECE_DEG) or self.app.serree:
                    break
                print("  pas de serrage : nouvel essai")
            else:
                return False
            if not self.app.soulever(self.app.derniere_saisie):
                print("  levée impossible")
                return False
            if not self.app.deposer(*arrivee_xy, hauteur_connue=True):
                print("  dépose impossible : la pièce retourne à sa place")
                self.app.deposer(*depart_xy, hauteur_connue=True)
                return False
            return True
        finally:
            self.app.angles_approche = gardes

    def _deplacer_avec(self, depart: str, arrivee: str, angle: float) -> bool:
        """Un déplacement, saisie et dépose à la même inclinaison `angle`."""
        gardes = self.app.angles_approche
        self.app.angles_approche = (angle,)
        try:
            print(f"  {depart} → {arrivee}, approche à {angle:.0f}°")
            return self._deplacer_simple(depart, arrivee)
        finally:
            self.app.angles_approche = gardes

    def _deplacer_simple(self, depart: str, arrivee: str) -> bool:
        for essai in range(1, ESSAIS_SAISIE + 1):
            vues = self.regarder()       # recale la grille : centre après
            centre = self.plateau.case(depart)
            cible = self.plateau.case(arrivee)
            pieces = [p for p in vues
                      if np.hypot(p.x - centre[0], p.y - centre[1]) < PROCHE_CASE_M]
            if not pieces:
                print(f"  aucune pièce vue sur {depart}")
                return False
            piece = min(pieces, key=lambda p: np.hypot(p.x - centre[0],
                                                       p.y - centre[1]))
            print(f"  essai {essai} : pièce de {piece.hauteur * 100:.1f} cm "
                  f"sur {depart} ({piece.x:+.3f}, {piece.y:+.3f})")
            # Lever assez pour passer au-dessus des autres pièces, et vérifier
            # départ et arrivée AVANT de prendre : le 1er décembre 2026, H7,
            # trop près de la base, a été refusée pièce en main.
            levee = self.regler_levee(vues, piece)
            print(f"  levée de {levee * 100:.1f} cm pour passer au-dessus des "
                  "autres pièces")
            if not self.faisable((piece.x, piece.y), piece.hauteur):
                print(f"  {depart} inaccessible pour cette pièce — rien pris")
                return False
            if not self.faisable(cible, piece.hauteur):
                print(f"  {arrivee} inaccessible pour cette pièce — rien pris")
                return False
            if self.app.attraper(np.array([piece.x, piece.y]), None,
                                 sommet=piece.hauteur,
                                 ouverture=OUVERTURE_PIECE_DEG,
                                 piece_en_place=self._verificateur(piece),
                                 serrage=SERRAGE_PIECE_DEG):
                break
            # Fermée sur une tête fine, la pince ne « tient » pas pour
            # pince_tient (presque fermée) : la caméra tranchera à la levée.
            if self.app.serree:
                break
            print("  pas de serrage : on regarde à nouveau")
        else:
            return False
        if not self.app.soulever(self.app.derniere_saisie):
            print("  levée impossible")
            return False
        # Pièce levée : elle ne doit plus être vue sur sa case.
        self.app._attendre_immobile()
        image = self.app.vision.image_apres(time.monotonic())
        if image is not None and self._verificateur(piece)(image):
            print("  la pièce est restée sur sa case — prise manquée")
            self.app.bras.ouvrir_pince(jusqu_a=PINCE_FERMEE + OUVERTURE_PIECE_DEG)
            return False
        if not self.app.deposer(*cible, hauteur_connue=True):
            print(f"  dépose impossible : la pièce retourne sur {depart}")
            self.app.deposer(piece.x, piece.y, hauteur_connue=True)
            return False
        # La détection rate parfois une pièce bien posée (1er décembre 2026,
        # E3) : on regarde deux fois avant de conclure, et l'on ne compte
        # comme échec que la pièce vue encore sur sa case de départ.
        for _ in range(2):
            pieces = self.regarder()
            cible = self.plateau.case(arrivee)
            if any(np.hypot(p.x - cible[0], p.y - cible[1]) < PROCHE_CASE_M
                   for p in pieces):
                print(f"  pièce vue sur {arrivee}, debout")
                return True
        print(f"  pièce non vue sur {arrivee} — à vérifier sur la photo")
        return not any(np.hypot(p.x - piece.x, p.y - piece.y) < BOUGEE_M
                       for p in pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--de")
    parser.add_argument("--vers")
    parser.add_argument("--lister", action="store_true")
    parser.add_argument("--coups", help="suite de coups, ex. G6-H7,F3-G4")
    parser.add_argument("--photos", help="dossier où garder une photo par coup")
    parser.add_argument("--caler", action="store_true",
                        help="recaler la grille (damier vide de préférence)")
    parser.add_argument("--poser", help="case où poser la pièce tenue")
    parser.add_argument("--sommet", type=float, default=0.05,
                        help="hauteur de la pièce tenue, m (avec --poser)")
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
        if args.poser:
            jeu.poser(args.poser, args.sommet)
        elif args.coups:
            bilan = []
            for i, coup in enumerate(args.coups.split(",")):
                de, vers = coup.strip().upper().split("-")
                print(f"=== coup {i + 1} : {de} → {vers}")
                reussi = jeu.deplacer(de, vers)
                bilan.append(f"{de}-{vers} {'réussi' if reussi else 'ÉCHEC'}")
                if args.photos:
                    import cv2
                    image = app.vision.image_apres(time.monotonic())
                    if image is not None:
                        cv2.imwrite(f"{args.photos}/coup{i + 1}.jpg", image)
                if not reussi:
                    break
            print("  bilan :", ", ".join(bilan))
        elif args.lister or not (args.de and args.vers):
            jeu.lister()
            print("  cases accessibles (pièce de 4 cm) :", " ".join(
                c + r for r in RANGEES for c in COLONNES
                if jeu.faisable(jeu.plateau.case(c + r), 0.04)))
        else:
            jeu.deplacer(args.de, args.vers)
    finally:
        app.fermer()


if __name__ == "__main__":
    main()
