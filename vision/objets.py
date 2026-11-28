#!/usr/bin/env python3
"""Repérer un objet par son NOM, avec sa position, sa hauteur et son orientation.

    venv/bin/python -m vision.objets "glue stick" "cup"

Plus de gommette de couleur : YOLOE est un modèle de segmentation à
vocabulaire ouvert. On lui donne le nom de l'objet en texte (en anglais), il
rend son contour. Sur ce Pi, ~1 s par image : rédhibitoire pour suivre une
cible à 50 Hz (`vision.detection` reste là pour ça), sans importance pour une
saisie, où l'on regarde une fois depuis la pose d'observation et où la
précision finale vient de la correction visuelle sur les pastilles de la pince.

La hauteur se déduit du contour seul, sans référence : un objet posé debout
touche la table (z = 0) par son pied, que le modèle de caméra place exactement
dans le repère du bras ; son sommet est à la verticale du pied, et la hauteur
est celle où ce sommet se projette sur le haut du contour. Vue en biais, une
colonne de rayon r a son point le plus bas au bord AVANT du pied et son point
le plus haut au bord ARRIÈRE du dessus : on décale donc de r, rayon tiré de la
largeur du contour. Premier essai le 28 novembre 2026 : un bâton de colle
debout trouvé en ~1 s, hauteur estimée 6,0 cm, placé à 1 mm de ce que
donnait son capuchon bleu par la couleur.

Limite : l'hypothèse « debout sur la table » est indispensable avec une seule
caméra. Un stylo couché pointant vers l'arrière passerait pour un objet haut.

Le texte est encodé par un second réseau (MobileCLIP, 570 Mo) : on garde
l'encodage de chaque nom dans modeles/textes/, ce qui évite de le charger
ensuite.
"""

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vision.etalonnage_3d import pixel_vers_point, point_vers_pixel

DOSSIER_MODELES = Path(__file__).resolve().parent.parent / "modeles"
POIDS = DOSSIER_MODELES / "yoloe-11s-seg.pt"
DOSSIER_TEXTES = DOSSIER_MODELES / "textes"

CONFIANCE_MIN = 0.25
HAUTEUR_MAX_M = 0.25          # au-delà, l'hypothèse « debout » est fausse
# On vise juste sous le dessus, comme le repère coloré d'avant (5,5 cm sur un
# bâton de 6) : la saisie enfonce ensuite la pince de ENFONCEMENT_M.
PRISE_SOUS_SOMMET_M = 0.005
# Le bout du mors fixe finit ~1,4 cm sous la hauteur visée (ENFONCEMENT_M le
# long d'une approche à 70°) : en dessous de 2,2 cm, il frotterait la table.
Z_SAISIE_MIN_M = 0.022
ALLONGEMENT_MIN = 1.5         # on ne s'oriente que sur un objet allongé
# Un contour allongé qui n'est PAS dans l'axe de la verticale de l'image
# vient d'un objet couché (un stylo en biais), pas d'un objet debout.
ALLONGEMENT_COUCHE = 2.0
ECART_VERTICALE_DEG = 25.0
BANDE_BORD_M = 0.005          # demi-largeur de la bande où mesurer le bord


@dataclass
class Objet:
    nom: str
    confiance: float
    x: float                  # point à saisir, repère du bras, m
    y: float
    hauteur: float            # du dessus au-dessus de la table, m
    rayon: float              # demi-largeur à pincer, m
    direction: float | None   # grand axe sur la table (rad), None si rond
    forme: str                # "debout", "couché" ou "creux"
    masque: np.ndarray        # booléen, taille de l'image
    centre: tuple = None      # axe de l'objet (le milieu du trou si creux)
    trou: float = 0.0         # diamètre du trou si creux, m

    @property
    def hauteur_saisie(self) -> float:
        """Où viser en z : sous le dessus, sans descendre sous la mi-hauteur
        ni assez bas pour que la pince touche la table."""
        return max(self.hauteur - PRISE_SOUS_SOMMET_M, self.hauteur / 2,
                   Z_SAISIE_MIN_M)


def _camera(modele: dict) -> np.ndarray:
    import cv2

    R, _ = cv2.Rodrigues(modele["rvec"])
    return -R.T @ modele["tvec"]


def _direction_horizontale(x: float, y: float, modele: dict) -> np.ndarray:
    """Unitaire horizontal de la caméra vers (x, y) : le sens « vers le fond »."""
    camera = _camera(modele)
    d = np.array([x - camera[0], y - camera[1]])
    return d / np.linalg.norm(d)


def pixels_vers_plan(us, vs, z: float, modele: dict) -> np.ndarray:
    """`pixel_vers_point` pour un lot de pixels : tableau (n, 2) en mètres."""
    import cv2

    pixels = np.stack([us, vs], axis=1).astype(np.float64)[:, None, :]
    normalises = cv2.undistortPoints(pixels, modele["K"], modele["dist"])[:, 0]
    R, _ = cv2.Rodrigues(modele["rvec"])
    camera = _camera(modele)
    rayons = np.column_stack([normalises, np.ones(len(normalises))]) @ R
    t = (z - camera[2]) / rayons[:, 2]
    return camera[:2] + t[:, None] * rayons[:, :2]


def _hauteur_au_pixel(x: float, y: float, v_vise: float, modele: dict) -> float:
    """Le z où le point (x, y, z) se projette sur la ligne v_vise de l'image."""
    zs = np.linspace(0.0, HAUTEUR_MAX_M, 501)
    vs = np.array([point_vers_pixel(x, y, z, modele)[1] for z in zs])
    return float(zs[np.argmin(np.abs(vs - v_vise))])


def _rectangle(points: np.ndarray):
    """(centre, longueur, largeur, angle du grand axe en rad) d'un nuage."""
    import cv2

    (cx, cy), (a, b), angle_deg = cv2.minAreaRect(points.astype(np.float32))
    if a < b:
        a, b = b, a
        angle_deg += 90.0
    return np.array([cx, cy]), a, b, float(np.radians(angle_deg))


def _est_couche(us, vs, modele: dict) -> bool:
    """Contour allongé hors de l'axe de la verticale de l'image ?"""
    points = np.column_stack([us, vs]).astype(float)
    valeurs, vecteurs = np.linalg.eigh(np.cov(points.T))
    if valeurs[0] <= 0 or np.sqrt(valeurs[1] / valeurs[0]) < ALLONGEMENT_COUCHE:
        return False
    grand_axe = vecteurs[:, 1]
    i_bas = np.argmax(vs)
    pied = pixel_vers_point(us[i_bas], vs[i_bas], 0.0, modele)
    verticale = np.subtract(point_vers_pixel(*pied, 0.05, modele),
                            point_vers_pixel(*pied, 0.0, modele))
    verticale /= np.linalg.norm(verticale)
    return abs(grand_axe @ verticale) < np.cos(np.radians(ECART_VERTICALE_DEG))


def _localiser_debout(us, vs, modele: dict):
    """(axe, hauteur, rayon) d'un objet debout, depuis son masque."""
    v_bas, v_haut = vs.max(), vs.min()
    u_bas = us[vs >= v_bas - 3].mean()

    # Deux passes : la première sans rayon donne la hauteur, d'où la ligne
    # de mi-hauteur où mesurer la largeur ; la seconde corrige du rayon.
    rayon, hauteur = 0.0, 0.0
    axe = None
    for _ in range(2):
        pied = np.array(pixel_vers_point(u_bas, v_bas, 0.0, modele))
        fond = _direction_horizontale(*pied, modele)
        axe = pied + rayon * fond
        dessus = axe + rayon * fond
        hauteur = _hauteur_au_pixel(*dessus, v_haut, modele)
        v_milieu = int(round(point_vers_pixel(*axe, hauteur / 2, modele)[1]))
        ligne = us[vs == np.clip(v_milieu, v_haut, v_bas)]
        if len(ligne) == 0:
            break
        gauche = np.array(pixel_vers_point(ligne.min(), v_milieu,
                                           hauteur / 2, modele))
        droite = np.array(pixel_vers_point(ligne.max() + 1, v_milieu,
                                           hauteur / 2, modele))
        rayon = float(np.linalg.norm(droite - gauche)) / 2
    return axe, hauteur, rayon


def _trou(masque: np.ndarray):
    """Centre (u, v) du plus grand trou du masque, s'il compte, sinon None."""
    import cv2

    contours, hierarchie = cv2.findContours(masque.astype(np.uint8),
                                            cv2.RETR_CCOMP,
                                            cv2.CHAIN_APPROX_SIMPLE)
    if hierarchie is None:
        return None
    exterieur = max(cv2.contourArea(c) for c in contours)
    trous = [c for c, h in zip(contours, hierarchie[0]) if h[3] >= 0]
    if not trous:
        return None
    plus_grand = max(trous, key=cv2.contourArea)
    if cv2.contourArea(plus_grand) < 0.01 * exterieur:   # vu en biais, petit
        return None
    moments = cv2.moments(plus_grand)
    return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


def localiser(masque: np.ndarray, modele: dict):
    """(x, y, hauteur, rayon, direction, forme, centre, trou) : le point à
    saisir, et l'axe de l'objet avec le diamètre de son trou s'il est creux."""
    vs, us = np.nonzero(masque)

    if _est_couche(us, vs, modele):
        # Couché : son épaisseur est à peu près sa largeur (un cylindre).
        # Empreinte prise d'abord sur la table, puis à mi-épaisseur.
        epaisseur = 0.0
        for _ in range(2):
            centre, _, largeur, angle = _rectangle(
                pixels_vers_plan(us, vs, epaisseur / 2, modele))
            epaisseur = largeur
        return (float(centre[0]), float(centre[1]), epaisseur,
                epaisseur / 2, angle, "couché",
                (float(centre[0]), float(centre[1])), 0.0)

    axe, hauteur, rayon = _localiser_debout(us, vs, modele)
    dessus = pixels_vers_plan(us, vs, hauteur, modele)

    # Creux (un anneau) : le masque a un trou. Son centre, ramené sur le plan
    # du dessus, est l'axe de l'objet ; on pince le bord du côté du bras, en
    # travers.
    trou = _trou(masque)
    if trou is not None:
        axe = np.array(pixel_vers_point(*trou, hauteur, modele))
        vers_bras = -axe / np.linalg.norm(axe)
        relatifs = dessus - axe
        le_long = relatifs @ vers_bras
        travers = relatifs @ np.array([-vers_bras[1], vers_bras[0]])
        bord = le_long[(np.abs(travers) < BANDE_BORD_M) & (le_long > 0)]
        if len(bord):
            interieur, exterieur = bord.min(), bord.max()
            point = axe + vers_bras * (interieur + exterieur) / 2
            tangente = float(np.arctan2(vers_bras[0], -vers_bras[1]))
            return (float(point[0]), float(point[1]), hauteur,
                    float(exterieur - interieur) / 2, tangente, "creux",
                    (float(axe[0]), float(axe[1])), 2 * float(interieur))

    # Orientation : l'empreinte sur le plan du dessus. Un objet plus haut
    # que large est rond vu d'en haut, sans orientation utile.
    direction = None
    if hauteur < 2 * rayon * ALLONGEMENT_MIN:
        _, longueur, largeur, angle = _rectangle(dessus)
        if largeur > 0 and longueur / largeur >= ALLONGEMENT_MIN:
            direction = angle
    return (float(axe[0]), float(axe[1]), hauteur, rayon, direction, "debout",
            (float(axe[0]), float(axe[1])), 0.0)


class DetecteurObjets:
    """YOLOE réglé sur une liste de noms ; `detecter` rend des `Objet`."""

    def __init__(self, noms, poids: Path = POIDS):
        from ultralytics import YOLOE

        self.noms = list(noms)
        self.reseau = YOLOE(str(poids))
        self.reseau.set_classes(self.noms, self._encodages())

    def _encodages(self):
        """Encodages texte des noms, lus en cache ou calculés une fois."""
        import torch

        DOSSIER_TEXTES.mkdir(parents=True, exist_ok=True)
        fichiers = [DOSSIER_TEXTES / f"{nom.replace(' ', '_')}.pt"
                    for nom in self.noms]
        manquants = [nom for nom, f in zip(self.noms, fichiers)
                     if not f.exists()]
        if manquants:
            # Ultralytics télécharge MobileCLIP dans le dossier courant s'il
            # ne l'y trouve pas : on se place à côté de celui déjà présent.
            dossier = os.getcwd()
            os.chdir(DOSSIER_MODELES)
            try:
                nouveaux = self.reseau.get_text_pe(manquants)
            finally:
                os.chdir(dossier)
            for i, nom in enumerate(manquants):
                torch.save(nouveaux[:, i:i + 1].clone(),
                           DOSSIER_TEXTES / f"{nom.replace(' ', '_')}.pt")
        return torch.cat([torch.load(f) for f in fichiers], dim=1)

    def detecter(self, image, modele, filtre=None) -> list:
        """Objets reconnus, du plus sûr au moins sûr.

        `filtre(x, y)` écarte ceux que le bras ne doit pas viser ; un objet
        dont la hauteur bute sur HAUTEUR_MAX_M n'est pas debout : écarté.
        """
        resultat = self.reseau.predict(image, conf=CONFIANCE_MIN,
                                       retina_masks=True, verbose=False)[0]
        if resultat.masks is None:
            return []
        objets = []
        for masque, classe, confiance in zip(
                resultat.masks.data.cpu().numpy() > 0.5,
                resultat.boxes.cls.tolist(), resultat.boxes.conf.tolist()):
            if masque.sum() < 50:
                continue
            (x, y, hauteur, rayon, direction, forme, centre,
             trou) = localiser(masque, modele)
            if hauteur >= HAUTEUR_MAX_M - 1e-3:
                continue
            if filtre is not None and not filtre(x, y):
                continue
            objets.append(Objet(self.noms[int(classe)], float(confiance),
                                x, y, hauteur, rayon, direction, forme,
                                masque, centre, trou))
        objets.sort(key=lambda o: o.confiance, reverse=True)
        return objets


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("noms", nargs="+", help="objets à chercher, en anglais")
    parseur.add_argument("--image", help="image à analyser (défaut : caméra)")
    parseur.add_argument("--sortie", help="enregistrer l'image annotée ici")
    args = parseur.parse_args()

    import cv2

    from vision.etalonnage_3d import charger_modele

    modele = charger_modele()
    if args.image:
        image = cv2.imread(args.image)
    else:
        from vision.camera import Camera
        with Camera() as camera:
            image = camera.capturer()
    detecteur = DetecteurObjets(args.noms)
    objets = detecteur.detecter(image, modele)
    if not objets:
        print("Rien trouvé.")
    for o in objets:
        orientation = "rond" if o.direction is None \
            else f"axe à {np.degrees(o.direction):+.0f}°"
        print(f"{o.nom} ({o.confiance:.2f}), {o.forme} : saisie en "
              f"({o.x:+.3f}, {o.y:+.3f}), hauteur {o.hauteur * 100:.1f} cm, "
              f"largeur {o.rayon * 200:.1f} cm, {orientation}")
        if args.sortie:
            u, v = point_vers_pixel(o.x, o.y, o.hauteur_saisie, modele)
            cv2.circle(image, (int(u), int(v)), 5, (0, 255, 0), -1)
        if args.sortie:
            contours, _ = cv2.findContours(o.masque.astype(np.uint8),
                                           cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, (0, 0, 255), 2)
    if args.sortie:
        cv2.imwrite(args.sortie, image)
    return 0


if __name__ == "__main__":
    sys.exit(main())
