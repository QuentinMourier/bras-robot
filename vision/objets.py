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
ALLONGEMENT_MIN = 1.5         # on ne s'oriente que sur un objet allongé


@dataclass
class Objet:
    nom: str
    confiance: float
    x: float                  # axe de l'objet sur la table, repère du bras, m
    y: float
    hauteur: float            # du dessus au-dessus de la table, m
    rayon: float              # demi-largeur vue, m
    direction: float | None   # grand axe sur la table (rad), None si rond
    masque: np.ndarray        # booléen, taille de l'image

    @property
    def hauteur_saisie(self) -> float:
        """Où viser en z : sous le dessus, sans descendre sous la mi-hauteur."""
        return max(self.hauteur - PRISE_SOUS_SOMMET_M, self.hauteur / 2)


def _direction_horizontale(x: float, y: float, modele: dict) -> np.ndarray:
    """Unitaire horizontal de la caméra vers (x, y) : le sens « vers le fond »."""
    import cv2

    R, _ = cv2.Rodrigues(modele["rvec"])
    camera = -R.T @ modele["tvec"]
    d = np.array([x - camera[0], y - camera[1]])
    return d / np.linalg.norm(d)


def _hauteur_au_pixel(x: float, y: float, v_vise: float, modele: dict) -> float:
    """Le z où le point (x, y, z) se projette sur la ligne v_vise de l'image."""
    zs = np.linspace(0.0, HAUTEUR_MAX_M, 501)
    vs = np.array([point_vers_pixel(x, y, z, modele)[1] for z in zs])
    return float(zs[np.argmin(np.abs(vs - v_vise))])


def localiser(masque: np.ndarray, modele: dict):
    """(x, y, hauteur, rayon, direction) d'un objet debout, depuis son masque."""
    import cv2

    vs, us = np.nonzero(masque)
    v_bas, v_haut = vs.max(), vs.min()
    u_bas = us[vs >= v_bas - 3].mean()
    u_haut = us[vs <= v_haut + 3].mean()

    # Deux passes : la première sans rayon donne la hauteur, d'où la ligne
    # de mi-hauteur où mesurer la largeur ; la seconde corrige du rayon.
    rayon, hauteur = 0.0, 0.0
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

    # Orientation : le contour ramené sur le plan du dessus. Un objet debout
    # (plus haut que large) est rond vu d'en haut, sans orientation utile.
    direction = None
    if hauteur < 2 * rayon * ALLONGEMENT_MIN:
        contours, _ = cv2.findContours(masque.astype(np.uint8),
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        bord = max(contours, key=cv2.contourArea)[:, 0, :]
        points = np.array([pixel_vers_point(u, v, hauteur, modele)
                           for u, v in bord], dtype=np.float32)
        (_, _), (a, b), angle_deg = cv2.minAreaRect(points)
        if a < b:
            a, b = b, a
            angle_deg += 90.0
        if b > 0 and a / b >= ALLONGEMENT_MIN:
            direction = float(np.radians(angle_deg))
    return float(axe[0]), float(axe[1]), hauteur, rayon, direction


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
            nouveaux = self.reseau.get_text_pe(manquants)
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
            x, y, hauteur, rayon, direction = localiser(masque, modele)
            if hauteur >= HAUTEUR_MAX_M - 1e-3:
                continue
            if filtre is not None and not filtre(x, y):
                continue
            objets.append(Objet(self.noms[int(classe)], float(confiance),
                                x, y, hauteur, rayon, direction, masque))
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
        print(f"{o.nom} ({o.confiance:.2f}) : ({o.x:+.3f}, {o.y:+.3f}), "
              f"hauteur {o.hauteur * 100:.1f} cm, diamètre "
              f"{o.rayon * 200:.1f} cm, {orientation}")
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
