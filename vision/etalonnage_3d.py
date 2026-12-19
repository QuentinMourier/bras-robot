#!/usr/bin/env python3
"""Étalonnage 3D automatique : un vrai modèle de caméra, sans pointer à la main.

Ce que l'homographie ne savait pas faire
----------------------------------------
L'ancien étalonnage (une homographie, retirée le 27 novembre 2026) reliait les
pixels à UN plan. Un objet plus haut ou
plus bas que ce plan est localisé à côté : 27 à 30 mm pour 3 cm d'écart, trois
fois l'erreur d'étalonnage elle-même. Pire, le relevé du 23 octobre visait
z = 0,085 m mais la pince, affaissée selon la posture, s'est arrêtée entre
0,070 et 0,089 m : les points n'étaient même pas dans le plan supposé, et le
RANSAC n'en a gardé que 6 sur 15.

Ici on ajuste un modèle de caméra complet (focale, centre optique, distorsion,
position et orientation dans le repère du bras). Un pixel devient alors un
RAYON, qu'on coupe avec le plan de la hauteur voulue : la parallaxe disparaît,
et les points n'ont plus besoin d'être dans un même plan — au contraire, il en
faut à plusieurs hauteurs pour que le modèle soit déterminé.

Ce qui remplace le pointage : une pastille verte
------------------------------------------------
Une pastille de couleur franche est collée au bout d'un mors. Le bras parcourt
une grille en 3D, et à chaque pose on relève :
  - les angles RÉELLEMENT lus sur les servos (pas la consigne : c'est l'écart
    entre les deux qui faussait l'ancien relevé) ;
  - la position de la pastille dans l'image, trouvée par seuillage.

La position de la pastille sur la pince n'est pas mesurée : elle fait partie
des inconnues de l'ajustement, exprimée dans le repère de la pince. Pour
qu'elle soit déterminable, la pince doit se présenter sous des orientations
variées — d'où le roulis du poignet que l'on fait alterner d'une pose à
l'autre.

Marche à suivre
---------------
    venv/bin/python -m vision.etalonnage_3d cadrage    # la zone tient-elle ?
    venv/bin/python -m vision.etalonnage_3d capturer   # ~10 min, sans vous
    venv/bin/python -m vision.etalonnage_3d ajuster    # modèle + erreur honnête

L'erreur annoncée est celle d'une validation croisée : chaque point est prédit
par un modèle ajusté SANS lui. C'est la seule qui dise ce qu'on obtiendra sur
un objet jamais vu.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

DOSSIER_DEFAUT = Path("etalonnage_3d")
FICHIER_RELEVE = "releve.json"
FICHIER_MODELE = "camera.json"

COULEUR_PASTILLE = "vert"
SURFACE_MIN_PASTILLE = 12   # px : la pastille ne fait que 25 px pince au loin
DELAI_POSE = 0.8            # s : laisser le bras se poser avant de lire
ROULIS_ALTERNES_DEG = (0.0, 30.0, -30.0)

# Poses « de saisie » : approche plongeante et roulis d'un quart de tour,
# comme `apps.suivi.attraper`, à +/- 30° près. Sans elles, l'étalonnage ne voit
# le roulis qu'entre -37° et +23° et ne peut rien dire de son zéro là où il
# sert vraiment.
ROULIS_SAISIE_DEG = (-30.0, 0.0, 30.0)     # autour du quart de tour
X_SAISIE = (0.19, 0.29, 3)
Y_SAISIE = (-0.13, 0.05, 3)
Z_SAISIE = (0.06, 0.10)

# Grille par défaut, vérifiée par `cadrage` le 27 novembre
# 2026 : la pastille reste dans le champ, loin du portable posé à droite et de
# la multiprise côté mur. Pas sous 5 cm : le point visé est le point de
# préhension, et le bout des mors descend plus bas que lui.
X_DEFAUT = (0.17, 0.31, 5)
Y_DEFAUT = (-0.15, 0.06, 5)
Z_DEFAUT = (0.05, 0.09, 0.13)


# ----------------------------------------------------------------------
# Le modèle : caméra, pastilles, et défauts du bras
# ----------------------------------------------------------------------
#
# Paramètres, dans l'ordre du vecteur ajusté :
#   f, cx, cy          focale (px, pixels carrés) et centre optique
#   k1, k2             distorsion radiale
#   rvec (3), tvec (3) pose du repère du bras dans celui de la caméra
#   verte (3)          pastille du mors fixe, repère de la pince (m)
#   rose (3)           pastille du mors mobile, pince OUVERTE, même repère
#   d2, d3, d4, d5     décalages de zéro des axes 2 à 5 (rad)
#
# Les décalages de zéro sont ce que l'étalonnage apprend du bras lui-même.
# Le zéro de chaque axe a été déduit du milieu de sa course mesurée à la main
# (materiel/etalonnage.py), ce qui suppose l'URDF symétrique : une hypothèse,
# pas une mesure. Pour le roulis, l'écart s'est vu le 28 novembre 2026 : à la
# pré-saisie, roulis d'un quart de tour, la pastille était à 2 cm de l'endroit
# prévu. L'axe 1 n'a pas de décalage : tourner tout le bras autour de la
# verticale revient à tourner la caméra autour de lui, que rvec absorbe déjà.
N_PARAMS = 21
I_VERTE, I_ROSE, I_DECALAGES = slice(11, 14), slice(14, 17), slice(17, 21)

# La distorsion est gardée dans le modèle mais figée à zéro. Mesuré sur le
# relevé du 27 novembre 2026 (68 poses), en validation croisée : k1+k2 donne
# 2,6 mm de médiane, k1 seul 2,6 mm, sans distorsion 2,5 mm. Les données ne la
# réclament pas — la pastille ne couvre que la moitié gauche de l'image — et
# l'ajustement libre sortait k2 = +2,8, valeur absurde qui ferait diverger le
# modèle dès qu'on s'écarte de la zone relevée.
FIGES_TOUJOURS = (3, 4)

DECALAGE_MAX_RAD = np.radians(15.0)   # au-delà, un défaut d'assemblage, pas de zéro


def _deplier(p):
    f, cx, cy, k1, k2 = p[:5]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    dist = np.array([k1, k2, 0.0, 0.0, 0.0])
    return K, dist, p[5:8], p[8:11], p[I_VERTE]


def _points_pastille(poses, pastille):
    """Position de la pastille dans le repère du bras, pour chaque pose 4x4."""
    homogene = np.append(pastille, 1.0)
    return np.ascontiguousarray(
        np.array([T @ homogene for T in poses])[:, :3])


def _poses(angles, decalages, sens_roulis=1.0):
    """Repère de la pince pour chaque jeu de 5 angles, défauts du bras compris."""
    from cinematique.ik import bras as chaine

    corriges = np.array(angles, dtype=float)
    corriges[:, 4] *= sens_roulis
    corriges[:, 1:] += decalages
    return np.array([chaine.forward_kinematics(np.array([0.0, *a, 0.0]))
                     for a in corriges])


def _projeter_points(p, points):
    import cv2

    K, dist, rvec, tvec, _ = _deplier(p)
    pixels, _ = cv2.projectPoints(points, rvec, tvec, K, dist)
    return pixels.reshape(-1, 2)


def _projeter(p, poses, pastille=None):
    """Pixels d'une pastille (la verte par défaut) dans chaque pose."""
    pastille = p[I_VERTE] if pastille is None else pastille
    return _projeter_points(p, _points_pastille(poses, pastille))


class Observations:
    """Ce que l'ajustement doit expliquer : angles lus, et pixels vus."""

    def __init__(self, angles, verts, roses, sens_roulis=1.0):
        self.angles = np.asarray(angles, dtype=float)
        self.verts = np.asarray(verts, dtype=float)      # nan si non vue
        self.roses = np.asarray(roses, dtype=float)
        self.sens_roulis = sens_roulis

    def __len__(self):
        return len(self.angles)

    def sous_ensemble(self, indices):
        return Observations(self.angles[indices], self.verts[indices],
                            self.roses[indices], self.sens_roulis)

    def residus(self, p):
        poses = _poses(self.angles, p[I_DECALAGES], self.sens_roulis)
        morceaux = []
        for pixels, pastille in ((self.verts, p[I_VERTE]),
                                 (self.roses, p[I_ROSE])):
            vus = ~np.isnan(pixels[:, 0])
            if vus.any():
                morceaux.append((_projeter(p, poses[vus], pastille)
                                 - pixels[vus]).ravel())
        return np.concatenate(morceaux)


def _libres(obs, decalages: bool):
    figes = set(FIGES_TOUJOURS)
    if np.isnan(obs.roses[:, 0]).all():
        figes |= set(range(I_ROSE.start, I_ROSE.stop))
    if not decalages:
        figes |= set(range(I_DECALAGES.start, I_DECALAGES.stop))
    return np.array([i for i in range(N_PARAMS) if i not in figes])


def _ajuster(obs, depart, decalages: bool = True, libres=None):
    """Moindres carrés robustes sur l'erreur de reprojection, en pixels.

    `libres` restreint au besoin les paramètres ajustés (indices du vecteur).
    """
    from scipy.optimize import least_squares

    complet = np.array(depart, dtype=float)
    libres = _libres(obs, decalages) if libres is None else np.asarray(libres)
    bas = np.full(len(libres), -np.inf)
    haut = np.full(len(libres), np.inf)
    for j, i in enumerate(libres):
        if I_DECALAGES.start <= i < I_DECALAGES.stop:
            bas[j], haut[j] = -DECALAGE_MAX_RAD, DECALAGE_MAX_RAD
    complet[libres] = np.clip(complet[libres], bas, haut)

    def residus(valeurs):
        complet[libres] = valeurs
        return obs.residus(complet)

    resultat = least_squares(residus, complet[libres], loss="soft_l1",
                             f_scale=2.0, x_scale="jac", bounds=(bas, haut))
    complet[libres] = resultat.x
    return complet


def _depart(obs, taille_image):
    """Point de départ, en deux temps : la caméra, puis la pastille rose.

    1. PnP sur la seule pastille verte, focale supposée. Deux focales sont
       essayées, celles du Camera Module 3 standard (~940 px sur 1280 de large)
       et grand angle (~550 px) : l'ajustement part mal d'une focale fausse
       d'un facteur deux.
    2. La caméra figée, la pastille rose seule, depuis plusieurs points de
       départ autour de la verte. Tout ajuster d'un coup avec une pastille rose
       placée au hasard a divergé le 28 novembre 2026 (focale de 107 px).
    """
    import cv2

    largeur, hauteur = taille_image
    vertes = Observations(obs.angles, obs.verts,
                          np.full_like(obs.roses, np.nan), obs.sens_roulis)
    vus = ~np.isnan(obs.verts[:, 0])
    poses = _poses(obs.angles[vus], np.zeros(4), obs.sens_roulis)
    points = _points_pastille(poses, np.zeros(3))
    meilleur, meilleure_erreur = None, np.inf
    for focale in (940.0, 550.0):
        K = np.array([[focale, 0, largeur / 2], [0, focale, hauteur / 2],
                      [0, 0, 1.0]])
        ok, rvec, tvec, _ = cv2.solvePnPRansac(points, obs.verts[vus], K, None,
                                               reprojectionError=25.0)
        if not ok:
            continue
        p = np.zeros(N_PARAMS)
        p[:3] = focale, largeur / 2, hauteur / 2
        p[5:8], p[8:11] = rvec.ravel(), tvec.ravel()
        p = _ajuster(vertes, p, decalages=False)
        erreur = np.median(np.abs(vertes.residus(p)))
        if erreur < meilleure_erreur:
            meilleur, meilleure_erreur = p, erreur
    if meilleur is None or np.isnan(obs.roses[:, 0]).all():
        return meilleur

    roses = Observations(obs.angles, np.full_like(obs.verts, np.nan),
                         obs.roses, obs.sens_roulis)
    libres = np.arange(I_ROSE.start, I_ROSE.stop)
    essais = []
    for depart in ((-0.03, 0, 0), (0.03, 0, 0), (0, -0.03, 0), (0, 0.03, 0),
                   (-0.03, 0, -0.03), (-0.03, 0, 0.03), (0, 0, -0.05)):
        q = meilleur.copy()
        q[I_ROSE] = meilleur[I_VERTE] + np.array(depart)
        q = _ajuster(roses, q, decalages=False, libres=libres)
        essais.append((np.median(np.abs(roses.residus(q))), q))
    return min(essais, key=lambda e: e[0])[1]


def charger_modele(dossier: Path = DOSSIER_DEFAUT) -> dict:
    """Le modèle enregistré par `ajuster`, prêt pour `pixel_vers_point`."""
    donnees = json.loads((Path(dossier) / FICHIER_MODELE).read_text(
        encoding="utf-8"))
    donnees["K"] = np.array(donnees["K"])
    donnees["dist"] = np.array(donnees["dist"])
    donnees["rvec"] = np.array(donnees["rvec"])
    donnees["tvec"] = np.array(donnees["tvec"])
    return donnees


def pixel_vers_point(u: float, v: float, z: float, modele: dict) -> tuple:
    """Un pixel -> le point (x, y) du plan horizontal de hauteur z, en mètres.

    C'est ce qui remplace `pixel_vers_table` : le pixel désigne un rayon, et
    l'on choisit le plan selon l'objet — la hauteur de son dessus si c'est
    lui que l'on voit.
    """
    import cv2

    normalise = cv2.undistortPoints(
        np.array([[[float(u), float(v)]]]), modele["K"], modele["dist"])[0][0]
    R, _ = cv2.Rodrigues(modele["rvec"])
    centre = -R.T @ modele["tvec"]                      # caméra, repère bras
    direction = R.T @ np.array([normalise[0], normalise[1], 1.0])
    t = (z - centre[2]) / direction[2]
    point = centre + t * direction
    return float(point[0]), float(point[1])


def point_vers_pixel(x: float, y: float, z: float, modele: dict) -> tuple:
    """Le chemin inverse : un point du repère du bras -> son pixel."""
    import cv2

    pixel, _ = cv2.projectPoints(np.array([[x, y, z]], dtype=float),
                                 modele["rvec"], modele["tvec"],
                                 modele["K"], modele["dist"])
    return float(pixel[0, 0, 0]), float(pixel[0, 0, 1])


# ----------------------------------------------------------------------
# 0. Contrôle du cadrage
# ----------------------------------------------------------------------
def cmd_cadrage(args):
    """Promène la pince aux coins de la zone et en fait une planche-contact.

    À lancer avant `capturer`, et après chaque déplacement de la caméra : rien
    n'est plus frustrant que de dérouler quinze points pour s'apercevoir à la
    fin que la pince sortait du champ. Cinq positions suffisent à le voir.

    Les vignettes sont assemblées en une seule image, plus simple à regarder
    de loin qu'une poignée de fichiers séparés.
    """
    import cv2

    from materiel.approche import aller_asservi
    from materiel.asservissement import asservissement_pour
    from materiel.servos import BrasServos
    from materiel.simulation import BrasSimule
    from vision.camera import Camera

    x0, x1 = args.x[0], args.x[1]
    y0, y1 = args.y[0], args.y[1]
    stations = [("avant-gauche", x0, y0), ("avant-droit", x1, y0),
                ("centre", (x0 + x1) / 2, (y0 + y1) / 2),
                ("arriere-droit", x1, y1), ("arriere-gauche", x0, y1)]

    bras = BrasSimule(bavard=False) if args.simu else BrasServos(args.port,
                                                                 bavard=False)
    vignettes = []
    try:
        with Camera() as camera, asservissement_pour(bras) as asser:
            for nom, x, y in stations:
                if not aller_asservi(asser, x, y, args.z):
                    print(f"  {nom:<14} ({x:+.2f}, {y:+.2f}) inatteignable")
                    continue
                time.sleep(DELAI_POSE)
                image = camera.capturer()
                reelle = bras.position_pince()
                cv2.putText(image, f"{nom}  ({reelle[0]:+.2f}, {reelle[1]:+.2f})",
                            (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                            (0, 0, 0), 6)
                cv2.putText(image, f"{nom}  ({reelle[0]:+.2f}, {reelle[1]:+.2f})",
                            (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                            (0, 255, 255), 2)
                vignettes.append(image)
                print(f"  {nom:<14} ({reelle[0]:+.3f}, {reelle[1]:+.3f}) photographié")
    except KeyboardInterrupt:
        bras.stop()
        print("\nInterrompu : le bras est figé sur place.")
    finally:
        bras.close()

    if not vignettes:
        print("Aucune position atteinte.")
        return 1

    # Planche-contact : deux colonnes, demi-résolution.
    reduites = [cv2.resize(v, (v.shape[1] // 2, v.shape[0] // 2))
                for v in vignettes]
    h, l = reduites[0].shape[:2]
    lignes = []
    for i in range(0, len(reduites), 2):
        paire = reduites[i:i + 2]
        if len(paire) == 1:
            paire.append(np.zeros_like(reduites[0]))
        lignes.append(np.hstack(paire))
    planche = np.vstack(lignes)

    chemin = Path(args.sortie)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(chemin), planche)
    print(f"\nPlanche-contact ({len(vignettes)} vues) : {chemin}")
    print("La pince doit être visible ET entière sur chacune, sans toucher "
          "les bords.")
    return 0


# ----------------------------------------------------------------------
# 1. Capture
# ----------------------------------------------------------------------
def grille_atteignable(x_spec, y_spec, z: float):
    """Points (x, y) de la grille que le back-end accepterait vraiment.

    Filtre par les mêmes contrôles que `BrasServos.aller_a` (convergence de
    l'IK et butées mesurées), pour ne pas lancer le bras vers des cibles qu'il
    refusera. Les points sont rendus en serpentin : deux points consécutifs
    sont voisins, ce qui évite les grands écarts articulaires refusés par
    ECART_MAX_DEG.
    """
    from cinematique.ik import angles_utiles
    from cinematique.securite import ik_est_valide
    from materiel.etalonnage import AXES_BRAS, angles_vers_degres, limiter

    points = []
    for i, y in enumerate(np.linspace(*y_spec[:2], int(y_spec[2]))):
        xs = np.linspace(*x_spec[:2], int(x_spec[2]))
        if i % 2:                      # serpentin
            xs = xs[::-1]
        for x in xs:
            ok, solution, _, _ = ik_est_valide(float(x), float(y), z)
            if not ok:
                continue
            degres = angles_vers_degres(angles_utiles(solution))
            if any(limiter(sid, degres[sid])[1] for sid in AXES_BRAS):
                continue
            points.append((round(float(x), 4), round(float(y), 4)))
    return points


def grille_3d(x_spec, y_spec, hauteurs):
    """Points atteignables, en serpentin par étage, étages enchaînés."""
    points = []
    for i, z in enumerate(hauteurs):
        etage = grille_atteignable(x_spec, y_spec, z)
        if i % 2:
            etage = etage[::-1]      # le serpentin continue d'un étage à l'autre
        points += [(x, y, z) for x, y in etage]
    return points


def poses_de_saisie(x_spec, y_spec, hauteurs, roulis_deg=ROULIS_SAISIE_DEG):
    """Postures de saisie atteignables et sûres : [(x, y, z, 5 angles)]."""
    from cinematique.ik import (angles_pour_oriente, angles_utiles,
                                direction_approche_par_dessus, position_de)
    from cinematique.securite import posture_sure
    from materiel.etalonnage import (AXES_BRAS, ZERO_DEG, angles_vers_degres,
                                     limiter, servo_vers_urdf)

    poses = []
    for z in hauteurs:
        for x, y in grille_atteignable(x_spec, y_spec, z):
            direction = direction_approche_par_dessus(x, y)
            for decalage in roulis_deg:
                depart = np.zeros(7)
                depart[5] = servo_vers_urdf(5, ZERO_DEG[5] - 90.0 + decalage)
                solution = angles_pour_oriente(x, y, z, direction,
                                               angles_initiaux=depart)
                angles = angles_utiles(solution)
                degres = angles_vers_degres(angles)
                if np.linalg.norm(position_de(solution) - (x, y, z)) > 0.015 \
                        or any(limiter(sid, degres[sid])[1] for sid in AXES_BRAS) \
                        or not posture_sure(angles)[0]:
                    continue
                poses.append((x, y, z, angles))
    return poses


def cmd_capturer(args):
    """Promène les pastilles dans l'espace et relève angles réels et pixels."""
    import cv2

    from materiel.approche import (aller_angles_asservi, aller_asservi,
                                   aller_au_repos_asservi,
                                   revenir_au_neutre_asservi)
    from materiel.asservissement import asservissement_pour
    from materiel.etalonnage import (AXES_BRAS, angles_vers_degres,
                                     degres_vers_angles)
    from materiel.servos import BrasServos
    from vision.camera import Camera
    from vision.detection import DetecteurCouleur

    dossier = Path(args.dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    taches = [(x, y, z, None) for x, y, z in grille_3d(args.x, args.y, args.z)]
    if not args.sans_saisie:
        taches += poses_de_saisie(X_SAISIE, Y_SAISIE, Z_SAISIE)
    print(f"{len(taches)} poses, dont "
          f"{sum(1 for t in taches if t[3] is not None)} de saisie.\n")

    verte = DetecteurCouleur("pastille", surface_min=SURFACE_MIN_PASTILLE)
    rose = DetecteurCouleur("rose", surface_min=SURFACE_MIN_PASTILLE)
    bras = BrasServos(args.port, bavard=False)
    releves = []
    prefixe, alternes = "p", ROULIS_ALTERNES_DEG
    if args.ajouter:
        # Compléter le relevé existant (autre zone) au lieu de l'écraser ; le
        # poignet retourné d'un demi-tour sert aux échecs (apps.echecs).
        releves = json.loads((dossier / FICHIER_RELEVE).read_text(
            encoding="utf-8"))["points"]
        prefixe = "q" + time.strftime("%m%d%H%M") + "_"
        alternes = ROULIS_ALTERNES_DEG + tuple(
            r + 180.0 for r in ROULIS_ALTERNES_DEG)
    try:
        with Camera() as camera, asservissement_pour(bras) as asser:
            # Pince ouverte de bout en bout : c'est ainsi qu'elle arrive à la
            # pré-saisie, et la pastille rose n'est rigide que pince figée.
            bras.ouvrir_pince()
            consigne = asser.etat()["consigne_deg"]
            roulis_base = degres_vers_angles(
                {sid: consigne[sid] for sid in AXES_BRAS})[4]
            for i, (x, y, z, angles) in enumerate(taches):
                if angles is None:
                    asser.tourner_poignet(roulis_base + np.radians(
                        alternes[i % len(alternes)]))
                    atteint = aller_asservi(asser, x, y, z) or (
                        revenir_au_neutre_asservi(asser)
                        and aller_asservi(asser, x, y, z))
                else:
                    atteint = aller_angles_asservi(asser,
                                                   angles_vers_degres(angles))
                if not atteint:
                    print(f"  {i:>3}. ({x:+.3f}, {y:+.3f}, {z:+.3f}) "
                          "non atteint, ignoré")
                    if not asser.etat()["tourne"]:
                        print(f"Boucle arrêtée : {asser.motif_arret}")
                        break
                    continue
                time.sleep(DELAI_POSE)
                degres = bras.degres_servo()
                image = camera.capturer()
                verts = verte.detecter_plusieurs(image)
                roses = rose.detecter_plusieurs(image)
                nom = f"{prefixe}{i:03d}.jpg"
                cv2.imwrite(str(dossier / nom), image)
                releves.append({
                    "fichier": nom,
                    "saisie": angles is not None,
                    "degres": {str(sid): round(float(d), 3)
                               for sid, d in degres.items()},
                    "candidats": [[round(c.u, 1), round(c.v, 1), round(c.aire)]
                                  for c in verts],
                    "roses": [[round(c.u, 1), round(c.v, 1), round(c.aire)]
                              for c in roses]})
                print(f"  {i:>3}. ({x:+.3f}, {y:+.3f}, {z:+.3f})"
                      f"{'  saisie' if angles is not None else ''}  "
                      f"verte {'vue' if verts else 'NON VUE'}, "
                      f"rose {'vue' if roses else 'NON VUE'}")
            aller_au_repos_asservi(asser)
    except KeyboardInterrupt:
        bras.stop()
        print("\nInterrompu : le bras est figé sur place.")
    finally:
        bras.close()
        # Enregistré même après une interruption : chaque pose coûte du temps.
        (dossier / FICHIER_RELEVE).write_text(json.dumps(
            {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "points": releves},
            indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    vus = sum(1 for r in releves if r["candidats"])
    roses_vues = sum(1 for r in releves if r["roses"])
    print(f"\n{len(releves)} poses relevées, verte vue sur {vus}, rose sur "
          f"{roses_vues}. Étape suivante :\n"
          f"    venv/bin/python -m vision.etalonnage_3d ajuster")
    return 0


# ----------------------------------------------------------------------
# 2. Ajustement
# ----------------------------------------------------------------------
def _fond(candidats_par_pose, part: float = 0.3, rayon_px: float = 6.0):
    """Pixels où une tache revient dans plus de `part` des poses : le décor.

    La pince bouge d'une pose à l'autre, le décor non. Relevé du 28 novembre
    2026 : dans 105 poses sur 111, la plus grosse tache « verte » était un
    objet immobile en haut à droite de l'image.
    """
    tous = [np.array(c, dtype=float)[:, :2] for c in candidats_par_pose if c]
    if not tous:
        return np.zeros((0, 2))
    points = np.vstack(tous)
    fixes = []
    for point in points:
        if any(np.hypot(*(point - f)) < rayon_px for f in fixes):
            continue
        presences = sum(1 for c in tous
                        if (np.linalg.norm(c - point, axis=1) < rayon_px).any())
        if presences > part * len(candidats_par_pose):
            fixes.append(point)
    return np.array(fixes).reshape(-1, 2)


def _choisir(candidats_par_pose, predits=None, fond=None):
    """Un pixel par pose : le plus gros candidat, ou le plus proche du modèle.

    D'autres taches de la même couleur traînent dans le champ (une touche du
    portable, un objet rose au fond). Celles du décor sont écartées d'emblée
    (voir `_fond`). Au premier passage on prend la plus grosse des autres ;
    ensuite, celle que le modèle déjà ajusté attend. nan si aucune.
    """
    pixels = np.full((len(candidats_par_pose), 2), np.nan)
    for i, candidats in enumerate(candidats_par_pose):
        if not candidats:
            continue
        candidats = np.array(candidats, dtype=float)[:, :2]
        if fond is not None and len(fond):
            candidats = candidats[[np.min(np.linalg.norm(fond - c, axis=1))
                                   >= 6.0 for c in candidats]]
            if not len(candidats):
                continue
        if predits is None:
            pixels[i] = candidats[0]
        else:
            pixels[i] = candidats[np.argmin(
                np.linalg.norm(candidats - predits[i], axis=1))]
    return pixels


def _ecarter_aberrants(obs, p):
    """Oublie les pixels trop loin du modèle : reflet, autre tache colorée."""
    poses = _poses(obs.angles, p[I_DECALAGES], obs.sens_roulis)
    for pixels, pastille in ((obs.verts, p[I_VERTE]), (obs.roses, p[I_ROSE])):
        vus = ~np.isnan(pixels[:, 0])
        if not vus.any():
            continue
        ecarts = np.linalg.norm(_projeter(p, poses, pastille) - pixels, axis=1)
        seuil = max(4.0, 4.0 * np.nanmedian(ecarts))
        pixels[vus & ~(ecarts <= seuil)] = np.nan


def _validation_croisee(obs, p, decalages: bool, blocs: int = 5):
    """Erreur (mm) de chaque pixel prédit par un modèle ajusté sans sa pose.

    On renvoie le pixel sur le plan de la hauteur vraie de la pastille, et on
    compare au point que donne la cinématique : c'est l'erreur qui compte pour
    saisir.
    """
    ordre = np.random.default_rng(0).permutation(len(obs))
    erreurs = []
    for b in range(blocs):
        test = ordre[b::blocs]
        q = _ajuster(obs.sous_ensemble(np.setdiff1d(ordre, test)), p, decalages)
        modele = _modele(q)
        essai = obs.sous_ensemble(test)
        poses = _poses(essai.angles, q[I_DECALAGES], essai.sens_roulis)
        for pixels, pastille in ((essai.verts, q[I_VERTE]),
                                 (essai.roses, q[I_ROSE])):
            vrais = _points_pastille(poses, pastille)
            for (u, v), vrai in zip(pixels, vrais):
                if np.isnan(u):
                    continue
                x, y = pixel_vers_point(u, v, vrai[2], modele)
                erreurs.append(np.hypot(x - vrai[0], y - vrai[1]) * 1000)
    return np.array(erreurs)


def decalages_appliques() -> dict:
    """Décalages de zéro déjà appliqués au bras, en degrés, par axe."""
    from materiel.etalonnage import FICHIER_DECALAGES

    try:
        donnees = json.loads(FICHIER_DECALAGES.read_text(encoding="utf-8"))
        return {int(sid): float(d) for sid, d in donnees["degres"].items()}
    except (FileNotFoundError, KeyError, ValueError):
        return {}


def cmd_ajuster(args):
    """Ajuste caméra, pastilles et zéros du bras ; validation croisée."""
    from materiel.etalonnage import FICHIER_DECALAGES, degres_vers_angles

    dossier = Path(args.dossier)
    releve = json.loads((dossier / FICHIER_RELEVE).read_text(encoding="utf-8"))
    releves = [r for r in releve["points"] if r["candidats"] or r.get("roses")]
    if len(releves) < 12:
        print(f"{len(releves)} poses où une pastille est vue : trop peu. "
              "Il en faut au moins une douzaine.")
        return 1

    # Les degrés bruts, convertis avec les zéros ACTUELS : les décalages
    # trouvés s'ajoutent donc à ceux déjà appliqués. Les anciens relevés
    # n'ont que les angles.
    angles = [degres_vers_angles({int(k): v for k, v in r["degres"].items()})
              if "degres" in r else r["angles"] for r in releves]
    verts = [r["candidats"] for r in releves]
    roses = [r.get("roses", []) for r in releves]
    taille = (1280, 720)

    fond_vert, fond_rose = _fond(verts), _fond(roses)
    if len(fond_vert) or len(fond_rose):
        print(f"Taches immobiles écartées (décor) : {len(fond_vert)} vertes, "
              f"{len(fond_rose)} roses.")
    resultats = {}
    for sens in (1.0, -1.0):
        obs = Observations(angles, _choisir(verts, fond=fond_vert),
                           _choisir(roses, fond=fond_rose), sens)
        p = _depart(obs, taille)
        if p is None:
            print("Aucun point de départ trouvé : la pastille est-elle vue ?")
            return 1
        # Re-choix des candidats guidé par le modèle, puis écart des aberrants.
        poses = _poses(obs.angles, p[I_DECALAGES], sens)
        obs.verts = _choisir(verts, _projeter(p, poses), fond_vert)
        obs.roses = _choisir(roses, _projeter(p, poses, p[I_ROSE]), fond_rose)
        p = _ajuster(obs, p, decalages=False)
        _ecarter_aberrants(obs, p)
        sans = _ajuster(obs, p, decalages=False)
        avec = _ajuster(obs, sans, decalages=True)
        resultats[sens] = {
            "obs": obs, "sans": sans, "avec": avec,
            "cv_sans": _validation_croisee(obs, sans, False),
            "cv_avec": _validation_croisee(obs, avec, True)}

    print(f"{len(releves)} poses ; pastilles retenues : verte "
          f"{int((~np.isnan(resultats[1.0]['obs'].verts[:, 0])).sum())}, rose "
          f"{int((~np.isnan(resultats[1.0]['obs'].roses[:, 0])).sum())}.\n")
    print("Validation croisée (5 blocs), erreur sur la table :")
    for sens, r in resultats.items():
        for cle, nom in (("cv_sans", "zéros tels quels"),
                         ("cv_avec", "zéros appris   ")):
            e = r[cle]
            print(f"  roulis {'direct ' if sens > 0 else 'inversé'}, {nom} : "
                  f"médiane {np.median(e):5.1f} mm, 90 % sous "
                  f"{np.percentile(e, 90):5.1f} mm")

    r = resultats[1.0]
    if np.median(resultats[-1.0]["cv_avec"]) < 0.8 * np.median(r["cv_avec"]):
        print("\nATTENTION : le roulis INVERSÉ explique nettement mieux les "
              "données. SENS[5] dans materiel/etalonnage.py est probablement "
              "faux ; rien n'est appliqué tant qu'il n'est pas corrigé.")
        return 1

    # Les zéros appris ne sont retenus que s'ils améliorent nettement la
    # prédiction de poses jamais vues : sinon, ils ne font qu'épouser le bruit.
    apprendre = np.median(r["cv_avec"]) < 0.9 * np.median(r["cv_sans"])
    if apprendre and decalages_appliques() \
            and any("degres" not in releve for releve in releves):
        # Un ancien relevé n'a que des angles, calculés avec les zéros d'alors :
        # ses décalages ne s'ajoutent pas à ceux appliqués depuis.
        print("\nRelevé sans degrés bruts alors que des zéros sont déjà "
              "appliqués : zéros appris non retenus. Refaites `capturer`.")
        apprendre = False
    p, erreurs = (r["avec"], r["cv_avec"]) if apprendre \
        else (r["sans"], r["cv_sans"])
    decalages_deg = np.degrees(p[I_DECALAGES]) if apprendre else np.zeros(4)
    if np.median(erreurs) > 20.0:
        # Garde-fou : un ajustement divergé a déjà écrasé un modèle valable.
        print(f"\nErreur médiane de {np.median(erreurs):.0f} mm : ajustement "
              "manqué, rien n'est enregistré.")
        return 1

    K = _deplier(p)[0]
    print(f"\nFocale {K[0, 0]:.0f} px, centre ({K[0, 2]:.0f}, {K[1, 2]:.0f})")
    for nom, i in (("verte (mors fixe)", I_VERTE), ("rose (mors mobile)", I_ROSE)):
        c = p[i] * 1000
        print(f"Pastille {nom:<19}: ({c[0]:+.1f}, {c[1]:+.1f}, {c[2]:+.1f}) mm")
    if apprendre:
        print("Zéros appris : " + ", ".join(
            f"axe {sid} {d:+.2f}°" for sid, d in zip((2, 3, 4, 5), decalages_deg)))
    else:
        print("Zéros appris non retenus : ils n'améliorent pas la validation "
              "croisée de 10 %.")

    # Le modèle de caméra a été ajusté avec ces décalages dans la cinématique :
    # il ne vaut qu'avec eux appliqués au bras. Les deux fichiers vont ensemble.
    cumules = decalages_appliques()
    for sid, d in zip((2, 3, 4, 5), decalages_deg):
        cumules[sid] = round(cumules.get(sid, 0.0) + float(d), 3)
    FICHIER_DECALAGES.write_text(json.dumps(
        {"date": time.strftime("%Y-%m-%d %H:%M:%S"),
         "note": "décalages de zéro appris par vision.etalonnage_3d, à "
                 "ajouter aux zéros de materiel/etalonnage.py ; vont avec "
                 f"{dossier / FICHIER_MODELE}",
         "degres": {str(sid): d for sid, d in sorted(cumules.items())}},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sortie = _modele(p)
    sortie.update({
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_points": int(len(releves)),
        "erreur_croisee_mm": {
            "mediane": round(float(np.median(erreurs)), 2),
            "p90": round(float(np.percentile(erreurs, 90)), 2),
            "max": round(float(erreurs.max()), 2)},
        "pastille_m": [round(float(c), 5) for c in p[I_VERTE]],
        "rose_m": [round(float(c), 5) for c in p[I_ROSE]],
        "decalages_deg": cumules})
    for cle in ("K", "dist", "rvec", "tvec"):
        sortie[cle] = np.asarray(sortie[cle]).tolist()
    (dossier / FICHIER_MODELE).write_text(
        json.dumps(sortie, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"\nModèle enregistré dans {dossier / FICHIER_MODELE}, zéros dans "
          f"{FICHIER_DECALAGES.name}")
    return 0


def _modele(p) -> dict:
    K, dist, rvec, tvec, _ = _deplier(p)
    return {"K": K, "dist": dist, "rvec": np.asarray(rvec, dtype=float),
            "tvec": np.asarray(tvec, dtype=float)}


# ----------------------------------------------------------------------
def construire_parseur():
    parseur = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("--dossier", default=str(DOSSIER_DEFAUT))
    parseur.add_argument("--port", default="/dev/ttyACM0")
    sous = parseur.add_subparsers(dest="commande", required=True)

    p = sous.add_parser("cadrage",
                        help="vérifie que la zone tient dans le champ")
    p.add_argument("--z", type=float, default=Z_DEFAUT[0])
    p.add_argument("--x", type=float, nargs=2, default=X_DEFAUT[:2],
                   metavar=("DEBUT", "FIN"))
    p.add_argument("--y", type=float, nargs=2, default=Y_DEFAUT[:2],
                   metavar=("DEBUT", "FIN"))
    p.add_argument("--sortie", default="cadrage.jpg")
    p.add_argument("--simu", action="store_true",
                   help="bras simulé : éprouve l'outil, sans rapport avec "
                        "les photos")
    p.set_defaults(fonction=cmd_cadrage)

    p = sous.add_parser("capturer",
                        help="parcourt une grille 3D et relève la pastille")
    p.add_argument("--x", type=float, nargs=3, default=X_DEFAUT,
                   metavar=("DEBUT", "FIN", "N"))
    p.add_argument("--y", type=float, nargs=3, default=Y_DEFAUT,
                   metavar=("DEBUT", "FIN", "N"))
    p.add_argument("--z", type=float, nargs="+", default=Z_DEFAUT,
                   help="hauteurs des étages, en m")
    p.add_argument("--sans-saisie", action="store_true",
                   help="sans les poses de saisie (roulis d'un quart de tour)")
    p.add_argument("--ajouter", action="store_true",
                   help="compléter le relevé existant au lieu de l'écraser")
    p.set_defaults(fonction=cmd_capturer)

    p = sous.add_parser("ajuster",
                        help="ajuste le modèle de caméra, validation croisée")
    p.set_defaults(fonction=cmd_ajuster)
    return parseur


def main():
    args = construire_parseur().parse_args()
    return args.fonction(args)


if __name__ == "__main__":
    sys.exit(main())
