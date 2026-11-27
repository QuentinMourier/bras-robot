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

# Grille par défaut, vérifiée par `cadrage` le 27 novembre
# 2026 : la pastille reste dans le champ, loin du portable posé à droite et de
# la multiprise côté mur. Pas sous 5 cm : le point visé est le point de
# préhension, et le bout des mors descend plus bas que lui.
X_DEFAUT = (0.17, 0.31, 5)
Y_DEFAUT = (-0.15, 0.06, 5)
Z_DEFAUT = (0.05, 0.09, 0.13)


# ----------------------------------------------------------------------
# Le modèle de caméra
# ----------------------------------------------------------------------
#
# Paramètres, dans l'ordre du vecteur ajusté :
#   f, cx, cy          focale (px, pixels carrés) et centre optique
#   k1, k2             distorsion radiale
#   rvec (3), tvec (3) pose du repère du bras dans celui de la caméra
#   pastille (3)       position de la pastille dans le repère de la pince (m)
N_PARAMS = 14

# La distorsion est gardée dans le modèle mais figée à zéro. Mesuré sur le
# relevé du 27 novembre 2026 (68 poses), en validation croisée : k1+k2 donne
# 2,6 mm de médiane, k1 seul 2,6 mm, sans distorsion 2,5 mm. Les données ne la
# réclament pas — la pastille ne couvre que la moitié gauche de l'image — et
# l'ajustement libre sortait k2 = +2,8, valeur absurde qui ferait diverger le
# modèle dès qu'on s'écarte de la zone relevée.
LIBRES = np.array([i for i in range(N_PARAMS) if i not in (3, 4)])


def _deplier(p):
    f, cx, cy, k1, k2 = p[:5]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    dist = np.array([k1, k2, 0.0, 0.0, 0.0])
    return K, dist, p[5:8], p[8:11], p[11:14]


def _points_pastille(poses, pastille):
    """Position de la pastille dans le repère du bras, pour chaque pose 4x4."""
    homogene = np.append(pastille, 1.0)
    return np.ascontiguousarray(
        np.array([T @ homogene for T in poses])[:, :3])


def _projeter(p, poses):
    import cv2

    K, dist, rvec, tvec, pastille = _deplier(p)
    points = _points_pastille(poses, pastille)
    pixels, _ = cv2.projectPoints(points, rvec, tvec, K, dist)
    return pixels.reshape(-1, 2)


def _ajuster(poses, pixels, depart):
    """Moindres carrés robustes sur l'erreur de reprojection, en pixels."""
    from scipy.optimize import least_squares

    complet = np.array(depart, dtype=float)

    def residus(libres):
        complet[LIBRES] = libres
        return (_projeter(complet, poses) - pixels).ravel()

    resultat = least_squares(residus, complet[LIBRES], loss="soft_l1",
                             f_scale=2.0, x_scale="jac")
    complet[LIBRES] = resultat.x
    return complet


def _depart(poses, pixels, taille_image):
    """Point de départ : PnP avec une focale supposée, pastille au centre.

    Deux focales sont essayées, celles du Camera Module 3 standard (~940 px
    sur 1280 de large) et grand angle (~550 px) : on ne sait pas laquelle est
    montée, et l'ajustement part mal d'une focale fausse d'un facteur deux.
    """
    import cv2

    largeur, hauteur = taille_image
    meilleur, meilleure_erreur = None, np.inf
    for focale in (940.0, 550.0):
        K = np.array([[focale, 0, largeur / 2], [0, focale, hauteur / 2],
                      [0, 0, 1.0]])
        points = _points_pastille(poses, np.zeros(3))
        ok, rvec, tvec, _ = cv2.solvePnPRansac(points, pixels, K, None,
                                               reprojectionError=25.0)
        if not ok:
            continue
        p = np.concatenate([[focale, largeur / 2, hauteur / 2, 0.0, 0.0],
                            rvec.ravel(), tvec.ravel(), np.zeros(3)])
        p = _ajuster(poses, pixels, p)
        erreur = np.median(np.linalg.norm(_projeter(p, poses) - pixels, axis=1))
        if erreur < meilleure_erreur:
            meilleur, meilleure_erreur = p, erreur
    return meilleur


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


def cmd_capturer(args):
    """Promène la pastille dans l'espace et relève angles réels et pixels."""
    import cv2

    from materiel.approche import (aller_asservi, aller_au_repos_asservi,
                                   revenir_au_neutre_asservi)
    from materiel.asservissement import asservissement_pour
    from materiel.etalonnage import AXES_BRAS, degres_vers_angles
    from materiel.servos import BrasServos
    from vision.camera import Camera
    from vision.detection import DetecteurCouleur

    dossier = Path(args.dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    points = grille_3d(args.x, args.y, args.z)
    print(f"{len(points)} poses atteignables sur {len(args.z)} hauteurs.\n")

    detecteur = DetecteurCouleur(COULEUR_PASTILLE,
                                 surface_min=SURFACE_MIN_PASTILLE)
    bras = BrasServos(args.port, bavard=False)
    releves = []
    try:
        with Camera() as camera, asservissement_pour(bras) as asser:
            consigne = asser.etat()["consigne_deg"]
            roulis_base = degres_vers_angles(
                {sid: consigne[sid] for sid in AXES_BRAS})[4]
            for i, (x, y, z) in enumerate(points):
                roulis = roulis_base + np.radians(
                    ROULIS_ALTERNES_DEG[i % len(ROULIS_ALTERNES_DEG)])
                asser.tourner_poignet(roulis)
                if not (aller_asservi(asser, x, y, z)
                        or (revenir_au_neutre_asservi(asser)
                            and aller_asservi(asser, x, y, z))):
                    print(f"  {i:>3}. ({x:+.3f}, {y:+.3f}, {z:+.3f}) "
                          "inatteignable, ignoré")
                    if not asser.etat()["tourne"]:
                        print(f"Boucle arrêtée : {asser.motif_arret}")
                        break
                    continue
                time.sleep(DELAI_POSE)
                angles = bras.lire_positions()
                image = camera.capturer()
                candidats = detecteur.detecter_plusieurs(image)
                nom = f"p{i:03d}.jpg"
                cv2.imwrite(str(dossier / nom), image)
                releves.append({
                    "fichier": nom,
                    "angles": [round(float(a), 5) for a in angles],
                    "candidats": [[round(c.u, 1), round(c.v, 1), round(c.aire)]
                                  for c in candidats]})
                vu = (f"pastille ({candidats[0].u:.0f}, {candidats[0].v:.0f})"
                      if candidats else "pastille NON VUE")
                print(f"  {i:>3}. ({x:+.3f}, {y:+.3f}, {z:+.3f})  {vu}")
            aller_au_repos_asservi(asser)
    except KeyboardInterrupt:
        bras.stop()
        print("\nInterrompu : le bras est figé sur place.")
    finally:
        bras.close()
        # Enregistré même après une interruption : chaque pose coûte du temps.
        (dossier / FICHIER_RELEVE).write_text(json.dumps(
            {"date": time.strftime("%Y-%m-%d %H:%M:%S"),
             "couleur": COULEUR_PASTILLE, "points": releves},
            indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    vus = sum(1 for r in releves if r["candidats"])
    print(f"\n{len(releves)} poses relevées, pastille vue sur {vus}. "
          f"Étape suivante :\n    venv/bin/python -m vision.etalonnage_3d ajuster")
    return 0


# ----------------------------------------------------------------------
# 2. Ajustement
# ----------------------------------------------------------------------
def _choisir_candidats(releves, predits=None):
    """Un pixel par pose : le plus gros candidat, ou le plus proche du modèle.

    D'autres taches vertes traînent dans le champ (une touche du portable,
    par exemple). Au premier passage on prend la plus grosse ; ensuite, celle
    que le modèle déjà ajusté attend.
    """
    pixels = []
    for i, releve in enumerate(releves):
        candidats = np.array(releve["candidats"], dtype=float)
        if predits is None:
            pixels.append(candidats[0, :2])
        else:
            ecarts = np.linalg.norm(candidats[:, :2] - predits[i], axis=1)
            pixels.append(candidats[np.argmin(ecarts), :2])
    return np.array(pixels)


def cmd_ajuster(args):
    """Ajuste le modèle de caméra et mesure son erreur par validation croisée."""
    from cinematique.ik import bras as chaine
    from cinematique.ik import vecteur_complet

    dossier = Path(args.dossier)
    releve = json.loads((dossier / FICHIER_RELEVE).read_text(encoding="utf-8"))
    releves = [r for r in releve["points"] if r["candidats"]]
    if len(releves) < 12:
        print(f"{len(releves)} poses où la pastille est vue : trop peu pour "
              f"{N_PARAMS} inconnues. Il en faut au moins une douzaine.")
        return 1

    poses = np.array([chaine.forward_kinematics(vecteur_complet(r["angles"]))
                      for r in releves])
    taille = (1280, 720)

    # Deux passes : choix des candidats, ajustement, puis re-choix guidé par
    # le modèle et écart des aberrants (reflet, autre tache verte).
    pixels = _choisir_candidats(releves)
    p = _depart(poses, pixels, taille)
    if p is None:
        print("Aucun point de départ trouvé : la pastille est-elle bien vue ?")
        return 1
    pixels = _choisir_candidats(releves, _projeter(p, poses))
    p = _ajuster(poses, pixels, p)

    ecarts = np.linalg.norm(_projeter(p, poses) - pixels, axis=1)
    seuil = max(4.0, 4.0 * np.median(ecarts))
    garde = ecarts <= seuil
    poses, pixels = poses[garde], pixels[garde]
    fichiers = [r["fichier"] for r, g in zip(releves, garde) if g]
    p = _ajuster(poses, pixels, p)
    print(f"{len(releves)} poses, {int(garde.sum())} retenues "
          f"(écartées au-delà de {seuil:.1f} px).\n")

    # Validation croisée en k blocs : chaque point est prédit par un modèle
    # qui ne l'a pas vu. L'erreur métrique est celle qui compte pour saisir :
    # on renvoie le pixel sur le plan de la hauteur vraie de la pastille, et
    # on compare au point que donne la cinématique directe.
    blocs = 5
    ordre = np.random.default_rng(0).permutation(len(pixels))
    erreurs_px, erreurs_mm = np.zeros(len(pixels)), np.zeros(len(pixels))
    for b in range(blocs):
        test = ordre[b::blocs]
        appris = np.setdiff1d(ordre, test)
        q = _ajuster(poses[appris], pixels[appris], p)
        modele = _modele(q)
        vrais = _points_pastille(poses[test], _deplier(q)[4])
        erreurs_px[test] = np.linalg.norm(
            _projeter(q, poses[test]) - pixels[test], axis=1)
        for j, (u, v), vrai in zip(test, pixels[test], vrais):
            x, y = pixel_vers_point(u, v, vrai[2], modele)
            erreurs_mm[j] = np.hypot(x - vrai[0], y - vrai[1]) * 1000

    K, dist, rvec, tvec, pastille = _deplier(p)
    print(f"Focale {K[0, 0]:.0f} px, centre ({K[0, 2]:.0f}, {K[1, 2]:.0f}), "
          f"distorsion k1 {dist[0]:+.3f} k2 {dist[1]:+.3f}")
    print(f"Pastille dans le repère de la pince : "
          f"({pastille[0] * 1000:+.1f}, {pastille[1] * 1000:+.1f}, "
          f"{pastille[2] * 1000:+.1f}) mm")
    print(f"\nValidation croisée ({blocs} blocs) :")
    print(f"  reprojection   médiane {np.median(erreurs_px):.1f} px, "
          f"90 % sous {np.percentile(erreurs_px, 90):.1f} px")
    print(f"  sur la table   médiane {np.median(erreurs_mm):.1f} mm, "
          f"90 % sous {np.percentile(erreurs_mm, 90):.1f} mm, "
          f"max {erreurs_mm.max():.1f} mm")

    pires = np.argsort(erreurs_mm)[::-1][:5]
    print("\nLes cinq pires points :")
    for j in pires:
        print(f"  {fichiers[j]}  {erreurs_mm[j]:.1f} mm  "
              f"({erreurs_px[j]:.1f} px)")

    sortie = _modele(p)
    sortie.update({
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_points": int(len(pixels)),
        "erreur_croisee_mm": {
            "mediane": round(float(np.median(erreurs_mm)), 2),
            "p90": round(float(np.percentile(erreurs_mm, 90)), 2),
            "max": round(float(erreurs_mm.max()), 2)},
        "pastille_m": [round(float(c), 5) for c in pastille]})
    for cle in ("K", "dist", "rvec", "tvec"):
        sortie[cle] = np.asarray(sortie[cle]).tolist()
    (dossier / FICHIER_MODELE).write_text(
        json.dumps(sortie, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"\nModèle enregistré dans {dossier / FICHIER_MODELE}")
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
