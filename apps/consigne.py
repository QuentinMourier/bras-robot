#!/usr/bin/env python3
"""Une consigne à la fois : regarder la table, ou déplacer un objet nommé.

    venv/bin/python -m apps.consigne voir "glue stick" pen "orange ring"
    venv/bin/python -m apps.consigne deplacer "glue stick" 0.25,-0.10

C'est la brique que Claude appelle quand on lui parle au casque : il traduit
« pose le bâton de colle à gauche du stylo » en noms d'objets (en anglais,
pour YOLOE) et en coordonnées, à partir de ce que `voir` lui a rendu. Toute
la compréhension de la phrase est de son côté ; ici, seulement voir et agir.

Repère du bras, en mètres : x vers l'avant depuis le socle, y vers la gauche
du bras (vu de derrière lui). Zone de travail : voir `cinematique.securite`.

Arrêt d'urgence depuis un autre terminal, à tout moment :  touch /tmp/bras-stop
"""

import argparse
import sys
import time

import numpy as np

from apps.suivi import HAUTEUR_DEFAUT_M, Application
from apps.tournee import TOMBE_M, Tournee, emplacement
from cinematique.securite import ZONE_X_M, ZONE_Y_M, dans_zone
from materiel.sts3215 import ErreurServo
from vision.objets import DetecteurObjets


def voir(application, noms) -> int:
    """Liste les objets vus depuis la pose d'observation."""
    Tournee(application, "bleu", HAUTEUR_DEFAUT_M).observer()
    application._attendre_immobile()
    image = application.vision.image_apres(time.monotonic())
    objets = DetecteurObjets(noms).detecter(image, application.modele)
    if not objets:
        print("Aucun de ces objets n'est visible.")
    for o in objets:
        orientation = "rond" if o.direction is None \
            else f"axe à {np.degrees(o.direction):+.0f}°"
        portee = "à portée" if dans_zone(o.x, o.y) else "HORS DE PORTÉE"
        print(f"{o.nom} ({o.confiance:.2f}), {o.forme}, en ({o.x:+.3f}, "
              f"{o.y:+.3f}), hauteur {o.hauteur * 100:.1f} cm, largeur "
              f"{o.rayon * 200:.1f} cm, {orientation} — {portee}")
        if o.forme == "creux":
            print(f"    centre du trou en ({o.centre[0]:+.3f}, "
                  f"{o.centre[1]:+.3f}), trou de {o.trou * 100:.1f} cm")
    print(f"Zone de travail : x {ZONE_X_M[0]:.2f} à {ZONE_X_M[1]:.2f}, "
          f"y {ZONE_Y_M[0]:.2f} à {ZONE_Y_M[1]:.2f}")
    return 0


def deplacer(application, nom, destination) -> int:
    """Prend l'objet `nom`, le pose en `destination`, vérifie où il est."""
    tournee = Tournee(application, "bleu", HAUTEUR_DEFAUT_M, objet=nom)
    tournee.observer()
    position = tournee.reperer()
    if position is None:
        print(f"« {nom} » introuvable dans la zone de travail.")
        return 1
    destination = np.array(destination, dtype=float)
    print(f"{nom} : ({position[0]:+.3f}, {position[1]:+.3f}) -> "
          f"({destination[0]:+.3f}, {destination[1]:+.3f})")
    if not tournee.deplacer(position, destination):
        return 1
    tournee.observer()
    vue = tournee.reperer(destination)
    if vue is None:
        print("Objet NON VU après la dépose.")
        return 1
    ecart = float(np.linalg.norm(vue - destination))
    print(f"Posé en ({vue[0]:+.3f}, {vue[1]:+.3f}), à {ecart * 1000:.0f} mm "
          "de l'endroit visé.")
    if ecart > TOMBE_M:
        print("Écart trop grand : probablement tombé.")
        return 1
    return 0


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("--port", default="/dev/ttyACM0")
    actions = parseur.add_subparsers(dest="action", required=True)
    p_voir = actions.add_parser("voir", help="lister les objets visibles")
    p_voir.add_argument("noms", nargs="+", help="objets à chercher, en anglais")
    p_deplacer = actions.add_parser("deplacer", help="déplacer un objet")
    p_deplacer.add_argument("nom", help="l'objet, en anglais")
    p_deplacer.add_argument("destination", type=emplacement, metavar="X,Y")
    args = parseur.parse_args()

    reglages = argparse.Namespace(
        couleur="bleu", simu=False, hauteur=HAUTEUR_DEFAUT_M, port=args.port,
        frequence=50.0, recul=0.015, lissage=0.45, vitesse=60.0)
    try:
        application = Application(reglages)
    except FileNotFoundError:
        print("Pas de modèle de caméra : lancez d'abord "
              "vision.etalonnage_3d capturer puis ajuster.")
        return 1
    except (ErreurServo, OSError) as erreur:
        print(f"Bras injoignable : {erreur}")
        return 1

    code = 1
    try:
        application.vision.start()
        application.asser.demarrer()
        time.sleep(1.0)
        if args.action == "voir":
            code = voir(application, args.noms)
        else:
            code = deplacer(application, args.nom, args.destination)
        if not application.asser.etat()["tourne"]:
            print(f"Boucle arrêtée : {application.asser.motif_arret}")
            code = 1
    except KeyboardInterrupt:
        application.bras.stop()
        print("\nInterrompu : le bras est figé sur place.")
    finally:
        application.fermer()
    return code


if __name__ == "__main__":
    sys.exit(main())
