#!/usr/bin/env python3
"""Tournée de prise-dépose : un objet visite plusieurs emplacements et revient.

    venv/bin/python -m apps.tournee --objet "glue stick"
    venv/bin/python -m apps.tournee --couleur bleu --hauteur 0.055
    venv/bin/python -m apps.tournee --objet cup --emplacements 0.25,-0.10 0.27,0.00

Avec --objet, l'objet est reconnu par son nom (YOLOE, voir `vision.objets`),
sa hauteur mesurée dans l'image : ni gommette ni --hauteur. Avec --couleur,
c'est le repère coloré d'avant, à la hauteur donnée.

À chaque étape : repérer l'objet à la caméra, le saisir, le soulever, le
déposer à l'emplacement suivant, s'écarter, mesurer où il a atterri. La
dernière étape le ramène à son point de départ.

C'est l'épreuve de bout en bout de la saisie : chaque prise repart de la
position MESURÉE, donc les erreurs ne s'accumulent pas, et l'écart affiché à
chaque dépose dit honnêtement ce que vaut la chaîne entière. Première tournée
complète le 28 novembre 2026 : 5 étapes sur 5, déposes à 3-7 mm, ~23 s
l'étape.

La tournée s'arrête net à la première anomalie : saisie manquée, objet perdu,
objet introuvable ou trop loin de l'endroit visé (probablement tombé).

Arrêt d'urgence depuis un autre terminal, à tout moment :  touch /tmp/bras-stop
"""

import argparse
import sys
import time

import numpy as np

from apps.suivi import HAUTEUR_DEFAUT_M, VITESSE_LIBRE_DEG_S, Application
from cinematique.securite import dans_zone
from materiel.approche import aller_asservi
from materiel.sts3215 import ErreurServo
from vision.detection import DetecteurCouleur
from vision.objets import DetecteurObjets
from vision.etalonnage_3d import pixel_vers_point

# Pose d'où regarder la zone : pince écartée sur le côté, hors du champ.
OBSERVATION = (0.20, 0.07, 0.16)
VITESSE_CART_OBSERVATION = 0.30   # m/s, trajet à vide

# Emplacements par défaut, tous vérifiés atteignables en prise ET en dépose
# (pré-saisie, levée et transport dans les butées) le 28 novembre 2026.
EMPLACEMENTS = [(0.25, -0.10), (0.27, 0.00), (0.22, -0.05), (0.30, -0.05)]

TOMBE_M = 0.025      # au-delà de cet écart, l'objet n'est plus debout là


class Tournee:
    def __init__(self, application, couleur: str, hauteur: float, objet=None):
        self.app = application
        self.hauteur = hauteur
        self.objet = objet
        self.direction = None     # grand axe du dernier objet repéré
        if objet:
            self.detecteur = DetecteurObjets([objet])
        else:
            self.detecteur = DetecteurCouleur(couleur, surface_min=200)

    def observer(self) -> None:
        """S'écarter vite vers la pose d'observation."""
        self.app.asser.regler_vitesse(articulaire=VITESSE_LIBRE_DEG_S,
                                      cartesienne=VITESSE_CART_OBSERVATION)
        aller_asservi(self.app.asser, *OBSERVATION, tolerance=0.01, delai=20)

    def reperer(self, attendu=None):
        """Position (x, y) de l'objet dans la zone, la plus proche d'`attendu`.

        La vision du suivi lisse et rejette les sauts de plus de 12 cm : c'est
        voulu pour suivre une cible, mais l'objet saute justement d'un
        emplacement à l'autre. On lit donc l'image directement.
        """
        self.app._attendre_immobile()
        image = self.app.vision.image_apres(time.monotonic())
        if image is None:
            return None
        trouves = self._trouver(image)
        if not trouves:
            return None
        i = 0 if attendu is None else min(
            range(len(trouves)),
            key=lambda k: np.linalg.norm(trouves[k][0] - attendu))
        point, objet = trouves[i]
        self.direction = None
        if objet is not None:
            # La saisie, le transport et la dépose se calent tous sur cette
            # hauteur : c'est elle que --hauteur donnait à la main.
            self.app.hauteur = objet.hauteur_saisie
            self.direction = objet.direction
            print(f"  {objet.nom} vu ({objet.confiance:.2f}), {objet.forme} : "
                  f"hauteur {objet.hauteur * 100:.1f} cm, largeur "
                  f"{objet.rayon * 200:.1f} cm")
        return point

    def _trouver(self, image) -> list:
        """[(position (x, y), Objet ou None)] des candidats dans la zone."""
        if not self.objet:
            points = [np.array(pixel_vers_point(c.u, c.v, self.hauteur,
                                                self.app.modele))
                      for c in self.detecteur.detecter_plusieurs(image)]
            return [(p, None) for p in points if dans_zone(*p)]
        return [(np.array([o.x, o.y]), o)
                for o in self.detecteur.detecter(image, self.app.modele,
                                                 dans_zone)]

    def deplacer(self, position, destination) -> bool:
        """Une étape : saisir en `position`, déposer en `destination`."""
        if not self.app.attraper(position, self.direction):
            print("  saisie manquée")
            return False
        if not self.app.soulever(self.app.derniere_saisie):
            print("  levée impossible")
            return False
        if not self.app.bras.pince_tient():
            print("  objet perdu à la levée")
            return False
        if not self.app.deposer(*destination):
            print("  dépose impossible")
            return False
        return True

    def tourner(self, emplacements) -> list:
        """Déroule la tournée ; rend [(étape, écart en m ou None, durée s)]."""
        self.observer()
        depart = self.reperer()
        if depart is None:
            print("Objet introuvable dans la zone de travail.")
            return []
        print(f"Objet au départ en ({depart[0]:+.3f}, {depart[1]:+.3f})\n")

        bilan = []
        position = depart
        for etape, destination in enumerate(list(emplacements) + [tuple(depart)],
                                            1):
            debut = time.monotonic()
            destination = np.array(destination, dtype=float)
            print(f"=== étape {etape} : ({position[0]:+.3f}, {position[1]:+.3f})"
                  f" -> ({destination[0]:+.3f}, {destination[1]:+.3f})")
            if not self.deplacer(position, destination):
                print("  tournée arrêtée")
                break
            self.observer()
            vue = self.reperer(destination)
            duree = time.monotonic() - debut
            if vue is None:
                print("  objet NON VU après la dépose — tournée arrêtée")
                bilan.append((etape, None, duree))
                break
            ecart = float(np.linalg.norm(vue - destination))
            print(f"  posé en ({vue[0]:+.3f}, {vue[1]:+.3f}) : écart "
                  f"{ecart * 1000:.0f} mm, étape en {duree:.0f} s\n")
            bilan.append((etape, ecart, duree))
            if ecart > TOMBE_M:
                print("  écart trop grand : objet probablement tombé — "
                      "tournée arrêtée")
                break
            position = vue
        return bilan


def emplacement(texte: str) -> tuple:
    x, y = (float(v) for v in texte.split(","))
    if not dans_zone(x, y):
        raise argparse.ArgumentTypeError(f"({x}, {y}) hors de la zone de travail")
    return x, y


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("--objet",
                         help="objet à reconnaître, nommé en anglais "
                              "(remplace --couleur et --hauteur)")
    parseur.add_argument("--couleur", default="bleu")
    parseur.add_argument("--hauteur", type=float, default=HAUTEUR_DEFAUT_M,
                         help="hauteur du repère coloré au-dessus de la "
                              f"table, en m (défaut {HAUTEUR_DEFAUT_M})")
    parseur.add_argument("--emplacements", type=emplacement, nargs="+",
                         default=EMPLACEMENTS, metavar="X,Y",
                         help="emplacements à visiter, en m")
    parseur.add_argument("--port", default="/dev/ttyACM0")
    args = parseur.parse_args()

    # Application attend les réglages du suivi : on lui donne les siens.
    reglages = argparse.Namespace(
        couleur=args.couleur, simu=False, hauteur=args.hauteur, port=args.port,
        frequence=50.0, recul=0.015, lissage=0.45, vitesse=60.0)
    try:
        application = Application(reglages)
    except FileNotFoundError:
        print("Pas de modèle de caméra : lancez d'abord\n"
              "    venv/bin/python -m vision.etalonnage_3d capturer\n"
              "    venv/bin/python -m vision.etalonnage_3d ajuster")
        return 1
    except (ErreurServo, OSError) as erreur:
        print(f"Bras injoignable : {erreur}")
        return 1

    bilan = []
    try:
        application.vision.start()
        application.asser.demarrer()
        time.sleep(1.0)
        bilan = Tournee(application, args.couleur, args.hauteur,
                        args.objet).tourner(args.emplacements)
        if not application.asser.etat()["tourne"]:
            print(f"Boucle arrêtée : {application.asser.motif_arret}")
    except KeyboardInterrupt:
        application.bras.stop()
        print("\nInterrompu : le bras est figé sur place.")
    finally:
        if bilan:
            print("=== bilan ===")
            for etape, ecart, duree in bilan:
                print(f"  étape {etape} : "
                      f"{'non vu' if ecart is None else f'{ecart * 1000:.0f} mm'}"
                      f", {duree:.0f} s")
        application.fermer()
    return 0


if __name__ == "__main__":
    sys.exit(main())
