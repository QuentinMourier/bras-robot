#!/usr/bin/env python3
"""Le bras suit une cible colorée en direct, et la saisit sur commande.

    venv/bin/python -m apps.suivi --couleur rouge
    venv/bin/python -m apps.suivi --couleur bleu --simu    # caméra réelle, bras simulé

Commandes, au clavier, sans valider :

      s        suivre / suspendre
      a        attraper la cible
      o        ouvrir la pince
      r        revenir à la pose de repos
      p        état détaillé
      q        quitter

Arrêt d'urgence depuis un autre terminal, à tout moment :  touch /tmp/bras-stop

Comment c'est agencé, et pourquoi
---------------------------------
Trois rythmes cohabitent, et c'est justement ce qui rend le suivi fluide :

  - la CAMÉRA tourne dans son fil, à la cadence que lui permettent la capture
    et le seuillage (10 à 20 images/s) ;
  - l'ASSERVISSEMENT tourne dans le sien, à 50 Hz, et ne dépend jamais de la
    caméra : entre deux détections il continue d'avancer vers la dernière cible
    connue, au lieu de s'arrêter en l'attendant ;
  - le CLAVIER occupe le fil principal.

L'ancienne chaîne faisait tout à la suite : détecter, résoudre l'IK complète
(18 à 328 ms), puis parcourir le trajet par paliers en attendant l'arrivée à
chacun. D'où des à-coups, et un retard de plusieurs secondes sur une cible
mobile. Ici, la détection ne fait que déplacer un but ; c'est l'asservissement
qui mène le bras, sans jamais s'arrêter.

Écrit dans la nuit du 24 au 25 septembre 2026 sans accès au matériel : éprouvé
en simulation et sur images de synthèse, jamais sur le bras. Premier essai
prudent, main sur l'alimentation.
"""

import argparse
import select
import sys
import termios
import threading
import time
import tty

import numpy as np

from cinematique.ik import (angles_pour_oriente, angles_utiles,
                            direction_approche_par_dessus, position_de,
                            vecteur_complet)
from cinematique.orientation import roulis_pour_aligner
from cinematique.securite import ik_est_valide
from materiel.etalonnage import angles_vers_degres, limiter
from materiel.asservissement import (Asservissement, SortieServos,
                                     SortieSimulee)
from materiel.etalonnage import (AXES_BRAS, ZERO_DEG, degres_vers_angles,
                                 servo_vers_urdf)
from materiel.sts3215 import FICHIER_STOP, ErreurServo
from vision.detection import (DetecteurCouleur, direction_sur_table,
                              orientation_fiable)
from vision.etalonnage_3d import charger_modele, pixel_vers_point

PERIODE_VISION = 0.0         # s : aucun plafond, la caméra donne sa cadence
LISSAGE = 0.45               # 0 = cible figée, 1 = aucun lissage
RECUL_SUIVI_M = 0.015        # la pince se tient en retrait de la cible
SAUT_ABERRANT_M = 0.12       # au-delà, on tient la détection pour fausse
ECART_ORIENTATION_MAX = np.radians(35.0)
RECUL_SAISIE_M = 0.05        # distance de pré-saisie, en retrait de la cible

# Hauteur par défaut du repère coloré au-dessus de la table. Elle sert deux
# fois : pour choisir le plan où l'on coupe le rayon venu de la caméra (voir
# `vision.etalonnage_3d.pixel_vers_point`), et comme hauteur de la pince.
# À donner par --hauteur selon l'objet : c'est elle qui supprime la parallaxe.
HAUTEUR_DEFAUT_M = 0.05

# Roulis fixe pendant le suivi : un quart de tour (90°, en degrés servo donc
# en rotation physique directe) depuis le zéro mesuré, une fois pour toutes.
# Sans ça, la pince reste dans l'orientation où la cinématique inverse de
# position seule la laisse — en pratique mors quasi verticaux, inutilisables
# pour entourer un objet posé sur la table. Pas d'asservissement adaptatif
# ici : juste ce quart de tour, fixé au démarrage et après retour au repos.
ROULIS_SUIVI_DEG_SERVO_OFFSET = -90.0
ROULIS_SUIVI_RAD = servo_vers_urdf(5, ZERO_DEG[5] + ROULIS_SUIVI_DEG_SERVO_OFFSET)


class Vision(threading.Thread):
    """Détecte la cible en continu et tient à jour sa position sur la table."""

    def __init__(self, camera, detecteur, modele, hauteur,
                 lissage: float = LISSAGE, filtre=None):
        super().__init__(daemon=True, name="vision")
        self.camera = camera
        self.detecteur = detecteur
        self.modele = modele
        self.hauteur = hauteur
        self.lissage = lissage
        self.filtre = filtre     # (x, y) -> bool : la cible est-elle a portee ?

        self._verrou = threading.Lock()
        self._position = None       # (x, y) lissé, repère du bras
        self._direction = None      # grand axe sur la table, rad
        self._vue_a = 0.0
        self.images = 0
        self.detections = 0
        self.periode = 0.0          # durée d'un tour, mesurée
        self.tourne = True

    def run(self):
        while self.tourne:
            debut = time.monotonic()
            try:
                image = self.camera.capturer()
            except Exception:
                time.sleep(0.2)
                continue
            self.images += 1

            # On parcourt les candidats du plus gros au plus petit et on
            # retient le premier que le bras puisse atteindre : la plus grosse
            # tache n'est pas forcément la bonne (bouteille, livre...).
            for cible in self.detecteur.detecter_plusieurs(image):
                if self._integrer(cible):
                    break
            self.periode = time.monotonic() - debut

            reste = PERIODE_VISION - self.periode
            if reste > 0:
                time.sleep(reste)

    def vers_table(self, u: float, v: float) -> tuple:
        """Un pixel -> (x, y) dans le plan du repère coloré."""
        return pixel_vers_point(u, v, self.hauteur, self.modele)

    def _integrer(self, cible) -> bool:
        x, y = self.vers_table(cible.u, cible.v)
        nouvelle = np.array([x, y], dtype=float)
        if self.filtre is not None and not self.filtre(x, y):
            return False

        with self._verrou:
            ancienne = self._position
            # Un saut brutal vient presque toujours d'un reflet ou d'un objet
            # de la même couleur qui entre dans le champ : on l'ignore une fois
            # plutôt que d'envoyer le bras à l'autre bout de la table.
            if ancienne is not None and \
                    np.linalg.norm(nouvelle - ancienne) > SAUT_ABERRANT_M:
                return False
            self._position = nouvelle if ancienne is None \
                else ancienne + (nouvelle - ancienne) * self.lissage
            if orientation_fiable(cible):
                self._direction = direction_sur_table(cible, self.vers_table)
            self._vue_a = time.monotonic()
            self.detections += 1
        return True

    def derniere(self, fraicheur_max: float = 1.0):
        """(position, direction) si la détection est récente, sinon (None, None)."""
        with self._verrou:
            if self._position is None or \
                    time.monotonic() - self._vue_a > fraicheur_max:
                return None, None
            return self._position.copy(), self._direction


_dernier_refus = [0.0]


def maintenant_ignore(_application) -> bool:
    """Limite l'affichage des refus à un par seconde, pour ne pas noyer l'écran."""
    if time.monotonic() - _dernier_refus[0] < 1.0:
        return False
    _dernier_refus[0] = time.monotonic()
    return True


def lire_touche(delai: float = 0.2):
    """Une touche si elle est là, sinon None. N'immobilise pas la boucle."""
    if not sys.stdin.isatty():
        return None
    if select.select([sys.stdin], [], [], delai)[0]:
        return sys.stdin.read(1)
    return None


class Application:
    def __init__(self, args):
        self.args = args
        self.modele = charger_modele()
        self.hauteur = args.hauteur
        self.simu = args.simu

        from vision.camera import Camera
        self.camera = Camera()

        if args.simu:
            from materiel.simulation import BrasSimule
            self.bras = BrasSimule(bavard=False)
            sortie = SortieSimulee(self.bras)
        else:
            from materiel.servos import BrasServos
            self.bras = BrasServos(args.port, bavard=False)
            sortie = SortieServos(self.bras.bus)

        self.asser = Asservissement(sortie, frequence=args.frequence,
                                    vitesse_max=args.vitesse,
                                    bavard=True)
        # Mors horizontaux dès le départ, un quart de tour fixe — voir
        # ROULIS_SUIVI_DEG_SERVO_OFFSET.
        self.asser.tourner_poignet(ROULIS_SUIVI_RAD)
        self.vision = Vision(self.camera, DetecteurCouleur(args.couleur),
                             self.modele, self.hauteur,
                             lissage=args.lissage,
                             filtre=lambda x, y: self.atteignable(
                                 x, y, self.hauteur))
        self.suit = False

    # -- actions -------------------------------------------------------
    def atteignable(self, x: float, y: float, z: float) -> bool:
        """Vrai si le back-end accepterait vraiment cette cible.

        Contrôle qui manquait, et dont l'absence a coûté cher le 27 septembre
        2026 : la détection prend la plus grosse tache de la couleur cherchée,
        or la table en portait d'autres — une bouteille, un livre — situées
        HORS de la zone étalonnée. L'étalonnage y est extrapolé, donc il
        rend une position fantaisiste, vers laquelle l'asservissement s'est mis
        à tirer jusqu'à écraser la pince sur la table.

        Une cible que le bras ne peut pas atteindre n'est pas une cible : on
        l'ignore, et le bras reste où il est.
        """
        ok, solution, _, _ = ik_est_valide(x, y, z)
        if not ok:
            return False
        degres = angles_vers_degres(angles_utiles(solution))
        return not any(limiter(sid, degres[sid])[1] for sid in AXES_BRAS)

    def en_retrait(self, position):
        """Point situé `recul` mètres en avant de la cible, côté bras.

        On ne vise jamais le doigt lui-même : la pince s'y cognerait. Le
        retrait se prend le long du rayon partant de la base, direction selon
        laquelle le bras aborde naturellement un point de la table.
        """
        distance = float(np.linalg.norm(position))
        if distance < 1e-6:
            return position
        return position - position / distance * self.args.recul

    def angles_consigne(self):
        return np.array(degres_vers_angles(self.asser.profil.consigne))

    def _attendre_angles(self, angles_cible, tolerance_deg: float = 1.5,
                         delai: float = 8.0) -> bool:
        """Attend que la consigne articulaire rejoigne angles_cible (rad).

        `attendre_arrivee` ne sait attendre qu'une cible cartésienne (viser) ;
        l'approche par le dessus fixe les angles directement (viser_angles,
        `_cible_xyz` resté à None), d'où ce pendant pour l'attendre.
        """
        cibles_deg = angles_vers_degres(angles_cible)
        fin = time.monotonic() + delai
        while time.monotonic() < fin:
            if not self.asser._tourne:
                return False
            consigne = self.asser.etat()["consigne_deg"]
            ecart = max(abs(consigne[sid] - cibles_deg[sid]) for sid in AXES_BRAS)
            if ecart <= tolerance_deg:
                return True
            time.sleep(self.asser.dt)
        return False

    def attraper(self):
        """Oriente poignet et mors pour une approche par le dessus, ouvre, saisit.

        Saisir par le dessus (poignet plongeant) plutôt que de côté évite de
        pousser un objet haut et fin avant de le pincer — observé le 23
        octobre 2026 sur un paquet de mouchoirs de poche debout. Voir
        `cinematique.ik.direction_approche_par_dessus` pour pourquoi 70° et
        pas 90° (butée de wrist_flex).
        """
        position, direction = self.vision.derniere()
        if position is None:
            print("  aucune cible fraîche — rien à attraper")
            return
        self.suit = False
        x, y = float(position[0]), float(position[1])
        if not self.atteignable(x, y, self.hauteur):
            print(f"  cible ({x:+.3f}, {y:+.3f}) hors d'atteinte — saisie "
                  "abandonnée")
            return
        print(f"  saisie de ({x:+.3f}, {y:+.3f}), approche par le dessus")

        direction_approche = direction_approche_par_dessus(x, y)
        angles_actuels = self.angles_consigne()

        # Pré-saisie en retrait, puis approche : la pince arrive sur l'objet
        # par un mouvement franc au lieu de le pousser de biais.
        pre = np.array([x, y]) - np.array([x, y]) / np.linalg.norm([x, y]) \
            * RECUL_SAISIE_M

        solution_pre = angles_pour_oriente(
            pre[0], pre[1], self.hauteur, direction_approche,
            angles_initiaux=vecteur_complet(angles_actuels))
        angles_pre = angles_utiles(solution_pre)

        solution = angles_pour_oriente(
            x, y, self.hauteur, direction_approche,
            angles_initiaux=vecteur_complet(angles_pre))
        angles_cible = angles_utiles(solution)
        erreur_m = float(np.linalg.norm(
            position_de(solution) - np.array([x, y, self.hauteur])))
        if erreur_m > 0.015:
            print(f"  attention : approche par le dessus imprécise ici "
                  f"({erreur_m * 1000:.0f} mm, butée articulaire probable)")

        if direction is not None:
            roulis, ecart = roulis_pour_aligner(angles_cible, direction)
            if ecart <= ECART_ORIENTATION_MAX:
                print(f"  objet orienté à {np.degrees(direction):+.0f}° : "
                      f"roulis {np.degrees(roulis):+.0f}°")
                angles_pre[4] = roulis
                angles_cible[4] = roulis
            else:
                # L'axe des mors ne peut pas être amené perpendiculaire à
                # l'objet depuis cette posture : le dire, et saisir quand même
                # dans l'orientation courante plutôt que de serrer de travers.
                print(f"  orientation demandée hors d'atteinte "
                      f"({np.degrees(ecart):.0f}° d'écart) — prise telle quelle")
        else:
            print("  objet trop rond pour avoir une orientation : prise telle quelle")

        self.bras.ouvrir_pince()

        self.asser.viser_angles(angles_pre)
        self._attendre_angles(angles_pre, delai=8)
        self.asser.viser_angles(angles_cible)
        self._attendre_angles(angles_cible, delai=8)

        self.bras.fermer_pince()
        tenu = self.bras.pince_tient()
        print(f"  pince refermée — objet tenu : {'oui' if tenu else 'non'}")

    def repos(self):
        self.suit = False
        angles = np.array(degres_vers_angles({s: ZERO_DEG[s] for s in AXES_BRAS}))
        angles[4] = ROULIS_SUIVI_RAD   # mors horizontaux, pas le zéro brut
        self.asser.viser_angles(angles)
        print("  retour au repos")

    def etat(self):
        e = self.asser.etat()
        p = e["pince_xyz"]
        position, direction = self.vision.derniere()
        print(f"  pince   ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) m")
        print(f"  cible   " + ("aucune" if position is None else
              f"({position[0]:+.3f}, {position[1]:+.3f}) m" +
              ("" if direction is None
               else f", axe {np.degrees(direction):+.0f}°")))
        print(f"  vision  {self.vision.images} images, "
              f"{self.vision.detections} détections, "
              f"{1 / max(self.vision.periode, 1e-6):.1f} img/s")
        print(f"  boucle  {e['cycles']} cycles, {e['retards']} en retard")

    # -- boucle principale ---------------------------------------------
    def tourner(self):
        self.vision.start()
        self.asser.demarrer()
        print(f"=== Suivi ({'SIMULATION' if self.simu else 'BRAS RÉEL'}) — "
              f"couleur {self.args.couleur} ===")
        print(f"Arrêt d'urgence : touch {FICHIER_STOP}")
        print("s suivre/suspendre | a attraper | o ouvrir | r repos | "
              "p état | q quitter\n")

        dernier_affichage = 0.0
        while True:
            touche = lire_touche()
            if touche in ("q", "\x03"):
                break
            if touche == "s":
                self.suit = not self.suit
                print(f"  suivi {'actif' if self.suit else 'suspendu'}")
            elif touche == "a":
                self.attraper()
            elif touche == "o":
                self.bras.ouvrir_pince()
                print("  pince ouverte")
            elif touche == "r":
                self.repos()
            elif touche == "p":
                self.etat()

            if not self.asser._tourne:
                print(f"\n  asservissement arrêté : {self.asser.motif_arret}")
                break

            if self.suit:
                position, _ = self.vision.derniere()
                if position is not None:
                    self.asser.viser(float(position[0]), float(position[1]),
                                     self.hauteur)

            maintenant = time.monotonic()
            if self.suit and maintenant - dernier_affichage > 1.0:
                dernier_affichage = maintenant
                e = self.asser.etat()
                p = e["pince_xyz"]
                position, _ = self.vision.derniere()
                if position is not None:
                    reste = np.linalg.norm(position - p[:2])
                    print(f"  pince ({p[0]:+.3f}, {p[1]:+.3f})  "
                          f"cible ({position[0]:+.3f}, {position[1]:+.3f})  "
                          f"écart {reste * 1000:5.1f} mm  "
                          f"{1 / max(self.vision.periode, 1e-6):4.1f} img/s")

    def fermer(self):
        self.vision.tourne = False

        # Avant de couper, ramener le bras à sa pose de repos posée à la
        # main (pose_repos.json) : moteurs relâchés ensuite, il reste en
        # appui au lieu de pendre dans le vide. Seulement si l'asservissement
        # tourne encore — un arrêt d'urgence ou une erreur a déjà figé le
        # bras où il est, et le bouger alors serait imprudent.
        if self.asser._tourne:
            from materiel.approche import aller_au_repos_asservi
            print("  retour à la pose de repos avant extinction...")
            if not aller_au_repos_asservi(self.asser):
                print("  pose de repos non atteinte dans le délai — "
                      "arrêt quand même")

        self.asser.arreter("fin de session")
        try:
            self.camera.close()
        except Exception:
            pass
        try:
            self.bras.close()
        except Exception:
            pass


def main():
    parseur = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("--couleur", default="rouge")
    parseur.add_argument("--simu", action="store_true")
    parseur.add_argument("--hauteur", type=float, default=HAUTEUR_DEFAUT_M,
                         help="hauteur du repère coloré au-dessus de la "
                              f"table, en m (défaut {HAUTEUR_DEFAUT_M})")
    parseur.add_argument("--port", default="/dev/ttyACM0")
    parseur.add_argument("--frequence", type=float, default=50.0)
    parseur.add_argument("--recul", type=float, default=RECUL_SUIVI_M,
                         help="retrait de la pince devant la cible, en m "
                              f"(défaut {RECUL_SUIVI_M})")
    parseur.add_argument("--lissage", type=float, default=LISSAGE,
                         help="0 = cible figée, 1 = aucun lissage "
                              "(monter pour plus de réactivité)")
    parseur.add_argument("--vitesse", type=float, default=60.0,
                         help="vitesse articulaire maxi, deg/s "
                              "(commencer bas au premier essai)")
    args = parseur.parse_args()

    try:
        application = Application(args)
    except FileNotFoundError:
        print("Pas de modèle de caméra : lancez d'abord\n"
              "    venv/bin/python -m vision.etalonnage_3d capturer\n"
              "    venv/bin/python -m vision.etalonnage_3d ajuster")
        return 1
    except (ErreurServo, OSError) as erreur:
        print(f"Bras injoignable : {erreur}")
        return 1

    interactif = sys.stdin.isatty()
    reglages = termios.tcgetattr(sys.stdin) if interactif else None
    try:
        if interactif:
            tty.setcbreak(sys.stdin.fileno())
        application.tourner()
    except KeyboardInterrupt:
        print("\nInterrompu.")
    finally:
        if interactif:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, reglages)
        application.fermer()
    return 0


if __name__ == "__main__":
    sys.exit(main())
