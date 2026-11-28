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
from cinematique.securite import dans_zone, ik_est_valide, posture_sure
from materiel.etalonnage import angles_vers_degres, limiter
from materiel.asservissement import (Asservissement, SortieServos,
                                     SortieSimulee)
from materiel.etalonnage import (AXES_BRAS, ZERO_DEG, degres_vers_angles,
                                 servo_vers_urdf)
from materiel.sts3215 import FICHIER_STOP, ErreurServo
from vision.detection import (DetecteurCouleur, direction_sur_table,
                              orientation_fiable)
from vision.etalonnage_3d import (charger_modele, pixel_vers_point,
                                  point_vers_pixel)

PERIODE_VISION = 0.0         # s : aucun plafond, la caméra donne sa cadence
LISSAGE = 0.45               # 0 = cible figée, 1 = aucun lissage
RECUL_SUIVI_M = 0.015        # la pince se tient en retrait de la cible
SAUT_ABERRANT_M = 0.12       # au-delà, on tient la détection pour fausse
ECART_ORIENTATION_MAX = np.radians(35.0)
RECUL_SAISIE_M = 0.05        # pré-saisie : en retrait le long de l'axe d'approche
RECULS_SAISIE_M = (RECUL_SAISIE_M, 0.04, 0.03)   # moins, si le poignet y bute

# Où mettre l'objet entre les mors. Le mors mobile ne s'écarte pas en
# parallèle : il pivote de 110° — pince ouverte, l'étalonnage du 28 novembre
# 2026 place son bout (pastille rose) à 10 cm sur le côté et 8,5 cm en
# arrière. L'objet se prend donc CONTRE LE MORS FIXE, du côté où le mors
# mobile vient se refermer, à DISTANCE_AU_MORS_FIXE_M de lui (le rayon d'un
# objet de 2 cm et un peu de jeu).
#
# On vise avec le bout du mors fixe (pastille verte, `pastille_m`), et la
# direction de l'ouverture se lit entre les deux pastilles (`rose_m`), dans
# le plan perpendiculaire à l'axe d'approche.
#
# ENFONCEMENT_M : de combien le bout du mors fixe dépasse le centre de l'objet
# le long de l'axe d'approche, pour pincer au creux des mors et non du bout.
DISTANCE_AU_MORS_FIXE_M = 0.015
ENFONCEMENT_M = 0.015

# Posture de saisie type, en degrés servo, relevée sur la saisie réussie du 28
# novembre 2026 : sert de point de départ à l'IK (voir `_depart_saisie`).
POSTURE_SAISIE_TYPE_DEG = {1: 0.0, 2: 88.0, 3: -92.0, 4: 72.0, 5: 0.0}
# Levée après la prise, et marge du transport. Loin du bras, monter à la
# verticale plie le poignet jusqu'à sa butée : on monte alors moins haut.
HAUTEURS_LEVEE_M = (0.05, 0.04, 0.03, 0.02)

# Vitesses articulaires maximales. Vite en l'air, lentement au contact : à
# 60 deg/s partout, la pince se posait en tapant la table. Le bras accélère et
# freine sur des rampes (voir Asservissement.regler_vitesse).
#
# En l'air, rampe allongée à 0,4 s : à 100 deg/s avec la rampe de 0,25 s, la
# charge de l'épaule a franchi le seuil d'arrêt (408 pour mille) au démarrage
# d'un grand mouvement, le 28 novembre 2026.
VITESSE_LIBRE_DEG_S = 80.0
ACCEL_LIBRE_DEG_S2 = 200.0
VITESSE_CONTACT_DEG_S = 20.0
TOLERANCE_PASSAGE_DEG = 10.0   # un point de passage se franchit sans s'arrêter
ACCEL_MAX_REPOS_DEG_S2 = 150.0  # retour au repos : bras déplié, épaule chargée

# Dépose au contact, voir `_descendre_au_contact`. Descente lente et d'une
# traite ; détection armée près de la hauteur attendue ; jamais plus de
# DEPASSEMENT_CONTACT_M sous la hauteur de saisie. Puis n'entrouvrir que de
# OUVERTURE_LACHER_DEG, lentement (pas/s du servo).
VITESSE_POSE_DEG_S = 8.0
ACCEL_POSE_DEG_S2 = 30.0
AXES_SENTIS = (2, 3)           # épaule et coude
SEUIL_CONTACT = 35             # pour mille, sur la somme moyennée (voir plus haut)
ARMEMENT_CONTACT_M = 0.012
DEPASSEMENT_CONTACT_M = 0.010
OUVERTURE_LACHER_DEG = 25.0
VITESSE_PINCE_LACHER = 150
Z_MINI_MORS_M = 0.025        # plancher pour le bout des mors, comme l'asservissement

# Correction visuelle à la pré-saisie. Quatrième essai du 28 novembre 2026 : à
# la pré-saisie, la pastille était vue à 2 cm de l'endroit que la cinématique
# prévoyait, du côté du mors mobile — de quoi annuler le décalage
# d'ouverture, et le mors fixe s'est posé sur le capuchon. La posture de
# saisie (roulis d'un quart de tour, poignet plongeant) est loin des poses de
# l'étalonnage, où le roulis restait entre -37° et +23° : un petit défaut de
# zéro ou de géométrie y devient 2 cm au bout des mors.
#
# Plutôt que de chercher ce défaut, on le mesure sur place : la pastille et
# l'objet sont vus par la même caméra, donc ce que l'étalonnage a de faux
# s'annule dans leur écart.
TOLERANCE_VISUELLE_M = 0.003
CORRECTION_VISUELLE_MAX_M = 0.04   # au-delà, mieux vaut ne rien croire
ITERATIONS_VISUELLES = 4
RAYON_RECHERCHE_PX = 80            # autour de l'endroit où la pastille est attendue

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
        self._image = None
        self._image_a = 0.0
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
            with self._verrou:
                self._image, self._image_a = image, time.monotonic()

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

    def image_apres(self, instant: float, delai: float = 2.0):
        """Première image capturée après `instant`, ou None passé le délai.

        La caméra appartient au fil de vision : lui emprunter son image plutôt
        que de capturer depuis un autre fil.
        """
        fin = time.monotonic() + delai
        while time.monotonic() < fin:
            with self._verrou:
                if self._image_a > instant:
                    return self._image
            time.sleep(0.02)
        return None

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
        self.detecteur_pastille = DetecteurCouleur("pastille", surface_min=12)
        self.detecteur_rose = DetecteurCouleur("rose", surface_min=12)
        if "rose_m" not in self.modele:
            raise FileNotFoundError("modèle de caméra sans pastille rose")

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

        Atteignable ne suffisait pas : le 28 novembre 2026, une gommette bleue
        sur le socle même a passé ce filtre, et la saisie a retourné le bras
        jusqu'au mur. La cible doit donc aussi tomber dans la zone de travail
        (`cinematique.securite.ZONE_X_M`), la zone étalonnée.
        """
        if not dans_zone(x, y):
            return False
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

    def _solution_orientee(self, cible, direction, angles_depart):
        """IK orientée, l'erreur de position compensée. -> (angles, erreur m).

        Position et axe d'approche font cinq contraintes pour quatre axes
        utiles : ikpy rend l'axe juste et la position à 5-7 mm près. On
        décale la cible de l'erreur constatée : sur le stick du 27 novembre,
        5 mm deviennent 3 mm, pour moins de 1° de déviation de l'axe.
        """
        visee = np.array(cible, dtype=float)
        depart = vecteur_complet(angles_depart)
        for _ in range(3):
            solution = angles_pour_oriente(*visee, direction,
                                           angles_initiaux=depart, essais=1)
            erreur = np.asarray(cible) - position_de(solution)
            visee = visee + erreur
            depart = solution
        return angles_utiles(solution), float(np.linalg.norm(erreur))

    def _pastilles(self, angles) -> dict:
        """Position prévue des pastilles, repère du bras : {nom: (x, y, z)}."""
        from cinematique.ik import bras as chaine
        pose = chaine.forward_kinematics(vecteur_complet(angles))
        return {nom: (pose @ np.append(self.modele[cle], 1.0))[:3]
                for nom, cle in (("verte", "pastille_m"), ("rose", "rose_m"))}

    def _direction_ouverture(self, angles) -> np.ndarray:
        """Vecteur unitaire (repère du bras) du mors fixe vers l'ouverture."""
        from cinematique.ik import bras as chaine
        rotation = chaine.forward_kinematics(vecteur_complet(angles))[:3, :3]
        ecart = np.array(self.modele["rose_m"]) - np.array(self.modele["pastille_m"])
        ecart[2] = 0.0                       # hors de l'axe d'approche (z pince)
        direction = rotation @ ecart
        return direction / np.linalg.norm(direction)

    def _mesurer_pastilles(self, angles) -> dict:
        """Position (x, y) vue de chaque pastille, la pince étant à `angles`.

        Une pastille absente du dictionnaire n'a pas été vue près de l'endroit
        attendu. Chaque pixel est ramené sur le plan de la hauteur prévue de
        sa pastille : elles n'ont pas de hauteur inconnue, elles.
        """
        prevues = self._pastilles(angles)
        self._attendre_immobile()
        image = self.vision.image_apres(time.monotonic())
        if image is None:
            return {}
        vues = {}
        for nom, detecteur in (("verte", self.detecteur_pastille),
                               ("rose", self.detecteur_rose)):
            u0, v0 = point_vers_pixel(*prevues[nom], self.modele)
            proches = [c for c in detecteur.detecter_plusieurs(image)
                       if np.hypot(c.u - u0, c.v - v0) < RAYON_RECHERCHE_PX]
            if proches:
                vue = min(proches, key=lambda c: np.hypot(c.u - u0, c.v - v0))
                vues[nom] = np.array(pixel_vers_point(
                    vue.u, vue.v, prevues[nom][2], self.modele))
        return vues

    def _posture_refusee(self, nom: str, angles) -> bool:
        """Vrai (et le dit) si la posture sort des butées ou de la zone sûre."""
        degres = angles_vers_degres(angles)
        sure, motif = posture_sure(angles)
        if any(limiter(sid, degres[sid])[1] for sid in AXES_BRAS) or not sure:
            print(f"  posture de {nom} refusée "
                  f"({motif if not sure else 'hors butées'}) — saisie "
                  "abandonnée")
            return True
        return False

    def _depart_saisie(self, x: float, y: float) -> np.ndarray:
        """Point de départ de l'IK : une posture de saisie type, tournée vers (x, y).

        Partir de la posture courante ne suffit pas : depuis la pose de repos,
        l'IK orientée a trouvé le 28 novembre 2026 une autre configuration du
        bras, dont la pré-saisie sortait des butées.
        """
        angles = np.array(degres_vers_angles(POSTURE_SAISIE_TYPE_DEG))
        angles[0] = np.arctan2(y, x)
        angles[4] = ROULIS_SUIVI_RAD
        return angles

    def _planifier(self, objet, direction_objet=None, nom: str = "saisie"):
        """Postures de pré-saisie et de saisie pour `objet` (x, y, z), ou None.

        Sert aussi à la dépose : déposer, c'est revenir là où l'objet aurait
        été pris s'il s'était trouvé à cet endroit.
        """
        objet = np.asarray(objet, dtype=float)
        direction_approche = direction_approche_par_dessus(objet[0], objet[1])
        angles_cible, _ = self._solution_orientee(
            objet, direction_approche, self._depart_saisie(*objet[:2]))

        if direction_objet is not None:
            roulis, ecart = roulis_pour_aligner(angles_cible, direction_objet)
            if ecart <= ECART_ORIENTATION_MAX:
                print(f"  objet orienté à {np.degrees(direction_objet):+.0f}° : "
                      f"roulis {np.degrees(roulis):+.0f}°")
                angles_cible[4] = roulis
            else:
                # L'axe des mors ne peut pas être amené perpendiculaire à
                # l'objet depuis cette posture : le dire, et saisir quand même
                # dans l'orientation courante plutôt que de serrer de travers.
                print(f"  orientation demandée hors d'atteinte "
                      f"({np.degrees(ecart):.0f}° d'écart) — prise telle quelle")

        # Placer le bout du mors fixe à côté de l'objet, voir
        # DISTANCE_AU_MORS_FIXE_M. Le point commandé est celui de l'URDF : on le
        # décale de ce qui sépare la pastille de sa place voulue dans la
        # posture trouvée, et l'on recommence, la posture changeant un peu avec
        # la cible (le roulis, lui, ne bouge pas).
        cible = objet
        for _ in range(3):
            voulue = objet + ENFONCEMENT_M * direction_approche \
                - DISTANCE_AU_MORS_FIXE_M * self._direction_ouverture(angles_cible)
            cible = cible + voulue - self._pastilles(angles_cible)["verte"]
            angles_cible, erreur_m = self._solution_orientee(
                cible, direction_approche, angles_cible)
        # Une IK imprécise n'est pas un avertissement mais un refus : le 28
        # novembre, « imprécise de 167 mm » annonçait une posture retournée.
        if erreur_m > 0.015:
            print(f"  approche par le dessus impossible ici "
                  f"({erreur_m * 1000:.0f} mm d'erreur) — {nom} abandonnée")
            return None
        if self._posture_refusee(nom, angles_cible):
            return None

        # La pré-saisie, en retrait sur le même axe : la pince descend ensuite
        # droit sur l'objet au lieu de l'aborder de biais. Loin du bras, reculer
        # le long de l'axe d'approche plie le poignet jusqu'à sa butée : on
        # recule alors moins.
        for recul in RECULS_SAISIE_M:
            pre = cible - recul * direction_approche
            angles_pre, _ = self._solution_orientee(pre, direction_approche,
                                                    angles_cible)
            degres = angles_vers_degres(angles_pre)
            if not any(limiter(sid, degres[sid])[1] for sid in AXES_BRAS) \
                    and posture_sure(angles_pre)[0]:
                break
        if self._posture_refusee(f"pré-{nom}", angles_pre):
            return None

        # viser_angles court-circuite le plancher de l'asservissement : on le
        # vérifie ici, sur le bout des mors, les points les plus bas de la pince.
        plus_bas = min(p[2] for p in self._pastilles(angles_cible).values())
        if plus_bas < Z_MINI_MORS_M:
            print(f"  le bout des mors descendrait à {plus_bas * 100:.1f} cm "
                  f"— {nom} abandonnée (--hauteur trop basse ?)")
            return None
        return {"direction": direction_approche, "cible": cible, "pre": pre,
                "angles_pre": angles_pre, "angles_cible": angles_cible}

    def _aller(self, angles, vitesse: float = VITESSE_LIBRE_DEG_S,
               tolerance_deg: float = 1.5) -> bool:
        """Rejoint des angles à `vitesse` (deg/s), rampes comprises.

        Une `tolerance_deg` large fait d'une posture un point de passage :
        on enchaîne sur la suivante avant l'arrêt, sans à-coup puisque la
        vitesse, elle, ne peut pas sauter (voir materiel.asservissement).
        """
        self.asser.regler_vitesse(
            articulaire=vitesse,
            accel_articulaire=ACCEL_LIBRE_DEG_S2 * vitesse / VITESSE_LIBRE_DEG_S)
        self.asser.viser_angles(angles)
        return self._attendre_angles(angles, tolerance_deg=tolerance_deg,
                                     delai=12)

    def _attendre_immobile(self, delai: float = 1.5) -> None:
        """Attend que le bras RÉEL ne bouge plus, pour une mesure juste.

        Remplace une pause fixe de 0,4 s, trop longue quand le bras est déjà
        posé. Le critère doit être strict : « moins de 0,3° en 50 ms » laissait
        passer un bras qui glissait encore à 6 deg/s, et la pastille a été vue
        à 15 mm de sa place au lieu de 1 à 5 (28 novembre 2026). On exige donc
        quatre relevés de suite à moins de 0,1° les uns des autres.
        """
        fin = time.monotonic() + delai
        avant = self.bras.degres_servo(AXES_BRAS)
        calmes = 0
        while time.monotonic() < fin and calmes < 4:
            time.sleep(0.05)
            maintenant = self.bras.degres_servo(AXES_BRAS)
            bouge = max(abs(maintenant[s] - avant[s]) for s in AXES_BRAS)
            calmes = calmes + 1 if bouge < 0.1 else 0
            avant = maintenant

    def _corriger_par_la_vue(self, plan, nom: str = "saisie") -> bool:
        """Correction visuelle à la pré-saisie ; met `plan` à jour. False : abandon.

        Voir TOLERANCE_VISUELLE_M. L'écart se mesure toujours aux positions
        VOULUES au départ, et non à celles que prévoit la cinématique pour les
        angles corrigés : celles-là se déplacent avec la correction, et l'écart
        à elles ne diminue jamais. Premier essai le 28 novembre : 22 mm
        « restants » quand la pince était à 8,6 mm. On corrige sur la pastille
        verte, au bout du mors fixe, juste à côté de l'objet. La rose, à 10 cm
        de là, amplifierait le moindre écart d'orientation ; elle ne sert qu'à
        défaut de la verte.
        """
        voulues = {n: p[:2] for n, p in self._pastilles(plan["angles_pre"]).items()}
        correction = np.zeros(3)
        for _ in range(ITERATIONS_VISUELLES):
            vues = self._mesurer_pastilles(plan["angles_pre"])
            n = "verte" if "verte" in vues else "rose" if vues else None
            if n is None:
                print(f"  pastilles de la pince non vues — {nom} abandonnée")
                return False
            ecart = vues[n] - voulues[n]
            print(f"  mors vu à {np.linalg.norm(ecart) * 1000:.0f} mm de "
                  f"l'endroit prévu (pastille {n})")
            if np.linalg.norm(ecart) <= TOLERANCE_VISUELLE_M:
                return True
            correction[:2] -= ecart
            if np.linalg.norm(correction) > CORRECTION_VISUELLE_MAX_M:
                print(f"  correction visuelle démesurée — {nom} abandonnée")
                return False
            angles_pre, _ = self._solution_orientee(
                plan["pre"] + correction, plan["direction"], plan["angles_pre"])
            angles_cible, erreur_m = self._solution_orientee(
                plan["cible"] + correction, plan["direction"],
                plan["angles_cible"])
            if erreur_m > 0.015 \
                    or self._posture_refusee(f"pré-{nom}", angles_pre) \
                    or self._posture_refusee(nom, angles_cible):
                return False
            plan["angles_pre"], plan["angles_cible"] = angles_pre, angles_cible
            self._aller(angles_pre)
        vues = self._mesurer_pastilles(plan["angles_pre"])
        if "verte" not in vues or np.linalg.norm(
                vues["verte"] - voulues["verte"]) > 2 * TOLERANCE_VISUELLE_M:
            print(f"  la correction visuelle ne converge pas — {nom} abandonnée")
            return False
        return True

    def attraper(self, position=None, direction=None) -> bool:
        """Oriente poignet et mors pour une approche par le dessus, ouvre, saisit.

        Saisir par le dessus (poignet plongeant) plutôt que de côté évite de
        pousser un objet haut et fin avant de le pincer — observé le 23
        octobre 2026 sur un paquet de mouchoirs de poche debout. Voir
        `cinematique.ik.direction_approche_par_dessus` pour pourquoi 70° et
        pas 90° (butée de wrist_flex).

        Sans `position`, prend la dernière cible vue. Rend vrai si la pince
        tient l'objet ; le plan de la saisie reste dans `self.derniere_saisie`.
        """
        if position is None:
            position, direction = self.vision.derniere()
        if position is None:
            print("  aucune cible fraîche — rien à attraper")
            return False
        self.suit = False
        x, y = float(position[0]), float(position[1])
        if not self.atteignable(x, y, self.hauteur):
            print(f"  cible ({x:+.3f}, {y:+.3f}) hors d'atteinte — saisie "
                  "abandonnée")
            return False
        print(f"  saisie de ({x:+.3f}, {y:+.3f}), approche par le dessus")
        if direction is None:
            print("  objet trop rond pour avoir une orientation : prise telle quelle")
        plan = self._planifier((x, y, self.hauteur), direction)
        if plan is None:
            return False

        self.bras.ouvrir_pince()
        self._aller(plan["angles_pre"])
        if not self._corriger_par_la_vue(plan):
            return False
        self._aller(plan["angles_cible"], VITESSE_CONTACT_DEG_S)

        self.bras.fermer_pince()
        tenu = self.bras.pince_tient()
        print(f"  pince refermée — objet tenu : {'oui' if tenu else 'non'}")
        self.derniere_saisie = plan
        return tenu

    def _au_dessus(self, plan):
        """Posture à la verticale de la saisie, aussi haut que le poignet le
        permet parmi HAUTEURS_LEVEE_M ; None si aucune ne convient."""
        for hauteur in HAUTEURS_LEVEE_M:
            angles, erreur = self._solution_orientee(
                plan["cible"] + (0.0, 0.0, hauteur), plan["direction"],
                plan["angles_cible"])
            degres = angles_vers_degres(angles)
            if erreur <= 0.015 and posture_sure(angles)[0] \
                    and not any(limiter(sid, degres[sid])[1] for sid in AXES_BRAS):
                return angles
        print("  aucune posture de levée dans les butées")
        return None

    def soulever(self, plan) -> bool:
        """Remonte verticalement depuis la posture de `plan`, orientation gardée."""
        angles = self._au_dessus(plan)
        return angles is not None and self._aller(angles, VITESSE_CONTACT_DEG_S)

    def _charges(self) -> dict:
        return {sid: self.bras.charge(sid) for sid in AXES_SENTIS}

    def _descendre_au_contact(self, plan) -> bool:
        """Descend lentement vers la dépose et s'arrête quand l'objet touche.

        Le contact se lit dans la charge de l'épaule et du coude : la table
        soutient l'objet, donc le bras, et leur charge chute — d'environ 40
        pour mille pour l'épaule à la dépose du stick, le 28 novembre 2026,
        exactement à la hauteur attendue. La charge lue est grossière (par pas
        d'une vingtaine) et bruitée : on suit la somme des deux, moyennée sur
        quatre relevés. Deux pièges, vus le même jour :
          - la mise en mouvement fait elle-même sauter la charge (coude de +112
            à -24 pour mille, frottements et jeu) : la descente est donc faite
            d'une traite, à vitesse constante, et la référence prise en plein
            mouvement, juste avant d'armer la détection ;
          - armée trop tôt, la détection a lâché le stick 3 cm au-dessus de la
            table : elle ne l'est qu'à ARMEMENT_CONTACT_M de la hauteur où le
            contact est attendu.
        Au contact, le bras est figé sur sa position RÉELLE : il cesse de
        pousser. Sans contact senti, on lâche au plus bas permis.
        Rend False si la descente est refusée. Le relevé reste dans
        `self.journal_contact`.
        """
        attendu = self._pastilles(plan["angles_cible"])["verte"][2]
        angles_bas, erreur = self._solution_orientee(
            plan["cible"] - (0.0, 0.0, DEPASSEMENT_CONTACT_M), plan["direction"],
            plan["angles_cible"])
        if erreur > 0.015 or self._posture_refusee("dépose", angles_bas) \
                or self._pastilles(angles_bas)["verte"][2] < Z_MINI_MORS_M:
            print("  descente de dépose refusée")
            return False

        self.asser.regler_vitesse(articulaire=VITESSE_POSE_DEG_S,
                                  accel_articulaire=ACCEL_POSE_DEG_S2)
        self.asser.viser_angles(angles_bas)
        cibles_deg = angles_vers_degres(angles_bas)
        pastille = np.append(self.modele["pastille_m"], 1.0)
        from cinematique.ik import bras as chaine
        self.journal_contact = journal = []
        reference = None
        debut = time.monotonic()
        while time.monotonic() - debut < 20:
            charges = self._charges()
            reels = self.bras.lire_positions()
            z = float((chaine.forward_kinematics(vecteur_complet(reels))
                       @ pastille)[2])
            journal.append({"t": time.monotonic() - debut, "z": z, **charges})
            signal = [sum(j[sid] for sid in AXES_SENTIS) for j in journal]
            arme = z < attendu + ARMEMENT_CONTACT_M
            if arme and reference is None and len(journal) >= 8:
                reference = float(np.median(signal[-8:]))
            if reference is not None and \
                    abs(np.mean(signal[-4:]) - reference) > SEUIL_CONTACT:
                self.asser.immobiliser()
                print(f"  table sentie, bout des mors à {z * 100:.1f} cm "
                      f"(attendu {attendu * 100:.1f})")
                break
            consigne = self.asser.etat()["consigne_deg"]
            if max(abs(consigne[sid] - cibles_deg[sid]) for sid in AXES_BRAS) < 0.3:
                self.asser.immobiliser()
                print(f"  table non sentie, lâché au plus bas "
                      f"({z * 100:.1f} cm)")
                break
            time.sleep(0.01)
        self._attendre_immobile()
        return True

    def deposer(self, x: float, y: float) -> bool:
        """Pose l'objet tenu en (x, y), là où il aurait été pris, et remonte.

        Le transport passe à la verticale du point de dépose (HAUTEURS_LEVEE_M), pour que l'objet pendu sous la pince ne frotte pas la table. La
        correction visuelle est tentée, mais l'objet tenu peut cacher les
        pastilles : on dépose alors sur la seule foi de la cinématique.
        """
        print(f"  dépose en ({x:+.3f}, {y:+.3f})")
        if not dans_zone(x, y):
            print("  hors de la zone de travail — dépose abandonnée")
            return False
        plan = self._planifier((x, y, self.hauteur), nom="dépose")
        if plan is None:
            return False
        haute = self._au_dessus(plan)
        if haute is None:
            return False
        self._aller(haute, tolerance_deg=TOLERANCE_PASSAGE_DEG)
        self._aller(plan["angles_pre"])
        if self._mesurer_pastilles(plan["angles_pre"]):
            if not self._corriger_par_la_vue(plan, nom="dépose"):
                return False
        else:
            print("  pastilles cachées par l'objet : dépose sans correction")
        # Descendre lentement jusqu'à sentir la table, s'arrêter là sans
        # forcer, entrouvrir seulement, puis remonter lentement. Le 28
        # novembre 2026, déposé à la hauteur de saisie à vitesse normale puis
        # pince grande ouverte, le stick a été renversé : le bras tremblait
        # en forçant contre la table au moment de lâcher.
        if not self._descendre_au_contact(plan):
            return False
        self.bras.ouvrir_pince(de=OUVERTURE_LACHER_DEG,
                               vitesse=VITESSE_PINCE_LACHER)
        time.sleep(0.2)
        au_dessus = self._au_dessus(plan)
        if au_dessus is not None:
            self._aller(au_dessus, VITESSE_CONTACT_DEG_S)
        return True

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
                # attraper et deposer laissent leur propre vitesse
                self.asser.regler_vitesse(articulaire=self.args.vitesse)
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
            # À la vitesse de croisière, pas à celle laissée par la dernière
            # action : à 100 deg/s, l'épaule a déclenché l'arrêt sur charge.
            self.asser.regler_vitesse(articulaire=self.args.vitesse,
                                      accel_articulaire=ACCEL_MAX_REPOS_DEG_S2)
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
