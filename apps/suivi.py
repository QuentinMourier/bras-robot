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

from cinematique.ik import (ANGLE_APPROCHE_PAR_DESSUS_DEG,
                            angles_pour_oriente, angles_utiles,
                            direction_approche_par_dessus, position_de,
                            vecteur_complet)
from cinematique.orientation import roulis_pour_aligner
from cinematique.securite import dans_zone, ik_est_valide, posture_sure
from materiel.etalonnage import (AXE_PINCE, PINCE_FERMEE,
                                 angles_vers_degres, limiter)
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
# Moins, si le poignet y bute. Tout près de la base (D8, 2 décembre 2026), le
# poignet est en butée dès 1 cm au-dessus de la saisie : d'où 2 et 1 cm.
RECULS_SAISIE_M = (RECUL_SAISIE_M, 0.04, 0.03, 0.02, 0.01)
# Dégagement près de la base, voir `_chemin_de_degagement`.
LEVEES_BASSES_M = (0.015, 0.01)
PAS_DEGAGEMENT_M = 0.01
DEGAGEMENT_MAX_M = 0.12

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
# Hauteur inconnue (dépose sur un plateau, une boîte…) : détection armée dès le
# début, mais la référence n'est prise qu'une fois la mise en mouvement passée.
DELAI_REFERENCE_S = 0.6
# … et un écart passager ne suffit pas : le 30 novembre 2026, un pion (léger,
# donc presque rien à sentir) a été lâché 2,7 cm au-dessus du plateau. Il faut
# l'écart sur autant de relevés d'affilée (~15 ms chacun).
CONFIRMATIONS_CONTACT = 6
DEPASSEMENT_CONTACT_M = 0.010
OUVERTURE_LACHER_DEG = 25.0
VITESSE_PINCE_LACHER = 150
# Plancher du bout des mors : la table elle-même. Il était à 2,5 cm tant que
# le bras manquait de précision ; depuis la correction à la vue (28 novembre
# 2026), il empêchait seulement de prendre les objets plats. Plus bas, et
# seulement au contact, jamais plus de DEPASSEMENT_CONTACT_M sous la table.
Z_MINI_MORS_M = 0.0
# Saisie au contact, pour un objet plat (un stylo couché) : la pince descend
# lentement jusqu'à sentir la table, au lieu de viser une hauteur qu'une erreur
# de quelques millimètres ferait heurter. Plat = saisi au plancher de
# `vision.objets.Objet.hauteur_saisie`, ou mors qui passeraient sous la table.
# Pas sur le seul critère « mors près de la table » : le 30 novembre 2026, un
# pion visé par la tête (2,8 cm) a été pris au ras du plateau, et renversé.
HAUTEUR_OBJET_PLAT_M = 0.022
MARGE_TABLE_M = 0.003          # au contact, la pince part de juste au-dessus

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

# Saisie d'une pièce par sa tête, le sommet étant donné par la vision (voir
# apps.echecs). Le 1er décembre 2026, visé « à 2,8 cm », un pion a été serré à
# sa base : le bout des mors descend 1,4 cm sous la hauteur visée. On place
# donc directement le bout des mors sous le sommet vu : au plus
# BOUT_SOUS_SOMMET_M dessous, et jamais sous les deux tiers de la hauteur.
# Avec 1,5 cm fixes, un pion de 3 cm était encore pris à mi-hauteur.
BOUT_SOUS_SOMMET_M = 0.006   # 1 cm restait un poil bas (1er décembre 2026)
PART_TETE = 1 / 3
# Le bout des mors réel (codeurs) ne doit pas être plus bas que voulu de plus
# de ÉCART_HAUTEUR_MAX_M au moment de serrer.
ECART_HAUTEUR_MAX_M = 0.003
MORS_POSE_M = 0.005        # bout des mors plus haut que voulu : posé sur la pièce
# Dépose d'une pièce dont on connaît la hauteur : descendre là où son pied
# touche, et pas plus de DEPASSEMENT_PIECE_M dessous. Le 1er décembre 2026,
# le contact non senti, le bras a poussé 1 cm sous le plateau, en biais : le
# damier a glissé.
DEPASSEMENT_PIECE_M = 0.001   # 3 mm appuyaient : la pièce pivotait dans la pince (2 décembre)
# Avant de serrer, le bout du mors fixe (pastille verte) doit être vu à moins
# de TOLERANCE_SERRAGE_M de sa place ; on corrige au plus de
# CORRECTION_SERRAGE_MAX_M, mors autour de la tête : au-delà, on remonte.
TOLERANCE_SERRAGE_M = 0.005   # 3 mm : inatteignable bras tendu à 50° (E5, 2 déc.)
CORRECTION_SERRAGE_MAX_M = 0.012
ESSAIS_SERRAGE = 4
PRECISION_PLAN_M = 0.008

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
        self.vitesse_transport = VITESSE_LIBRE_DEG_S   # objet tenu, deg/s
        # Réglables par une application (apps.echecs) :
        #   angles_approche : inclinaisons essayées, de la plus plongeante à la
        #     plus couchée, pour gagner en portée ;
        #   hauteurs_levee : levées essayées, de la plus haute à la plus basse ;
        #   zone : f(x, y) -> bool, la zone permise (défaut : la zone étalonnée).
        self.angles_approche = (ANGLE_APPROCHE_PAR_DESSUS_DEG,)
        self.hauteurs_levee = HAUTEURS_LEVEE_M
        self.zone = dans_zone
        self.distance_mors = DISTANCE_AU_MORS_FIXE_M
        self.roulis = ROULIS_SUIVI_RAD    # roulis de la pince pour saisir
        self.rose_fiable = True           # faux si la pince n'est pas grande ouverte
        # Faux : placement sur la seule cinématique, sans corriger d'après la
        # pastille (pince inclinée, capuchon vu de biais : centre faussé).
        self.vue_pastille = True
        self.ouverture_lacher = OUVERTURE_LACHER_DEG
        self.recentrer = None             # (plan) -> décalage xy (m) de l'objet vu, ou None
        self.passage_haut = False         # vrai : passer au-dessus avant la pré-saisie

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
            try:
                solution = angles_pour_oriente(*visee, direction,
                                               angles_initiaux=depart, essais=1)
            except ValueError:
                # ikpy, hors de portée, part parfois d'un point non fini :
                # c'est un refus, pas une panne.
                return np.asarray(angles_depart, dtype=float)[:5], float("inf")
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
        self.image_mesure = image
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
        angles[4] = self.roulis
        return angles

    def _planifier(self, objet, direction_objet=None, nom: str = "saisie"):
        """Le premier plan possible parmi `self.angles_approche`, ou None.

        Un plan dont l'IK est déjà imprécise de plus de PRECISION_PLAN_M ne
        laisse aucune marge à la correction visuelle (B5, 1er décembre 2026 :
        5 mm de correction, 18 mm d'erreur) : on lui préfère l'angle suivant,
        et on ne le garde qu'à défaut.
        """
        secours = None
        for i, angle in enumerate(self.angles_approche):
            dernier = i == len(self.angles_approche) - 1
            plan = self._planifier_incline(objet, direction_objet, nom, angle,
                                           bavard=dernier and secours is None)
            if plan is None:
                continue
            plan["angle"] = angle
            if plan["erreur"] > PRECISION_PLAN_M and len(self.angles_approche) > 1:
                secours = secours or plan
                continue
            secours = plan
            break
        if secours is not None and secours["angle"] != ANGLE_APPROCHE_PAR_DESSUS_DEG:
            print(f"  {nom} : approche inclinée à {secours['angle']:.0f}°")
        return secours

    def _planifier_incline(self, objet, direction_objet=None,
                           nom: str = "saisie",
                           angle: float = None, bavard: bool = True):
        """Postures de pré-saisie et de saisie pour `objet` (x, y, z), ou None.

        Sert aussi à la dépose : déposer, c'est revenir là où l'objet aurait
        été pris s'il s'était trouvé à cet endroit.
        """
        objet = np.asarray(objet, dtype=float)
        direction_approche = direction_approche_par_dessus(
            objet[0], objet[1],
            ANGLE_APPROCHE_PAR_DESSUS_DEG if angle is None else angle)
        if not bavard:
            # Essais d'angles : seuls les refus du dernier sont dits.
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                return self._planifier_incline(objet, direction_objet, nom,
                                               angle, bavard=True)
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
                - self.distance_mors * self._direction_ouverture(angles_cible)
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
                "angles_pre": angles_pre, "angles_cible": angles_cible,
                "erreur": erreur_m}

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

    def _recentrer_sur_objet(self, plan, nom: str) -> bool:
        """Pince en pré-saisie au-dessus de la case : la caméra mesure où est
        vraiment l'objet, et la cible se décale d'autant. La position de la
        case donne la visée grossière, la vue la visée fine (fou f8, tête
        étroite, saisi de travers le 2 décembre 2026)."""
        decalage = self.recentrer(plan)
        if decalage is None:
            return True
        correction = np.array([decalage[0], decalage[1], 0.0])
        angles_pre, _ = self._solution_orientee(
            np.asarray(plan["pre"]) + correction, plan["direction"],
            plan["angles_pre"])
        angles_cible, erreur_m = self._solution_orientee(
            np.asarray(plan["cible"]) + correction, plan["direction"],
            plan["angles_cible"])
        if erreur_m > 0.005 or self._posture_refusee(f"pré-{nom}", angles_pre) \
                or self._posture_refusee(nom, angles_cible):
            print("  recentrage impossible : visée sur la case")
            return True
        plan["pre"] = np.asarray(plan["pre"]) + correction
        plan["cible"] = np.asarray(plan["cible"]) + correction
        plan["angles_pre"], plan["angles_cible"] = angles_pre, angles_cible
        self._aller(angles_pre)
        return True

    def _corriger_par_la_vue(self, plan, nom: str = "saisie",
                             tolerer_invisible: bool = False) -> bool:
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
        if not self.vue_pastille:
            if nom == "saisie" and self.recentrer is not None:
                return self._recentrer_sur_objet(plan, nom)
            return True
        voulues = {n: p[:2] for n, p in self._pastilles(plan["angles_pre"]).items()}
        correction = np.zeros(3)
        for _ in range(ITERATIONS_VISUELLES):
            vues = self._mesurer_pastilles(plan["angles_pre"])
            n = "verte" if "verte" in vues else "rose" if vues else None
            if n == "rose" and (tolerer_invisible or not self.rose_fiable):
                # La rose seule trompe sous un objet tenu, et pince entrouverte
                # (étalonnée grande ouverte : 53 mm d'écart en g8, 2 décembre).
                n = None
            if n is None:
                if tolerer_invisible:
                    print(f"  pastilles cachées : {nom} sans plus de correction")
                    return True
                print(f"  pastilles de la pince non vues — {nom} abandonnée")
                return False
            ecart = vues[n] - voulues[n]
            print(f"  mors vu à {np.linalg.norm(ecart) * 1000:.0f} mm de "
                  f"l'endroit prévu (pastille {n})")
            if np.linalg.norm(ecart) <= TOLERANCE_VISUELLE_M:
                plan["cible"] = np.asarray(plan["cible"]) + correction
                plan["pre"] = np.asarray(plan["pre"]) + correction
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
            if erreur_m > 0.015:
                print(f"  posture corrigée imprécise ({erreur_m * 1000:.0f} mm)"
                      f" — {nom} abandonnée")
                return False
            if self._posture_refusee(f"pré-{nom}", angles_pre) \
                    or self._posture_refusee(nom, angles_cible):
                return False
            plan["angles_pre"], plan["angles_cible"] = angles_pre, angles_cible
            self._aller(angles_pre)
        vues = self._mesurer_pastilles(plan["angles_pre"])
        if tolerer_invisible and "verte" not in vues:
            return True
        if "verte" not in vues or np.linalg.norm(
                vues["verte"] - voulues["verte"]) > 2 * TOLERANCE_VISUELLE_M:
            print(f"  la correction visuelle ne converge pas — {nom} abandonnée")
            return False
        return True

    def attraper(self, position=None, direction=None, sommet=None,
                 ouverture=None, piece_en_place=None,
                 serrage=None) -> bool:
        """Oriente poignet et mors pour une approche par le dessus, ouvre, saisit.

        Saisir par le dessus (poignet plongeant) plutôt que de côté évite de
        pousser un objet haut et fin avant de le pincer — observé le 23
        octobre 2026 sur un paquet de mouchoirs de poche debout. Voir
        `cinematique.ik.direction_approche_par_dessus` pour pourquoi 70° et
        pas 90° (butée de wrist_flex).

        Sans `position`, prend la dernière cible vue. Rend vrai si la pince
        tient l'objet ; le plan de la saisie reste dans `self.derniere_saisie`.

        `sommet` (m) : hauteur du dessus de l'objet, vue par la caméra. Le bout
        des mors est alors placé BOUT_SOUS_SOMMET_M dessous (la tête d'une
        pièce d'échecs), et la pince ne se ferme qu'une fois le mors vu à sa
        place (voir `_placement_juste`), `piece_en_place(image)` ne disant
        pas que la pièce a bougé. `ouverture` (degrés depuis PINCE_FERMEE) :
        n'ouvrir que d'autant.
        """
        if position is None:
            position, direction = self.vision.derniere()
        if position is None:
            print("  aucune cible fraîche — rien à attraper")
            return False
        self.suit = False
        self.serree = False        # la pince s'est-elle refermée ?
        x, y = float(position[0]), float(position[1])
        if sommet is not None:
            self.hauteur = sommet
        # Pièce au sommet connu : la planification orientée, plus bas, est le
        # vrai test ; l'IK générique de `atteignable` refusait F4 à 2,7 cm.
        if not (self.zone(x, y) if sommet is not None
                else self.atteignable(x, y, self.hauteur)):
            print(f"  cible ({x:+.3f}, {y:+.3f}) hors d'atteinte — saisie "
                  "abandonnée")
            return False
        print(f"  saisie de ({x:+.3f}, {y:+.3f}), approche par le dessus")
        if direction is None:
            print("  objet trop rond pour avoir une orientation : prise telle quelle")
        plan = self._planifier((x, y, self.hauteur), direction)
        if plan is None:
            return False
        bas = min(p[2] for p in self._pastilles(plan["angles_cible"]).values())
        au_contact = sommet is None and (self.hauteur <= HAUTEUR_OBJET_PLAT_M
                                         or bas < Z_MINI_MORS_M)
        if sommet is not None:
            # Bout des mors sous le sommet ; la dépose rejouera cette hauteur.
            self.hauteur = self.hauteur_pour_sommet(x, y, sommet, bas)
            print(f"  sommet vu à {sommet * 100:.1f} cm : bout des mors à "
                  f"{self.bout_voulu * 100:.1f} cm")
            plan = self._planifier((x, y, self.hauteur), direction)
            if plan is None:
                return False
        if au_contact:
            # Objet plat : viser les mors juste au-dessus de la table, puis
            # laisser la table arrêter la descente.
            print("  objet plat : saisie au contact de la table")
            plan = self._planifier(
                (x, y, self.hauteur - bas + MARGE_TABLE_M), direction)
            if plan is None:
                return False

        if ouverture is None:
            self.bras.ouvrir_pince()
        else:
            self.bras.ouvrir_pince(jusqu_a=PINCE_FERMEE + ouverture)
        if self.passage_haut:
            # D'abord à la verticale, en haut, déjà incliné : rejoindre la
            # pré-saisie depuis le repos faisait passer le poignet au-delà de
            # la verticale, au ras des pièces (dame d8, 2 décembre 2026).
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                haut = self._au_dessus(plan)
            if haut is not None:
                self._aller(haut, tolerance_deg=4.0)
        self._aller(plan["angles_pre"])
        if not self._corriger_par_la_vue(plan):
            return False
        if au_contact:
            if not self._descendre_au_contact(plan, nom="saisie"):
                return False
        else:
            self._aller(plan["angles_cible"], VITESSE_CONTACT_DEG_S)
        if sommet is not None and not self._placement_juste(plan,
                                                            piece_en_place):
            self._aller(plan["angles_pre"], VITESSE_CONTACT_DEG_S)
            return False

        if serrage is None:
            self.bras.fermer_pince()
        else:
            self.bras.fermer_pince(serrage=serrage)
        self.serree = True
        print(f"  pince calée à "
              f"{self.bras.degres_servo((AXE_PINCE,))[AXE_PINCE]:+.1f}°")
        tenu = self.bras.pince_tient()
        print(f"  pince refermée — objet tenu : {'oui' if tenu else 'non'}")
        self.derniere_saisie = plan
        return tenu

    def hauteur_pour_sommet(self, x: float, y: float, sommet: float,
                            bas: float = None):
        """La hauteur à viser pour que le bout des mors serre la tête d'une
        pièce dont le dessus est à `sommet` ; None si inaccessible en (x, y).
        `bas` : le bout des mors quand on vise `sommet`, s'il est déjà connu."""
        if bas is None:
            plan = self._planifier((x, y, sommet), nom="essai")
            if plan is None:
                return None
            bas = min(p[2] for p in
                      self._pastilles(plan["angles_cible"]).values())
        self.bout_voulu = sommet - min(BOUT_SOUS_SOMMET_M, sommet * PART_TETE)
        return sommet + self.bout_voulu - bas

    def _placement_juste(self, plan, piece_en_place=None) -> bool:
        """Vrai si l'on peut serrer : mors vu à sa place, objet resté là.

        Mors descendus autour de la tête, on regarde : le bout du mors fixe
        doit être à TOLERANCE_SERRAGE_M de la place voulue, sinon on corrige
        à petits pas. `piece_en_place(image)` rend False si la pièce a bougé
        (poussée par un mors), None si on ne la voit plus. Sans pastille
        visible, on ne serre pas : on ne sait pas où est la pince.
        """
        # Hauteur : la caméra seule ne la sépare pas d'un décalage à plat (une
        # vue, un rayon) ; ce sont les codeurs qui disent où est le bout des
        # mors, comparé à la tête.
        bas_reel = min(p[2] for p in self._pastilles(
            self.bras.lire_positions()).values())
        print(f"  bout des mors à {bas_reel * 100:.1f} cm "
              f"(voulu {self.bout_voulu * 100:.1f})")
        if bas_reel < self.bout_voulu - ECART_HAUTEUR_MAX_M:
            print("  mors trop bas, sous la tête — pas de serrage")
            return False
        if bas_reel > self.bout_voulu + MORS_POSE_M:
            # Arrêté bien au-dessus : un mors s'est posé sur la pièce (g8,
            # 2 décembre 2026 : 3,8 cm pour 2,9, cavalier projeté au serrage).
            print("  mors posé sur la pièce — pas de serrage")
            return False
        if not self.vue_pastille:
            if piece_en_place is not None:
                self._attendre_immobile()
                image = self.vision.image_apres(time.monotonic())
                if image is not None and piece_en_place(image) is False:
                    print("  la pièce a bougé — pas de serrage")
                    return False
            return True
        voulue = self._pastilles(plan["angles_cible"])["verte"][:2]
        cible = np.array(plan["cible"], dtype=float)
        correction = np.zeros(3)
        for _ in range(ESSAIS_SERRAGE):
            vues = self._mesurer_pastilles(plan["angles_cible"])
            if piece_en_place is not None and self.image_mesure is not None \
                    and piece_en_place(self.image_mesure) is False:
                print("  la pièce a bougé — pas de serrage")
                return False
            if "verte" not in vues:
                print("  bout du mors caché : placement invérifiable — pas de "
                      "serrage")
                return False
            ecart = vues["verte"] - voulue
            print(f"  avant serrage : mors à {np.linalg.norm(ecart) * 1000:.0f}"
                  " mm de sa place")
            if np.linalg.norm(ecart) <= TOLERANCE_SERRAGE_M:
                plan["cible"] = cible + correction
                return True
            correction[:2] -= ecart
            if np.linalg.norm(correction) > CORRECTION_SERRAGE_MAX_M:
                print("  mors trop loin de sa place — pas de serrage")
                return False
            angles, erreur_m = self._solution_orientee(
                cible + correction, plan["direction"], plan["angles_cible"])
            if erreur_m > 0.015 or self._posture_refusee("saisie", angles):
                return False
            plan["angles_cible"] = angles
            self._aller(angles, VITESSE_CONTACT_DEG_S)
        print("  le mors ne se place pas — pas de serrage")
        return False

    def _au_dessus(self, plan):
        """Posture à la verticale de la saisie, aussi haut que le poignet le
        permet parmi HAUTEURS_LEVEE_M ; None si aucune ne convient."""
        # Loin du bras, garder l'inclinaison de la saisie en levant ne passe
        # pas toujours (B5, 1er décembre 2026) : on essaie alors les autres.
        x, y = plan["cible"][:2]
        directions = [plan["direction"]] + [
            direction_approche_par_dessus(x, y, a) for a in self.angles_approche]
        for hauteur in self.hauteurs_levee:
            for direction in directions:
                angles, erreur = self._solution_orientee(
                    plan["cible"] + (0.0, 0.0, hauteur), direction,
                    plan["angles_cible"])
                degres = angles_vers_degres(angles)
                if erreur <= 0.015 and posture_sure(angles)[0] \
                        and not any(limiter(sid, degres[sid])[1]
                                    for sid in AXES_BRAS):
                    return angles
        print("  aucune posture de levée dans les butées")
        return None

    def _chemin_de_degagement(self, plan, bavard: bool = True):
        """Postures pour lever quand la verticale est impossible, ou None.

        Tout près de la base, le poignet bute dès que la pince monte (D8,
        2 décembre 2026 : une pièce de 6 cm prise à 5,4 cm, pas plus de 6,5 cm
        possibles, quelle que soit l'inclinaison) ; bras tendu, loin de la
        base, monter sur place raccourcit la portée. On lève donc à peine,
        puis l'on s'écarte de la base (près) ou l'on s'en rapproche (loin)
        par pas de PAS_DEGAGEMENT_M en montant à chaque pas autant qu'on le
        peut, jusqu'à pouvoir monter tout à fait. Avec des pièces voisines,
        ce trajet bas les heurterait : apps.echecs doit s'en assurer.
        """
        import contextlib, io
        cible = np.asarray(plan["cible"], dtype=float)
        radial = np.array([cible[0], cible[1], 0.0])
        radial /= np.linalg.norm(radial)
        for sens, mot in ((1.0, "vers l'extérieur"), (-1.0, "vers la base")):
            for levee in LEVEES_BASSES_M:
                angles, erreur = self._solution_orientee(
                    cible + (0.0, 0.0, levee), plan["direction"],
                    plan["angles_cible"])
                if erreur > 0.015 or not self._posture_valide(angles):
                    continue
                chemin, z = [angles], levee
                for k in range(1, int(DEGAGEMENT_MAX_M / PAS_DEGAGEMENT_M) + 1):
                    suivant = None
                    for dz in (0.02, 0.01, 0.0):   # monter dès que possible
                        point = cible + (0.0, 0.0, z + dz) \
                            + sens * k * PAS_DEGAGEMENT_M * radial
                        angles, erreur = self._solution_orientee(
                            point, plan["direction"], chemin[-1])
                        if erreur <= 0.015 and self._posture_valide(angles):
                            suivant = (angles, z + dz, point)
                            break
                    if suivant is None:
                        break
                    angles, z, point = suivant
                    chemin.append(angles)
                    faux_plan = {"cible": point - (0.0, 0.0, z),
                                 "direction": plan["direction"],
                                 "angles_cible": angles}
                    with contextlib.redirect_stdout(io.StringIO()):
                        haute = self._au_dessus(faux_plan)
                    if haute is not None:
                        chemin.append(haute)
                        plan["levee_degagement"] = levee
                        if bavard:
                            print(f"  levée sur place impossible : "
                                  f"{k * PAS_DEGAGEMENT_M * 100:.0f} cm {mot} "
                                  f"en montant, puis montée")
                        return chemin
        return None

    def _corriger_en_bas(self, plan, angles_bas) -> None:
        """Correction visuelle au point bas d'une arrivée par le côté.

        Sans elle, au bout de la portée, la pièce a été posée à cheval sur E1
        et F1 (2 décembre 2026) : là, seule la cinématique guidait le bras.
        Met à jour plan["cible"] et plan["angles_cible"] ; sans pastille
        verte visible (la pièce tenue la cache souvent), on n'y touche pas.
        """
        levee = np.array([0.0, 0.0, plan["levee_degagement"]])
        voulue = self._pastilles(angles_bas)["verte"][:2]
        cible = np.asarray(plan["cible"], dtype=float)
        correction = np.zeros(3)
        angles = angles_bas
        for _ in range(ITERATIONS_VISUELLES):
            vues = self._mesurer_pastilles(angles)
            if "verte" not in vues:
                print("  pastille verte cachée : dépose sans correction")
                break
            ecart = vues["verte"] - voulue
            print(f"  au point bas, mors à {np.linalg.norm(ecart) * 1000:.0f} "
                  "mm de sa place")
            if np.linalg.norm(ecart) <= TOLERANCE_VISUELLE_M:
                break
            correction[:2] -= ecart
            if np.linalg.norm(correction) > CORRECTION_SERRAGE_MAX_M * 2:
                print("  correction démesurée : ignorée")
                correction[:] = 0.0
                break
            nouveaux, erreur = self._solution_orientee(
                cible + levee + correction, plan["direction"], angles)
            if erreur > 0.015 or not self._posture_valide(nouveaux):
                correction[:2] += ecart
                break
            angles = nouveaux
            self._aller(angles, VITESSE_CONTACT_DEG_S)
        plan["cible"] = cible + correction
        plan["angles_cible"] = angles

    def _posture_valide(self, angles) -> bool:
        degres = angles_vers_degres(angles)
        return posture_sure(angles)[0] and not any(
            limiter(sid, degres[sid])[1] for sid in AXES_BRAS)

    def peut_lever(self, plan) -> bool:
        """Levée possible depuis `plan`, directe ou par dégagement ?"""
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            return self._au_dessus(plan) is not None \
                or self._chemin_de_degagement(plan, bavard=False) is not None

    def soulever(self, plan) -> bool:
        """Remonte verticalement depuis la posture de `plan`, orientation
        gardée ; trop près de la base, par un dégagement."""
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            angles = self._au_dessus(plan)
        if angles is not None:
            return self._aller(angles, VITESSE_CONTACT_DEG_S)
        chemin = self._chemin_de_degagement(plan)
        if chemin is None:
            print("  aucune posture de levée dans les butées")
            return False
        for angles in chemin:
            if not self._aller(angles, VITESSE_CONTACT_DEG_S):
                return False
        return True

    def _charges(self) -> dict:
        return {sid: self.bras.charge(sid) for sid in AXES_SENTIS}

    def _descendre_au_contact(self, plan, nom: str = "dépose",
                              hauteur_inconnue: bool = False,
                              depassement: float = DEPASSEMENT_CONTACT_M) -> bool:
        """Descend lentement vers la dépose et s'arrête quand l'objet touche.

        Sert aussi à la saisie d'un objet plat : ce sont alors les mors, pince
        ouverte, qui touchent la table.

        `hauteur_inconnue` : on ne sait pas où est la surface (un plateau posé
        sur la table). La détection est armée sur toute la descente, la
        référence prise après DELAI_REFERENCE_S de mouvement ; la table reste
        le plus bas où l'on descende.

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
            plan["cible"] - (0.0, 0.0, depassement), plan["direction"],
            plan["angles_cible"])
        if erreur > 0.015 or self._posture_refusee(nom, angles_bas) \
                or self._pastilles(angles_bas)["verte"][2] \
                < Z_MINI_MORS_M - DEPASSEMENT_CONTACT_M:
            print(f"  descente de {nom} refusée")
            return False

        self.asser.regler_vitesse(articulaire=VITESSE_POSE_DEG_S,
                                  accel_articulaire=ACCEL_POSE_DEG_S2)
        self.asser.viser_angles(angles_bas)
        cibles_deg = angles_vers_degres(angles_bas)
        pastille = np.append(self.modele["pastille_m"], 1.0)
        from cinematique.ik import bras as chaine
        self.journal_contact = journal = []
        reference = None
        confirmations = 0
        debut = time.monotonic()
        while time.monotonic() - debut < 20:
            charges = self._charges()
            reels = self.bras.lire_positions()
            z = float((chaine.forward_kinematics(vecteur_complet(reels))
                       @ pastille)[2])
            journal.append({"t": time.monotonic() - debut, "z": z, **charges})
            signal = [sum(j[sid] for sid in AXES_SENTIS) for j in journal]
            if hauteur_inconnue:
                arme = journal[-1]["t"] > DELAI_REFERENCE_S
            else:
                arme = z < attendu + ARMEMENT_CONTACT_M
            if arme and reference is None and len(journal) >= 8:
                reference = float(np.median(signal[-8:]))
            ecart = reference is not None and \
                abs(np.mean(signal[-4:]) - reference) > SEUIL_CONTACT
            confirmations = confirmations + 1 if ecart else 0
            if confirmations >= (CONFIRMATIONS_CONTACT if hauteur_inconnue
                                 else 1):
                self.asser.immobiliser()
                print(f"  table sentie, bout des mors à {z * 100:.1f} cm "
                      f"(attendu {attendu * 100:.1f})")
                break
            consigne = self.asser.etat()["consigne_deg"]
            if max(abs(consigne[sid] - cibles_deg[sid]) for sid in AXES_BRAS) < 0.3:
                self.asser.immobiliser()
                print(f"  table non sentie, arrêt au plus bas "
                      f"({z * 100:.1f} cm)")
                break
            time.sleep(0.01)
        self._attendre_immobile()
        return True

    def deposer(self, x: float, y: float, hauteur_inconnue: bool = False,
                hauteur_connue: bool = False) -> bool:
        """Pose l'objet tenu en (x, y), là où il aurait été pris, et remonte.

        Le transport passe à la verticale du point de dépose (HAUTEURS_LEVEE_M), pour que l'objet pendu sous la pince ne frotte pas la table. La
        correction visuelle est tentée, mais l'objet tenu peut cacher les
        pastilles : on dépose alors sur la seule foi de la cinématique.
        """
        print(f"  dépose en ({x:+.3f}, {y:+.3f})")
        if not self.zone(x, y):
            print("  hors de la zone de travail — dépose abandonnée")
            return False
        plan = self._planifier((x, y, self.hauteur), nom="dépose")
        if plan is None:
            return False
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            haute = self._au_dessus(plan)
        chemin = None
        if haute is None:
            # Pas de verticale au-dessus de la dépose : on y arrive par le
            # chemin de dégagement parcouru à l'envers.
            chemin = self._chemin_de_degagement(plan)
            if chemin is None:
                print("  aucune posture de levée dans les butées")
                return False
            haute = chemin[-1]
        self._aller(haute, self.vitesse_transport,
                    tolerance_deg=TOLERANCE_PASSAGE_DEG)
        if chemin is not None:
            for angles in reversed(chemin[:-1]):
                self._aller(angles, VITESSE_CONTACT_DEG_S)
            self._corriger_en_bas(plan, chemin[0])
        else:
            self._aller(plan["angles_pre"], self.vitesse_transport)
        # Seule la verte compte ici : l'objet tenu la cache souvent, et la rose
        # seule, à 10 cm du bout, a donné le 30 novembre 2026 des écarts de
        # 27 et 30 mm sous un pion tenu — dépose faussée, puis abandonnée.
        if chemin is not None:
            pass
        elif "verte" in self._mesurer_pastilles(plan["angles_pre"]):
            # Un objet tenu cache la pastille par moments : on garde alors la
            # correction déjà faite (F4, 1er décembre 2026, dépose abandonnée).
            if not self._corriger_par_la_vue(plan, nom="dépose",
                                             tolerer_invisible=True):
                return False
        else:
            print("  pastille verte cachée par l'objet : dépose sans correction")
        # Descendre lentement jusqu'à sentir la table, s'arrêter là sans
        # forcer, entrouvrir seulement, puis remonter lentement. Le 28
        # novembre 2026, déposé à la hauteur de saisie à vitesse normale puis
        # pince grande ouverte, le stick a été renversé : le bras tremblait
        # en forçant contre la table au moment de lâcher.
        if hauteur_connue:
            # Hauteur connue : descendre lentement jusqu'au pied posé, sans
            # écouter la charge. Le 1er décembre 2026, un faux contact a lâché
            # une pièce 1 cm au-dessus du plateau.
            angles_bas, erreur = self._solution_orientee(
                plan["cible"] - (0.0, 0.0, DEPASSEMENT_PIECE_M),
                plan["direction"], plan["angles_cible"])
            if erreur > 0.015 or self._posture_refusee("dépose", angles_bas):
                return False
            self._aller(angles_bas, VITESSE_POSE_DEG_S)
            self._attendre_immobile()
        elif not self._descendre_au_contact(plan,
                                            hauteur_inconnue=hauteur_inconnue):
            return False
        self.bras.ouvrir_pince(de=self.ouverture_lacher,
                               vitesse=VITESSE_PINCE_LACHER)
        time.sleep(0.2)
        if chemin is not None:
            # D'abord droit vers le haut depuis la position corrigée : les
            # mors entrouverts sont encore autour de la tête.
            droit, erreur = self._solution_orientee(
                np.asarray(plan["cible"]) + (0.0, 0.0,
                                             plan["levee_degagement"]),
                plan["direction"], plan["angles_cible"])
            if erreur <= 0.015 and self._posture_valide(droit):
                self._aller(droit, VITESSE_CONTACT_DEG_S)
            for angles in chemin[1:]:
                self._aller(angles, VITESSE_CONTACT_DEG_S)
        else:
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
        print("  cible   " + ("aucune" if position is None else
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
