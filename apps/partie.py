"""Partie d'échecs contre le bras, sans intervention extérieure.

    python -m apps.partie --calibrer     # une fois : le cimetière
    python -m apps.partie                # jouer (le bras a les noirs)
    python -m apps.partie --bras blancs  # le bras a les blancs
    python -m apps.partie --deplacer e7e5 --reprendre e2e4   # un coup seul

Le bras joue par défaut les noirs, rangées 7 et 8, près de sa base ; tu as
les blancs et tu commences.

Déroulement d'un tour :
  - le bras, pince dressée au repos (hors du champ), photographie le damier ;
  - tu joues ; le programme voit ta main passer, attend qu'elle soit partie
    et que l'image soit stable, compare les cases avant/après et retient le
    coup légal qui explique le mieux les changements (python-chess) ; en cas
    de doute, il te demande de le taper ;
  - Stockfish répond ; parmi ses meilleurs coups, le bras joue le premier
    qu'il sait exécuter (prises vers le « cimetière » hors du damier, roque,
    prise en passant ; pour une promotion, il te demande de changer la
    pièce) ; une étape impossible, il te demande de la faire à la main.

À tout moment, taper un coup (« e7e5 ») puis Entrée le joue directement ;
« q » arrête la partie.

Chaque prise et chaque pose (apps.manipulation) : la pièce est visée au
centre de sa case corrigé de ce que la caméra voit de son pied, le geste est
calculé d'avance (IK exacte, collisions vérifiées sur un modèle de la pince
et des pièces), joué d'un trait, et le bras réel est recalé d'après ses
codeurs au-dessus de la pièce et en bas. Une prise ratée (mors posé sur la
tête, pince refermée sur rien) se voit, et se refait après une photo.

Calibrage (--calibrer) : emplacements du cimetière atteignables (calcul seul,
gardé dans partie.json). Le damier : le calage enregistré (plateau.json).
"""

import argparse
import contextlib
import io
import json
import select
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import chess
import chess.engine

from apps.echecs import Echecs, calage_enregistre
from apps.manipulation import (INCLINAISONS_DEG,
                               OUVERTURE_PRISE_DEG, OUVERTURE_TENUE_DEG,
                               Z_PLATEAU_M, Manipulateur)
from apps.suivi import ROULIS_SUIVI_RAD, Application
from materiel.approche import pose_repos
from cinematique.jacobienne import reperes
from materiel.etalonnage import PINCE_FERMEE, degres_vers_angles
from vision.etalonnage_3d import point_vers_pixel

FICHIER_CARTE = Path(__file__).resolve().parent.parent / "carte_bras.json"
# Erreur restante à la pose (pièce posée vue à la caméra, moins l'erreur du
# bras de carte_bras.json) : la pièce tenue n'est pas exactement là où le
# modèle de la pince la met. Apprise sur les pions seuls (voir _suivre_pose).
FICHIER_CARTE_POSE = Path(__file__).resolve().parent.parent / "carte_pose.json"
FICHIER = Path(__file__).resolve().parent.parent / "partie.json"

# Sommet de chaque pièce (m, repère du bras ; damier à 2 mm, palpé). Lu à
# la caméra le 2 décembre 2026 au soir : en montant le long de l'axe de
# chaque pièce noire (position vue, biais du pied corrigé), dernière hauteur
# où l'axe projeté tombe sur la pièce. Pions : 31,5 à 33,5 mm sur 7 pions
# (silhouette d'une tête ronde : 1,5 mm de trop) ; tours 40-43,5 ; cavaliers
# 40 ; fous 50-51 ; dame 60 ; roi 68. Les valeurs d'avant (pion 25,5 mm),
# tirées des taches, étaient 5 à 8 mm trop basses : la pince serrait le cou
# des pions (fermée à 3° au lieu de 6), ou le poussait.
HAUTEURS_DEFAUT = {"P": 0.031, "N": 0.040, "R": 0.040, "B": 0.0505,
                   "Q": 0.0595, "K": 0.067}
# Pince refermée sur rien : la tête a glissé sous un mors, la prise était
# trop haute ; chaque nouvel essai descend d'autant.
ABAISSEMENT_APRES_VIDE_M = 0.003
# Roulis de référence (mors fixe côté base) ; celui de chaque prise est
# choisi à part (Partie.choisir_geste), pour que l'axe des mors soit :
#   - pièce ronde : le long de la profondeur de la caméra, où elle situe le
#     moins bien les pieds (±2 mm, et 3 mm trop loin en moyenne). En se
#     fermant, les mors recentrent la tête dans leur axe (6 mm de jeu de
#     chaque côté) ; en travers, il faut viser à 3 mm près, ce que la caméra
#     fait bien ;
#   - cavalier : en travers de sa tête, perpendiculaire au museau (17 mm).
#     Mors fermés le long du museau, le mors fixe tombait dessus (g8, 2
#     décembre 2026) ; en b8, le même roulis prenait le cavalier en travers,
#     et ça marchait ;
#   - sinon, le plus proche possible de cet axe sans toucher une voisine
#     (pièce décalée contre une autre).
ROULIS_PRISE_RAD = ROULIS_SUIVI_RAD + np.pi / 2
ECART_AXE_CAVALIER_MAX_DEG = 35.0
# Cavaliers : direction de leur museau (rad), case par case. Au départ,
# tournés vers la caméra ; un cavalier posé par le bras a tourné avec la
# pince (suivi dans Partie._executer).
CAVALIERS_DEPART = ("b1", "g1", "b8", "g8")

# Où prendre une pièce : là où la caméra voit son pied. Sur la position de
# départ (14 pièces bien vues, 2 décembre 2026), les pieds sont vus 3 mm trop
# loin de la caméra en moyenne (biais corrigé), puis à ±2 mm. On visait une
# part seulement de l'écart vu (70 % pour une pièce posée à la main, 35 %
# posée par le bras) : mais une pièce posée par le bras est à 5-15 mm de là
# où il croit l'avoir mise (elle pend dans les mors), et les capuchons bombés
# chassent la tête au moindre décalage de travers. Viser 1,5 mm à côté d'un
# pion vu à 5 mm faisait rater la prise (e7, 2 décembre au soir) : on vise
# donc tout l'écart vu.
PART_VUE_MAIN = 1.0
PART_VUE_BRAS = 1.0
PART_VISIBLE_MIN = 0.3        # part du contour visible de la couleur de la pièce (le contour, convexe, déborde : 0,4 à 0,5 pour un pion bien vu)
ECART_VU_MAX_M = 0.028        # vue plus loin du centre : pas cette pièce (pièce entre 4 cases : 26 mm)
# Pied vu à plus de ça de là où on attendait la pièce : elle a vraiment
# bougé (trois fois le bruit de la caméra), on la vise là où on la voit.
ECART_FRANC_M = 0.006
# Une prise refermée à vide ou un mors posé sur la pièce se finit à la main
# (comme aux essais de précision). Seul un refus de la garde de centrage
# (pince ouverte, rien touché) donne un second essai : la carte du bras vient
# d'apprendre l'erreur exacte de ce geste (tour h3 à 35°, première visite :
# 8 mm le long des mors, 16 décembre 2026).
# Trois : la tolérance en travers étant serrée, le second essai (g7 : 5,2
# puis 2,0 mm) n'est pas toujours dedans (17 décembre 2026).
ESSAIS_PRISE = 3
# Juste avant de fermer : centre de la pièce sur le segment vert-rose à
# CENTRAGE_TRAVERS_M près en travers, et à CENTRAGE_LONG_M près du milieu des
# capuchons le long de lui (là où on la vise, loin des deux).
DOSSIER_CENTRAGE = None       # pour l'analyse : photos du centrage
ROULIS_ESSAYES = 3
VOISINES_M = 0.06
RAYON_PASSAGE_M = 0.012       # rayon d'une pièce, pour le couloir de passage    # 1,5 case autour du départ et de l'arrivée
# Inclinaison de la pince (degrés) par case, calculée hors ligne sur damier
# vide (4 décembre 2026) : 90 = verticale. Rangées 8 à 5 : verticale.
INCLINAISONS_ZONE = {
    "4": (80, 90, 90, 90, 90, 90, 90, 85),
    "3": (70, 75, 80, 85, 85, 80, 75, 70),
    "2": (50, 60, 65, 65, 65, 65, 60, 55),
    "1": (30, 40, 45, 50, 50, 45, 45, 35)}


def inclinaison_zone(case: str) -> float:
    """Inclinaison la plus verticale qui atteint `case` (90 hors damier)."""
    if len(case) != 2 or case[1] not in INCLINAISONS_ZONE:
        return 90.0
    return float(INCLINAISONS_ZONE[case[1]]["abcdefgh".index(case[0])])


# Pince ajustée entière (Echecs.ajuster_pince) : à +1,9, +2,0 et +2,1 mm en
# travers, pions chassés ou manqués (h7, g7, g2) ; à 1,5 mm près, tous pris
# (17 décembre 2026).
CENTRAGE_TRAVERS_M = 0.0015
# Cavalier : mors en travers de sa tête, perpendiculaires au museau ; le
# travers est le long du museau, où la tête est longue. À 3,5 mm près, g1,
# b8, g8 et b1 pris du premier coup (16 décembre) ; à 1,5 mm, deux et trois
# essais pour b8 et g8 en partie (mesure à ±1 mm, 17 décembre 2026).
CENTRAGE_TRAVERS_PIECE_M = {"N": 0.0035}
CENTRAGE_LONG_M = 0.005
PART_PINCE_MIN = 0.3      # part des capuchons attendus (non cachés) vus de leur couleur : 0,46 à 0,74 bien ajustée
# Au-delà, la pièce a sans doute été heurtée (fou posé à 10 mm de c8, dame
# voisine renversée, 16 déc. 2026) : écart pas appris.
POSE_APPRISE_MAX_M = 0.008
RELAIS_MAX = 2     # relais au plus pour amener une pièce
# Carte du bras : 1° d'inclinaison d'écart compte comme 1 mm de distance
# (20° : une demi-case ; une mesure à la même inclinaison une case plus loin
# pèse autant qu'une sur place à 30° d'écart).
CARTE_M_PAR_DEGRE = 0.001
POSES_VUES = []    # [{case, ecart_mm, ...}] : poses mesurées à la caméra
VISEES_MAX = 3              # corrections visuelles au-dessus de la pièce
ECART_VISEE_M = 0.002
# Décalage des poses, appris : après chaque pose, la caméra voit où la pièce
# est vraiment arrivée ; l'écart à la cible corrige les poses suivantes. La
# pièce pend dans les mors et les poses se dispersent de ±8 mm (2 décembre
# 2026) : moyenne lente. Il ne sert pas aux prises (appliqué aux prises, il
# les faisait rater). Il dépend du type de pièce, pas de la case : pions
# (tenus sous la tête, ils pendent) -6, +7 mm ; tour, cavalier, fou, dame,
# roi -3, -1 mm (rang 8 repris une à une). Appris par type, gardé dans
# partie.json.
# Prise ratée : la pièce, chassée par les capuchons bombés, part de travers
# à l'axe des mors, du côté opposé à la pince. On vise alors d'autant plus
# de ce côté-là pour toutes les prises suivantes (décalage propre aux prises,
# en plus de celui appris aux poses).

# Cimetière : seuls ces points hors du damier sont atteignables (calcul du
# 2 décembre 2026 : au-delà des colonnes H et A, vers x = 0,28-0,32 m ; la
# rotation de la base, bornée par la multiprise et les câbles, interdit le
# reste).
# Espacés de 3,5 cm (socles de 2,5 à 3 cm) ; plus loin du damier, rien ne passe.
# Près de la base, de part et d'autre du damier : la pince y pose à la
# verticale (85-90°) ; plus loin (x = 0,26-0,33), seulement à 50-70°, et
# toute la prise se faisait penchée, imprécise (e4, 3 décembre 2026).
CIMETIERE_CANDIDATS = [(0.14, -0.22), (0.18, -0.21), (0.18, 0.20),
                       (0.215, 0.20), (0.215, -0.21), (0.25, -0.21),
                       (0.25, 0.20)]
RAYON_CIMETIERE_M = 0.02

# Détection du coup adverse.
PERIODE_S = 0.25
# Main au-dessus du damier : la case qui change le plus d'une image à l'autre
# dépasse AGITATION (bruit mesuré entre deux images fixes : 1,9 au plus ; une
# pièce déplacée : 17 à 26 sur ses cases, 2 décembre 2026).
AGITATION = 8.0
CALME_S = 1.5                 # image stable aussi longtemps : main partie
# Coup vu au dessin des pièces (Partie.coup_dessine) : c2c4 l'emportait de
# 1800 px sur « aucun coup » et 1500 sur le second (4 décembre 2026).
GAIN_DESSIN_PX = 500
AVANCE_DESSIN_PX = 500
DESSIN_PERIODE_S = 2.0
DOUTE_MAX = 3            # même coup vu de justesse autant de fois : on demande
HAUTEUR_COLONNE_M = 0.04      # zone d'image d'une case : sa base et au-dessus

TEMPS_MOTEUR_S = 1.0
# Vitesse des articulations en partie (60 jusqu'au 17 décembre 2026 : plus
# vite pour la démonstration).
VITESSE_PARTIE_DEG_S = 90.0
RAFRAICHIR_RAYON_M = 0.09
# Coup adverse : un pixel a changé entre la photo d'avant et celle d'après
# si l'écart L+a+b (lissé) dépasse ceci (bruit d'une image fixe à l'autre :
# moins de 10 ; une pièce ôtée : 50 et plus).
CHANGEMENT_PIXEL = 30   # Partie.rafraichir : voisines du départ et de l'arrivée
COUPS_CANDIDATS = 8


def taper(invite: str = "") -> str:
    """Lecture clavier bloquante."""
    if invite:
        print(invite, end="", flush=True)
    texte = sys.stdin.readline().strip()
    # « q » arrête partout : à « mets la pièce à la main, puis Entrée », il
    # valait Entrée, et le bras a joué sur une case encore occupée (c3,
    # 2 décembre 2026).
    if texte.lower() in ("q", "quit", "stop"):
        raise KeyboardInterrupt
    return texte


def ligne_disponible() -> str | None:
    """Une ligne tapée, sans attendre ; None s'il n'y en a pas."""
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip()
    return None


class Partie:
    def __init__(self, app: Application, jeu: Echecs):
        self.app = app
        self.jeu = jeu
        self.plateau = jeu.plateau
        calage = calage_enregistre()
        if calage is None:
            sys.exit("Pas de calage du damier : python -m apps.echecs --caler, "
                     "damier vide")
        self.plateau.caler(calage)
        self.donnees = self._charger()
        self.hauteurs = dict(HAUTEURS_DEFAUT)
        # Carte d'erreur du bras (carte_bras.json, mesurée pion posé sur
        # chaque case) : où la pince arrive vraiment quand on vise une case.
        self.carte = {}
        self.apprendre_carte_bras = True
        if FICHIER_CARTE.exists():
            cases = json.loads(FICHIER_CARTE.read_text(encoding="utf-8"))["cases"]
            self.carte = {c: np.array(v, dtype=float) for c, v in cases.items()}
        self.carte_pose = {}
        self.en_route = {}
        if FICHIER_CARTE_POSE.exists():
            cases = json.loads(FICHIER_CARTE_POSE.read_text(
                encoding="utf-8"))["cases"]
            self.carte_pose = {c: np.array(v, dtype=float)
                               for c, v in cases.items()}
        self.cimetiere = [tuple(p) for p in
                          self.donnees.get("cimetiere", CIMETIERE_CANDIDATS)]
        self.occupes = 0
        self.au_cimetiere = []        # (x, y, sommet) des pièces prises
        # Cases où le bras a posé une pièce : là où il l'a posée (x, y).
        self.places = {}
        # Pièces vues nettement ailleurs que prévu (poussées) : là où la
        # caméra les voit, pour les collisions.
        self.vues = {}
        # Dernière image regardée, et ses masques de couleur (calculés au
        # besoin) : pour retrouver une pièce que les taches ne séparent pas.
        self._image = None
        self._masques_image = None
        self._bras_image = None
        cam = self.jeu._camera_xy()
        self.museaux = {}
        for c in CAVALIERS_DEPART:
            v = cam - self.plateau.case(c)
            self.museaux[c] = float(np.arctan2(v[1], v[0]))
        self.manip = Manipulateur(app, ROULIS_PRISE_RAD)
        self.q_repos = np.array(degres_vers_angles(pose_repos()))
        self.board = chess.Board()
        self.temps = TEMPS_MOTEUR_S
        self.couleur_bras = chess.BLACK   # les noirs, rangées 7-8, près de la base
        self.masques = None
        # La zone permise : le damier, plus le cimetière.
        app.zone = lambda x, y: self.plateau.contient(x, y) or any(
            np.hypot(x - cx, y - cy) < RAYON_CIMETIERE_M
            for cx, cy in self.cimetiere)

    # ------------------------------------------------------------------
    # Données de calibrage
    # ------------------------------------------------------------------
    @staticmethod
    def _charger() -> dict:
        try:
            return json.loads(FICHIER.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def _enregistrer(self) -> None:
        self.donnees.pop("angles", None)       # ancien calcul, périmé
        self.donnees.pop("hauteurs", None)
        # Anciens décalages appris (remplacés par carte_bras.json).
        self.donnees.pop("decalage_pose", None)
        self.donnees.pop("decalage_prise_rangees", None)
        self.donnees.update(cimetiere=self.cimetiere,
                            date=time.strftime("%Y-%m-%d %H:%M:%S"))
        FICHIER.write_text(json.dumps(self.donnees, indent=1) + "\n",
                           encoding="utf-8")

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------
    def repos(self, occupation: dict = None) -> None:
        """Le repos (pose_repos.json) : bras en triangle, pince vers le bas,
        au-dessus de la base."""
        # Pince encore entre des pièces (pièce reposée sur place) : ses
        # voisines ne sont pas des obstacles pour en sortir (b8, 6 décembre
        # 2026 : « aucun passage sûr », puis repos refusé).
        from cinematique.ik_exacte import outil
        ici = outil(self.manip.consigne_voulue(), self.manip.pince.verte)[0]
        obstacles = self.obstacles_geste(occupation, (), ici, ici)
        if not self.manip.aller(self.q_repos, obstacles,
                                correction_fin=np.zeros(4)):
            # Aucun trajet sûr calculé : rejoindre le repos par la boucle.
            from materiel.approche import aller_au_repos_asservi
            aller_au_repos_asservi(self.app.asser)
        self.manip.attendre_immobile()

    def photo(self):
        """Moyenne de trois images : moins de bruit pour comparer."""
        images = [self.app.vision.image_apres(time.monotonic())
                  for _ in range(3)]
        images = [i for i in images if i is not None]
        return np.mean(images, axis=0).astype(np.uint8)

    def _masques(self, forme) -> dict:
        """Pour chaque case, la zone d'image où ce qui s'y tient se voit : sa
        base et la colonne au-dessus, jusqu'à HAUTEUR_COLONNE_M."""
        import cv2
        if self.masques is not None:
            return self.masques
        self.masques = {}
        for nom in chess.SQUARE_NAMES:
            coins = self.plateau.sommets(nom)
            centre = np.mean(coins, axis=0)
            coins = [centre + 0.8 * (c - centre) for c in coins]
            pixels = [point_vers_pixel(*c, z, self.app.modele)
                      for z in (0.002, HAUTEUR_COLONNE_M) for c in coins]
            masque = np.zeros(forme[:2], np.uint8)
            cv2.fillConvexPoly(masque, cv2.convexHull(
                np.array(pixels, np.int32)), 1)
            self.masques[nom] = masque.astype(bool)
        return self.masques

    def changements(self, avant, apres) -> dict:
        """Écart moyen avant/après, par case (niveaux de gris, 0 à 255)."""
        import cv2
        a = cv2.GaussianBlur(cv2.cvtColor(avant, cv2.COLOR_BGR2LAB), (5, 5), 0)
        b = cv2.GaussianBlur(cv2.cvtColor(apres, cv2.COLOR_BGR2LAB), (5, 5), 0)
        ecart = np.abs(a.astype(int) - b.astype(int)).sum(axis=2)
        return {nom: float(ecart[m].mean())
                for nom, m in self._masques(avant.shape).items()}

    # ------------------------------------------------------------------
    # Coup adverse
    # ------------------------------------------------------------------
    @staticmethod
    def cases_du_coup(board, coup) -> list:
        """Les cases qu'un coup modifie (roque : roi et tour ; en passant : le
        pion pris)."""
        cases = [coup.from_square, coup.to_square]
        if board.is_castling(coup):
            rang = chess.square_rank(coup.from_square)
            if chess.square_file(coup.to_square) == 6:
                cases += [chess.square(7, rang), chess.square(5, rang)]
            else:
                cases += [chess.square(0, rang), chess.square(3, rang)]
        elif board.is_en_passant(coup):
            cases.append(chess.square(chess.square_file(coup.to_square),
                                      chess.square_rank(coup.from_square)))
        return [chess.square_name(c) for c in cases]

    def pieces_dessin(self, board) -> list:
        """[(x, y, hauteur, blanche ?)] des pièces de `board`, pour
        Echecs.dessin : à leur meilleure place connue."""
        pieces = []
        for sq, p in board.piece_map().items():
            nom = chess.square_name(sq)
            xy = self.position(nom) if self.board.piece_at(sq) == p \
                else self.plateau.case(nom)
            pieces.append((float(xy[0]), float(xy[1]),
                           self.hauteurs[p.symbol().upper()],
                           p.color == chess.WHITE))
        return pieces

    def coup_dessine(self, image, avant=None):
        """(coup, gain, avance) : le coup légal dont le dessin des pièces
        s'accorde le mieux à l'image ; gain sur « aucun coup », avance sur le
        second (pixels). Voit les pièces même à demi cachées.

        Avec `avant` (photo d'avant le coup, bras au même endroit), s'y
        ajoute le nombre de pixels que le coup doit changer (dessin d'avant
        contre dessin d'après) et qui ont changé sur la photo.
        Vue en enfilade, la rangée 1 superpose f1, g1 et h1 : roi en g1 et
        tour en f1 (petit roque) se dessinent presque comme roi en f1 et
        tour en h1 (74 px d'écart, 17 décembre 2026) ; mais h1 a changé
        pour le roque, pas pour Rf1."""
        import cv2
        vues = self.jeu.etiquettes(image)
        try:
            bras = self.jeu.masque_bras(self.manip.consigne_voulue(),
                                        image.shape, self.manip.pince)
        except Exception:       # pas de bras (simulation, relecture)
            bras = None
        change = d0 = None
        if avant is not None:
            lab = lambda im: cv2.GaussianBlur(
                cv2.cvtColor(im, cv2.COLOR_BGR2LAB), (5, 5), 0).astype(int)
            ecart = np.abs(lab(avant) - lab(image)).sum(axis=2)
            change = cv2.morphologyEx(
                (ecart > CHANGEMENT_PIXEL).astype(np.uint8), cv2.MORPH_OPEN,
                np.ones((3, 3), np.uint8)) > 0
            d0 = self.jeu.dessin(self.pieces_dessin(self.board), image.shape)
            if bras is not None:
                change &= bras == 0

        def note(b):
            d = self.jeu.dessin(self.pieces_dessin(b), image.shape)
            n = self.jeu.accord(d, vues, bras)
            if change is not None:
                prevu = d != d0
                if bras is not None:
                    prevu &= bras == 0
                # Récompense seule : une pièce crème ôtée d'une case claire
                # change peu l'image (f1c4 : sous le seuil) ; un « prévu mais
                # pas vu » n'est pas une preuve contre le coup.
                n += int((prevu & change).sum())
            return n
        sans = note(self.board)
        notes = []
        for coup in self.board.legal_moves:
            if coup.promotion not in (None, chess.QUEEN):
                continue
            b = self.board.copy(stack=False)
            b.push(coup)
            notes.append((note(b), coup))
        if not notes:
            return None, 0, 0
        notes.sort(key=lambda n: n[0], reverse=True)
        second = notes[1][0] if len(notes) > 1 else sans
        return notes[0][1], notes[0][0] - sans, notes[0][0] - second

    def coup_vu_dessin(self, image, avant=None):
        """(coup, état) vu par le dessin : « net » (gain et avance francs),
        « incertain » (quelque chose a changé, mais deux coups se
        ressemblent), « rien » (aucun coup ne fait mieux que la position
        actuelle) ; coup None si la vision a échoué."""
        try:
            coup, gain, avance = self.coup_dessine(image, avant)
        except Exception as erreur:            # la vision ne doit rien casser
            print(f"  dessin non comparé ({erreur})")
            return None, "rien"
        if coup is None or gain < GAIN_DESSIN_PX:
            return coup, "rien"
        if avance < AVANCE_DESSIN_PX:
            print(f"  vu de justesse : {self.board.san(coup)} ({coup.uci()}), "
                  f"+{gain} px sur aucun coup, +{avance} sur le second")
            return coup, "incertain"
        print(f"  vu : {self.board.san(coup)} ({coup.uci()}), "
              f"+{gain} px sur aucun coup, +{avance} sur le second")
        return coup, "net"

    def attendre_coup(self, reference=None):
        """Le coup joué par l'adversaire, vu par la caméra ou tapé. Le
        mouvement d'une image à l'autre (changements) ne sert qu'à savoir
        quand la main est partie ; le coup, lui, se lit au dessin des
        pièces (coup_vu_dessin), la même détection que pour les prises."""
        print(f"\n  À toi ({'blancs' if self.board.turn == chess.WHITE else 'noirs'}). Joue ton coup ; ou tape-le (ex. e2e4).")
        precedente = self.photo()
        avant = reference if reference is not None else precedente
        agite, calme_depuis = False, None
        dessinee = time.monotonic()
        douteux, n_douteux = None, 0
        while True:
            texte = ligne_disponible()
            if texte is not None:
                coup = self._coup_tape(texte)
                if coup is not None:
                    return coup
            time.sleep(PERIODE_S)
            image = self.app.vision.image_apres(time.monotonic())
            if image is None:
                continue
            mouvement = max(self.changements(precedente, image).values())
            precedente = image
            if mouvement > AGITATION:
                agite, calme_depuis = True, None
                continue
            if not agite:
                # Main pas vue (e2e4 et c2c4 jamais lus, 4 décembre 2026) :
                # le dessin des pièces est comparé à l'image de temps en temps.
                if time.monotonic() - dessinee > DESSIN_PERIODE_S:
                    dessinee = time.monotonic()
                    coup, etat = self.coup_vu_dessin(self.photo(), avant)
                    if etat == "net":
                        return coup
                    # Le même coup vu de justesse, encore et encore : rien
                    # ne bougera plus, on demande (roque attendu sans fin,
                    # 17 décembre 2026).
                    if etat == "incertain" and coup == douteux:
                        n_douteux += 1
                    else:
                        douteux, n_douteux = (coup, 1) if etat == "incertain" \
                            else (None, 0)
                    if n_douteux >= DOUTE_MAX:
                        print(f"  coup incertain (meilleur : {coup.uci()}). "
                              "Tape-le, ou Entrée pour l'accepter :")
                        texte = taper()
                        if texte == "":
                            return coup
                        coup = self._coup_tape(texte)
                        if coup is not None:
                            return coup
                        douteux, n_douteux = None, 0
                continue
            calme_depuis = calme_depuis or time.monotonic()
            if time.monotonic() - calme_depuis < CALME_S:
                continue
            # Main partie, image stable : la position dessinée après chaque
            # coup légal, comparée aux couleurs vues (une seule détection,
            # celle des prises : vision.couleurs et Echecs.contour_piece).
            agite = False
            coup, etat = self.coup_vu_dessin(self.photo(), avant)
            if etat == "net":
                return coup
            if etat == "rien":
                continue               # main passée sans jouer
            print(f"  coup incertain (meilleur : {coup.uci()}). Tape-le, ou "
                  "Entrée pour l'accepter :")
            texte = taper()
            if texte == "":
                return coup
            coup = self._coup_tape(texte)
            if coup is not None:
                return coup

    def _coup_tape(self, texte: str):
        if texte.lower() in ("q", "quit", "stop"):
            raise KeyboardInterrupt
        try:
            coup = self.board.parse_uci(texte.lower())
        except ValueError:
            try:
                coup = self.board.parse_san(texte)
            except ValueError:
                print(f"  « {texte} » n'est pas un coup légal ici")
                return None
        return coup

    # ------------------------------------------------------------------
    # Coups du bras
    # ------------------------------------------------------------------
    def etapes(self, coup) -> list:
        """Les déplacements d'un coup du bras : [(départ, arrivée, type)],
        arrivée « cimetière » pour une pièce prise."""
        b = self.board
        etapes = []
        pris = None
        if b.is_en_passant(coup):
            pris = chess.square(chess.square_file(coup.to_square),
                                chess.square_rank(coup.from_square))
        elif b.piece_at(coup.to_square) is not None:
            pris = coup.to_square
        if pris is not None:
            etapes.append((chess.square_name(pris), "cimetière",
                           b.piece_at(pris).symbol().upper()))
        type_piece = b.piece_at(coup.from_square).symbol().upper()
        etapes.append((chess.square_name(coup.from_square),
                       chess.square_name(coup.to_square), type_piece))
        if b.is_castling(coup):
            rang = chess.square_rank(coup.from_square)
            de, vers = ((7, 5) if chess.square_file(coup.to_square) == 6
                        else (0, 3))
            etapes.append((chess.square_name(chess.square(de, rang)),
                           chess.square_name(chess.square(vers, rang)), "R"))
        return etapes

    def occupation(self) -> dict:
        """{case: type de pièce} de la position actuelle."""
        return {chess.square_name(c): p.symbol().upper()
                for c, p in self.board.piece_map().items()}

    def obstacles(self, occupation: dict = None, sauf=()) -> list:
        """[x, y, sommet] des pièces, pour les collisions : sur le damier
        (sauf les cases `sauf`), et au cimetière."""
        occupation = self.occupation() if occupation is None else occupation
        obs = [(*self.position(c), self.hauteurs[t])
               for c, t in occupation.items() if c not in sauf]
        obs += [(x, y, h - Z_PLATEAU_M) for x, y, h in self.au_cimetiere]
        return obs

    def obstacles_geste(self, occupation, sauf, xy_de, xy_vers,
                        inclinaison: float = 90.0) -> list:
        """Obstacles d'un geste de `xy_de` à `xy_vers` (visées : repère des
        consignes du bras), [x, y, sommet, voisine] : les voisines des deux bouts (VOISINES_M) marquées 1 ; les
        doigts descendent entre elles (rangée pleine, 4 décembre 2026), mais
        le corps de la pince, le bras et la pièce tenue les évitent
        (Manipulateur.collision)."""
        a, b = np.asarray(xy_de)[:2], np.asarray(xy_vers)[:2]
        # Dans le repère des consignes, comme xy_de et xy_vers : tout le bras
        # est décalé de l'erreur de sa posture, celle du bout du geste le
        # plus proche (pas celle de la case de chaque voisine, mesurée avec
        # un autre geste : a1 à 30°, 12,7 mm ; a2 à 50°, 7,6 mm).
        ea = self.erreur_bras(a, inclinaison)
        eb = self.erreur_bras(b, inclinaison)
        geste = []
        for x, y, h in self.obstacles(occupation, sauf=sauf):
            r = np.array([x, y])
            p = r - (ea if np.linalg.norm(r - a) <= np.linalg.norm(r - b)
                     else eb)
            voisine = min(np.linalg.norm(p - a), np.linalg.norm(p - b)) \
                <= VOISINES_M
            geste.append((p[0], p[1], h, float(voisine)))
        return geste

    def hauteur_passage(self, occupation, de, xy_de, xy_vers) -> float:
        """Hauteur de la plus haute pièce sur le passage de `xy_de` à
        `xy_vers` (à moins d'une demi-case du segment, départ exclu ; arrivée
        comprise quand c'est une prise) : la pièce tenue passe au-dessus."""
        a, b = np.asarray(xy_de)[:2], np.asarray(xy_vers)[:2]
        ab = b - a
        longueur = max(float(ab @ ab), 1e-12)
        cote = np.linalg.norm(self.plateau.case("b1") - self.plateau.case("a1"))
        haut = 0.0
        for x, y, h in self.obstacles(occupation, sauf=(de,)):
            p = np.array([x, y])
            t = float(np.clip((p - a) @ ab / longueur, 0.0, 1.0))
            if np.linalg.norm(p - (a + t * ab)) < 0.5 * cote + RAYON_PASSAGE_M:
                haut = max(haut, h)
        return haut

    def attendue(self, case: str) -> np.ndarray:
        """Où l'on croit la pièce de `case` : là où le bras l'a posée, sinon
        au centre de la case."""
        return np.asarray(self.places.get(case, self.plateau.case(case)),
                          dtype=float)

    def position(self, case: str) -> np.ndarray:
        """Meilleure position connue de la pièce de `case` (collisions)."""
        return np.asarray(self.vues[case], dtype=float) if case in self.vues \
            else self.attendue(case)

    def observer(self, image) -> list:
        """Pièces vues sur `image`, gardée pour pied_vu."""
        self._image = image
        self._masques_image = None
        self._bras_image = None
        if image is not None:
            try:
                self._bras_image = self.jeu.masque_bras(
                    self.manip.consigne_voulue(), image.shape, self.manip.pince)
            except Exception:       # pas de bras (simulation, relecture)
                self._bras_image = None
        return []      # les pièces se lisent à la demande : pied_vu

    def pied_vu(self, case: str, pieces, occupation,
                piece=None) -> np.ndarray:
        """Position (x, y) de la pièce de `case` vue sur la dernière photo, ou
        None : sa silhouette ajustée à son masque couleur autour de là où on
        l'attend (Echecs.ajuster_piece). Refusée si elle est à plus de
        ECART_VU_MAX_M de là, plus près d'une autre pièce attendue, ou si sa
        partie visible n'a pas sa couleur. `piece` : celle qu'on y cherche,
        si ce n'est pas celle de la partie (pièce que le bras vient d'y
        poser)."""
        if piece is None:
            piece = self.board.piece_at(chess.parse_square(case)) \
                or self.en_route.get(case)
        if piece is None or self._image is None:
            return None
        if self._masques_image is None:
            self._masques_image = self.jeu.masques(self._image)
        couleur = "blanche" if piece.color == chess.WHITE else "noire"
        masque = self._masques_image[couleur]
        hauteur = self.hauteurs[piece.symbol().upper()]
        attendu = self.attendue(case)
        autres = [(self.attendue(c), self.hauteurs[t])
                  for c, t in (occupation or {}).items() if c != case]
        vu = self.jeu.ajuster_piece(masque, attendu, hauteur, autres,
                                    self._bras_image)
        d = np.linalg.norm(vu - attendu)
        if d > ECART_VU_MAX_M or any(np.linalg.norm(vu - a) < d
                                     for a, _ in autres):
            return None
        if self.jeu.part_visible(masque, vu, hauteur, autres,
                                 self._bras_image) < PART_VISIBLE_MIN:
            return None
        return vu
    def rafraichir(self, pieces, occupation, autour=None) -> None:
        """Positions vues des pièces poussées loin de leur place (pour les
        collisions). `autour` [(x, y)] : seules les pièces à moins de
        RAFRAICHIR_RAYON_M de ces points sont relues (les seules qui gênent
        prise et pose ; le transport passe au-dessus des autres) ; les
        autres gardent leur position vue d'avant. Relire les 32 prenait
        3,5 s avant chaque coup (17 décembre 2026)."""
        anciennes = self.vues
        self.vues = {}
        for case in occupation:
            if autour is not None and min(
                    (np.linalg.norm(self.attendue(case) - np.asarray(a))
                     for a in autour), default=1.0) > RAFRAICHIR_RAYON_M:
                if case in anciennes:
                    self.vues[case] = anciennes[case]
                continue
            vu = self.pied_vu(case, pieces, occupation)
            if vu is not None and np.linalg.norm(
                    vu - self.attendue(case)) > ECART_FRANC_M:
                self.vues[case] = tuple(vu)

    def visee_prise(self, xy, inclinaison: float = 90.0) -> np.ndarray:
        """Où viser pour prendre une pièce en `xy`, pince à `inclinaison` :
        corrigé de l'erreur du bras."""
        xy = np.asarray(xy, dtype=float)
        return xy - self.erreur_bras(xy, inclinaison)

    def visee_pose(self, xy, plateau: bool = True,
                   inclinaison: float = 90.0) -> np.ndarray:
        """Où viser pour poser une pièce en `xy` : corrigé de l'erreur du
        bras, et sur le damier de l'erreur restante à la pose."""
        xy = np.asarray(xy, dtype=float)
        return xy - self.erreur_bras(xy, inclinaison) \
            - (self.erreur_pose(xy) if plateau else 0.0)

    def erreur_pose(self, xy) -> np.ndarray:
        """Erreur restante à la pose en `xy` (carte_pose.json), interpolée
        comme erreur_bras."""
        return self._interpoler(self.carte_pose, xy)

    def erreur_bras(self, xy, inclinaison: float = 90.0) -> np.ndarray:
        """Erreur du bras (là où la pince arrive moins là où elle vise) pour
        un geste en `xy`, pince à `inclinaison` : interpolée sur les mesures
        de carte_bras.json, proches en position ET en inclinaison. Elle
        dépend de la posture : a3 prise à 30° (relais pour a1) n'a pas
        l'erreur de ses voisines prises à 50-90° (7,5 mm de travers,
        16 décembre 2026)."""
        return self._interpoler(self.carte, xy, inclinaison)

    @staticmethod
    def _cle(cle: str):
        """(case, inclinaison) d'une clé de carte : « a3@30 », ou « e8 »
        (mesure ancienne : l'inclinaison de sa zone)."""
        case, _, incl = cle.partition("@")
        return case, float(incl) if incl else inclinaison_zone(case)

    def _interpoler(self, carte, xy, inclinaison: float = 90.0) -> np.ndarray:
        """Moyenne des mesures de `carte`, pondérée par l'inverse du carré
        de la distance, où 1° d'inclinaison compte pour CARTE_M_PAR_DEGRE."""
        if not carte:
            return np.zeros(2)
        xy = np.asarray(xy, dtype=float)
        poids, somme = 0.0, np.zeros(2)
        for cle, v in carte.items():
            case, incl = self._cle(cle)
            d2 = float(np.sum((self.plateau.case(case) - xy) ** 2)) \
                + (CARTE_M_PAR_DEGRE * (incl - inclinaison)) ** 2
            w = 1.0 / max(d2, 0.005 ** 2)
            poids += w
            somme += w * v
        return somme / poids

    def apprendre_pose(self, case, xy_vers, ecart) -> None:
        """Pièce posée en `case`, vue à `ecart` (x, y) de là où on la voulait :
        l'erreur restante à la pose y est celle qu'on prêtait plus cet écart
        (moyennée avec la mesure déjà faite ici), enregistrée."""
        if not self.apprendre_carte_bras:
            return
        mesure = self.erreur_pose(xy_vers) + np.asarray(ecart, dtype=float)
        self.carte_pose[case] = mesure if case not in self.carte_pose \
            else (self.carte_pose[case] + mesure) / 2
        FICHIER_CARTE_POSE.write_text(json.dumps(dict(
            date=time.strftime("%Y-%m-%d %H:%M:%S"),
            note="erreur restante à la pose par case (m) : pièce posée vue "
                 "à la caméra, moins l'erreur du bras (carte_bras.json)",
            cases={c: [round(float(v[0]), 5), round(float(v[1]), 5)]
                   for c, v in sorted(self.carte_pose.items())}), indent=1),
            encoding="utf-8")

    def apprendre_carte(self, case, xy_vu, ecart,
                        inclinaison: float = 90.0) -> None:
        """Photo d'avant fermeture en `case` : la pièce était à `ecart` (x, y)
        du point visé entre les mors. L'erreur du bras ici est donc celle
        qu'on lui prêtait moins cet écart ; moyennée avec la mesure déjà
        faite en cette case (le bras tremble), enregistrée : la prise
        suivante y vise juste."""
        if not self.apprendre_carte_bras:
            return
        mesure = self.erreur_bras(xy_vu, inclinaison) \
            - np.asarray(ecart, dtype=float)
        cle = case if inclinaison == inclinaison_zone(case) \
            else f"{case}@{inclinaison:.0f}"
        self.carte[cle] = mesure if cle not in self.carte \
            else (self.carte[cle] + mesure) / 2
        print(f"  carte : erreur du bras en {cle} "
              f"{self.carte[cle][0] * 1000:+.1f}, "
              f"{self.carte[cle][1] * 1000:+.1f} mm")
        FICHIER_CARTE.write_text(json.dumps(dict(
            date=time.strftime("%Y-%m-%d %H:%M:%S"),
            note="erreur du bras par case (m) : là où la pince arrive moins "
                 "là où elle vise, mesurée sur la photo d'avant fermeture "
                 "(pièce et capuchon rose vus) ; « case@inclinaison » si "
                 "la pince n'avait pas l'inclinaison de la zone",
            cases={c: [round(float(v[0]), 5), round(float(v[1]), 5)]
                   for c, v in sorted(self.carte.items())}), indent=1),
            encoding="utf-8")

    def localiser(self, case: str, pieces, part: float = None,
                  occupation=None) -> np.ndarray:
        """Où prendre la pièce de `case` (x, y) : là où on l'attend (centre
        de la case, ou point où le bras l'a posée), plus une part de l'écart
        que la caméra voit à son pied ; tout l'écart s'il est franc (pièce
        poussée)."""
        attendu = self.attendue(case)
        if part is None:
            part = PART_VUE_BRAS if case in self.places else PART_VUE_MAIN
        occupation = self.occupation() if occupation is None else occupation
        vu = self.pied_vu(case, pieces, occupation)
        if vu is None:
            print(f"  {case} : pièce pas vue à part, visée là où je l'attends")
            return attendu
        ecart = vu - attendu
        if np.linalg.norm(ecart) > ECART_FRANC_M:
            part = 1.0
        if np.linalg.norm(ecart) > 0.002:
            print(f"  {case} : pièce vue à {ecart[0] * 1000:+.0f}, "
                  f"{ecart[1] * 1000:+.0f} mm de sa place, visée à "
                  f"{part:.0%} de l'écart")
        return attendu + part * ecart

    @staticmethod
    def axe_pour(xy, inclinaison: float, axe: float) -> float:
        """L'axe des mors à viser pour cette inclinaison. Pince verticale :
        `axe` (parallèle aux rangées), tous les roulis gardent les mors à
        l'horizontale. Pince inclinée : seuls les mors perpendiculaires à la
        direction de la base sont horizontaux (roulis nul autour de la
        pince) ; parallèles aux rangées, ils penchaient (h1 : capuchons à
        24 mm l'un de l'autre en hauteur, a1 : 15 mm ; mors posés sur les
        pièces de la rangée 1, 16 décembre 2026). Des deux sens, le plus
        proche de `axe`."""
        if inclinaison >= 90.0:
            return axe
        perp = float(np.arctan2(xy[1], xy[0])) + np.pi / 2
        ecart = (perp - axe + np.pi / 2) % np.pi - np.pi / 2
        return axe + ecart

    def axe_voulu(self, case: str, xy, type_piece: str) -> float:
        """Direction voulue de l'axe des mors (rad) : parallèle aux rangées,
        pour toutes les pièces (3 décembre 2026). Pince verticale, mors le
        long de la rangée : aucun ne pointe vers la base."""
        v = self.plateau.case("h8") - self.plateau.case("a8")
        return float(np.arctan2(v[1], v[0]))

    def choisir_geste(self, xy_de, xy_vers, plateau, type_piece, occupation,
                      de, vers, q_depart, sommet=None, tourne=0.0,
                      sens_mors=None):
        """Le geste pour prendre la pièce en `xy_de` et la poser en
        `xy_vers` : la plus verticale des inclinaisons (la pièce tourne avec
        la pince : même inclinaison aux deux bouts), et pour elle le roulis
        dont l'axe des mors est le plus proche de l'axe voulu (tourné de
        `tourne`) ; postures, trajets et collisions vérifiés.
        {"inclinaison", "roulis", "ecart", "plan"} ; None si rien ne passe."""
        sommet = self.hauteurs[type_piece] if sommet is None else sommet
        reel_de, reel_vers = xy_de, xy_vers
        axe = self.axe_voulu(de, xy_de, type_piece) + tourne
        o = OUVERTURE_PRISE_DEG[type_piece]
        ot = OUVERTURE_TENUE_DEG[type_piece]
        # Inclinaison connue par zone (carte d'accessibilité) : la plus
        # verticale possible aux deux bouts, puis deux crans plus penchée.
        depart = min(inclinaison_zone(de), inclinaison_zone(vers))
        for incl in [i for i in INCLINAISONS_DEG if i <= depart][:3]:
            # Visées corrigées de l'erreur du bras à CETTE inclinaison.
            xy_de = self.visee_prise(reel_de, incl)
            xy_vers = self.visee_pose(reel_vers, plateau, incl)
            obs_de = self.obstacles_geste(occupation, (de,), xy_de, xy_vers,
                                          incl)
            obs_vers = self.obstacles_geste(occupation, (de, vers), xy_de,
                                            xy_vers, incl)
            # Les 3 meilleurs roulis seulement : au pas de 1°, essayer tous
            # les candidats de 13 inclinaisons bloquait la partie plusieurs
            # minutes (4 décembre 2026).
            for roulis, ecart in self.manip.roulis_candidats(
                    xy_de, sommet, type_piece, incl,
                    self.axe_pour(xy_de, incl, axe),
                    rose_vers=self.jeu._camera_xy(),
                    sens_mors=sens_mors)[:ROULIS_ESSAYES]:
                if type_piece == "N" and ecart > ECART_AXE_CAVALIER_MAX_DEG:
                    continue
                if not self.manip.inclinaisons(
                        xy_de, xy_vers, sommet, type_piece, obs_de, obs_vers,
                        plateau, (incl,), roulis):
                    continue
                plan = self.manip.planifier_prise(xy_de, sommet, type_piece,
                                                  incl, obs_de, q_depart,
                                                  roulis)
                if plan is None:
                    continue
                if self.manip.planifier_transport(
                        plan["prise"].q, xy_vers, sommet, type_piece, incl,
                        o, ot, obs_vers, plateau,
                        self.hauteur_passage(occupation, de, xy_de,
                                             xy_vers)) is None:
                    continue
                return dict(inclinaison=incl, roulis=roulis, ecart=ecart,
                            plan=plan, xy_de=xy_de, xy_vers=xy_vers)
        return None

    def _arrivee(self, arrivee: str, occupes: int):
        """((x, y), sur le damier ?) ; None si le cimetière est plein."""
        if arrivee == "cimetière":
            if occupes >= len(self.cimetiere):
                return None
            return np.array(self.cimetiere[occupes], dtype=float), False
        return self.plateau.case(arrivee), True

    def planifier_etape(self, depart, arrivee, type_piece, occupation,
                        occupes, xy_depart=None):
        """[(de, vers, xy_de, xy_vers, sur le damier, geste)] : la pièce de
        `depart` jusqu'à `arrivee`, en deux temps par une case libre si aucun
        geste ne convient aux deux bouts (la pièce tourne avec la pince :
        posée penchée, elle tomberait) ; None si impossible. Le geste est
        recalculé au moment de le faire, là où la caméra voit la pièce."""
        cible = self._arrivee(arrivee, occupes)
        if cible is None:
            return None
        xy_vers, plateau = cible
        xy_de = self.position(depart) if xy_depart is None else xy_depart
        # choisir_geste vérifie les gestes là où le bras visera vraiment
        # (cartes d'erreur comprises, comme _executer) : planifié sans elles,
        # f8 -> d6 passait ici puis n'avait plus de geste (16 déc. 2026).
        geste = self.choisir_geste(xy_de, xy_vers, plateau, type_piece,
                                   occupation, depart, arrivee, self.q_repos)
        if geste is not None:
            return [(depart, arrivee, xy_de, xy_vers, plateau, geste)]
        milieu = (xy_de + xy_vers) / 2
        libres = sorted((c for c in chess.SQUARE_NAMES
                         if c not in occupation and c != arrivee),
                        key=lambda c: np.linalg.norm(self.plateau.case(c)
                                                     - milieu))[:12]
        # Parmi les 12 plus proches, les plus dégagées d'abord : posé à
        # 1 cm près entre la dame et le roi (e8), le fou n'avait plus de
        # geste pour repartir (16 décembre 2026).
        libres.sort(key=lambda c: sum(
            1 for o in occupation if o != depart and chess.square_distance(
                chess.parse_square(o), chess.parse_square(c)) == 1))
        for relais in libres:
            xy_r = self.plateau.case(relais)
            un = self.choisir_geste(xy_de, xy_r, True, type_piece,
                                    occupation, depart, relais, self.q_repos)
            if un is None:
                continue
            apres = {c: t for c, t in occupation.items() if c != depart}
            apres[relais] = type_piece
            deux = self.choisir_geste(xy_r, xy_vers, plateau, type_piece,
                                      apres, relais, arrivee, self.q_repos)
            if deux is not None:
                return [(depart, relais, xy_de, xy_r, True, un),
                        (relais, arrivee, xy_r, xy_vers, plateau, deux)]
        return None

    def faisable(self, coup) -> bool:
        occupation = self.occupation()
        occupes = self.occupes
        with contextlib.redirect_stdout(io.StringIO()):
            for depart, arrivee, type_piece in self.etapes(coup):
                if self.planifier_etape(depart, arrivee, type_piece,
                                        occupation, occupes) is None:
                    return False
                occupation.pop(depart, None)
                if arrivee == "cimetière":
                    occupes += 1
                else:
                    occupation[arrivee] = type_piece
        return True

    def _executer(self, de, vers, xy_vers, plateau, type_piece, occupation,
                  pieces) -> str:
        """Une prise et une pose : la pièce localisée à la caméra, le geste
        choisi pour là où elle est ; nouvel essai après une photo si la prise
        rate. Rend « posee », « impossible », « ratee » ou « echec »."""
        sommet = self.hauteurs[type_piece]
        part = None
        abaisse = 0.0
        tourne = 0.0
        vides = 0
        # Côté vert / rose fixé par le premier geste, gardé pour toute la
        # saisie (visées, recentrages, nouveaux essais) : pas de bascule.
        sens = None
        for essai in range(ESSAIS_PRISE):
            # Consignes corrigées du décalage appris du bras.
            xy_vu = self.localiser(de, pieces, part, occupation)
            # Visées corrigées de l'erreur du bras à l'inclinaison du geste
            # (choisir_geste).
            geste = self.choisir_geste(
                xy_vu, xy_vers, plateau, type_piece, occupation, de, vers,
                self.manip.consigne_voulue(), sommet - abaisse, tourne, sens)
            if geste is None:
                print(f"  aucun geste ne prend la pièce en "
                      f"({xy_vu[0] * 1000:.0f}, {xy_vu[1] * 1000:.0f}) mm sans "
                      "toucher une voisine")
                return "impossible"
            plan, incl = geste["plan"], geste["inclinaison"]
            xy_de, xy_vers_bras = geste["xy_de"], geste["xy_vers"]
            if sens is None:
                sens = self.manip.sens_des_mors(plan["prise"].q,
                                                plan["ouverture"])
            print(f"  prise à {incl:.0f}°, axe des mors à {geste['ecart']:.0f}°"
                  f" du voulu")
            # Droit sur la pièce, sans s'arrêter pour corriger en l'air : sa
            # position est celle vue sur la photo de départ ; le contrôle du
            # segment se fait en bas, juste avant de fermer.
            xy_pion = np.asarray(xy_vu)
            if not self.manip.aller_en_haut(plan):
                return "echec"
            self.dernier_ecart = None
            resultat = self.manip.prendre(
                plan, deja_en_haut=True,
                verifier=lambda: self.verifier_centrage(de, occupation,
                                                        xy_pion))
            if self.dernier_ecart is not None:
                self.apprendre_carte(de, xy_vu, self.dernier_ecart, incl)
            if resultat["etat"] == "tenue":
                obs_vers = self.obstacles_geste(occupation, (de, vers),
                                                xy_de, xy_vers_bras, incl)
                passage = self.hauteur_passage(occupation, de, xy_de,
                                               xy_vers_bras)
                # Même hauteur effective qu'à la prise : la pièce, prise plus
                # bas, est tenue plus haut dans les mors.
                transport = self.manip.planifier_transport(
                    plan["prise"].q, xy_vers_bras, sommet - abaisse,
                    type_piece,
                    incl, plan["ouverture"], resultat["ouverture"], obs_vers,
                    plateau, passage)
                if transport is None:
                    # Tenue un peu autrement que prévu : la pose calculée
                    # pour la tenue prévue, qui passait au choix du geste.
                    transport = self.manip.planifier_transport(
                        plan["prise"].q, xy_vers_bras, sommet - abaisse,
                        type_piece, incl, plan["ouverture"],
                        OUVERTURE_TENUE_DEG[type_piece], obs_vers, plateau,
                        passage)
                if transport is None:
                    print("  pose impossible avec cette prise : je la repose")
                    self.bras_lache_sur_place(plan, resultat)
                    return "impossible"
                etat = self.manip.transporter_et_poser(
                    transport, resultat["ouverture"], obs_vers)
                if etat == "posee":
                    self._suivre_pose(de, vers, plateau, xy_vers, plan,
                                      transport, type_piece, occupation,
                                      np.asarray(xy_vers) - xy_vers_bras)
                return etat
            if resultat["etat"] == "echec":
                return "echec"
            # Mors posé sur la tête : la pièce n'est pas où on la croyait.
            # Refermé sur rien : prise trop haute (la tête a glissé sous un
            # mors), ou cavalier tourné autrement qu'on le croyait ; pièce
            # peut-être poussée. On s'écarte, on regarde, on recommence : plus
            # bas après un premier « vide », mors tournés de 90° après un
            # second (cavalier).
            if essai + 1 == ESSAIS_PRISE or resultat["etat"] != "pas_centre":
                break
            if resultat["etat"] == "vide":
                vides += 1
                if vides == 2 and type_piece == "N":
                    tourne += np.pi / 2
                else:
                    abaisse += ABAISSEMENT_APRES_VIDE_M
            if resultat["etat"] == "pas_centre":
                print("  pas fermé (pièce pas centrée) : nouvelle photo, "
                      "nouvelle visée")
            print(f"  nouvel essai ({essai + 2}/{ESSAIS_PRISE}) sur place"
                  + (f", {abaisse * 1000:.0f} mm plus bas" if abaisse else "")
                  + (", mors tournés de 90°" if tourne else ""))
            # Pas de retour au repos : la pince, rouverte, attend juste
            # au-dessus de la pièce (manip.prendre l'y a remontée) ; la
            # caméra la retrouve à son pied, que la pince ne cache pas, et le
            # geste suivant part d'ici : décaler, redescendre, refermer.
            self.manip.attendre_immobile()
            pieces = self.observer(self.photo())
            if self.pied_vu(de, pieces, occupation) is None:
                # La pince, juste au-dessus, la cache (pince blanche sur pièce
                # blanche : une seule tache, e4 le 3 décembre 2026) : on
                # s'écarte au repos pour la photo.
                print("  pièce cachée par la pince : photo depuis le repos")
                self.repos(occupation)
                pieces = self.observer(self.photo())
            self.rafraichir(pieces, occupation)
            part = 1.0     # prise ratée : la pièce n'est pas où on croyait
        return "ratee"

    def segment_vu(self, image, quoi="centrage"):
        """Segment vert-rose vu sur `image`, pince immobile : (vert, rose, z,
        mesure), xy à la hauteur z des capuchons ; None si la pince se voit
        mal. Les capuchons sont à leur place dans le modèle de la pince,
        décalée de là où l'image la montre."""
        from vision.etalonnage_3d import point_vers_pixel
        m = self.app.modele
        M = self.manip
        q = M.attendre_immobile()
        ouverture = M.bras.degres_servo((6,))[6] - PINCE_FERMEE
        T = reperes(q)[-1]
        calc = {"pastille": T[:3, :3] @ M.pince.verte + T[:3, 3],
                "rose": T[:3, :3] @ M.pince.bout_mobile(ouverture) + T[:3, 3]}
        z = (calc["pastille"][2] + calc["rose"][2]) / 2
        # Toute la pince ajustée à l'image (doigts blancs et capuchons) :
        # un capuchon caché par une pièce garde sa place, tenue par les
        # doigts et l'autre capuchon (Echecs.ajuster_pince).
        decalage, self.part_pince = self.jeu.ajuster_pince(image, q, ouverture,
                                                           M.pince)
        self._pince_lue = dict(q=np.asarray(q).tolist(), ouverture=ouverture,
                               decalage_mm=np.round(decalage * 1000, 2).tolist(),
                               part=round(self.part_pince, 3))
        if self.part_pince < PART_PINCE_MIN:
            print(f"  {quoi} : pince mal vue ({self.part_pince * 100:.0f} %)")
            u0, v0 = point_vers_pixel(calc["rose"][0], calc["rose"][1], z, m)
            self._photo_echec(image, u0, v0, quoi)
            return None
        return (calc["pastille"][:2] + decalage, calc["rose"][:2] + decalage,
                z, "pince")

    def _photo_echec(self, image, u0, v0, quoi) -> None:
        """Pour l'analyse : la zone où le capuchon était attendu, quand il
        n'est pas trouvé (croix rouge : là où on le cherchait)."""
        if DOSSIER_CENTRAGE is None:
            return
        import cv2
        self.n_centrage = getattr(self, "n_centrage", 0) + 1
        dessin = image.copy()
        cv2.drawMarker(dessin, (int(u0), int(v0)), (0, 0, 255),
                       cv2.MARKER_CROSS, 14, 1)
        x0, y0 = max(int(u0) - 90, 0), max(int(v0) - 90, 0)
        nom = quoi.replace(" ", "_")
        cv2.imwrite(f"{DOSSIER_CENTRAGE}/brute_{self.n_centrage:02d}.png", image)
        if getattr(self, "_pince_lue", None) is not None:
            import json
            with open(f"{DOSSIER_CENTRAGE}/pince_{self.n_centrage:02d}.json",
                      "w") as f:
                json.dump(self._pince_lue, f)
        cv2.imwrite(f"{DOSSIER_CENTRAGE}/centrage_{self.n_centrage:02d}"
                    f"_echec_{nom}.jpg",
                    cv2.resize(dessin[y0:y0 + 180, x0:x0 + 180], None, fx=3,
                               fy=3, interpolation=cv2.INTER_CUBIC))

    def verifier_centrage(self, de, occupation, xy_pion):
        """Mors ouverts autour de la tête, à hauteur de prise : nouvelle
        photo, le segment mesuré dessus, la pièce à sa position mesurée avant
        la descente. Rend "ok" si la pièce est au milieu des capuchons (aux
        tolérances près), "pas_centre" sinon, "inconnu" si la mesure est
        impossible : la pince ne se ferme que sur "ok". L'écart (x, y) de la
        pièce au point visé reste dans self.dernier_ecart (carte du bras)."""
        import cv2
        from vision.etalonnage_3d import point_vers_pixel
        m = self.app.modele
        image = self.photo()
        segment = self.segment_vu(image)
        if segment is None:
            return "inconnu"
        vert, rose, z, ref = segment
        # Centre de la pièce : sa position mesurée juste avant la descente,
        # pince en l'air, quand elle se voit bien. Entre les mors, elle se
        # confond avec le capuchon vert à l'ombre (presque noir). Pièce
        # verticale : même centre à toutes les hauteurs.
        centre = np.asarray(xy_pion, dtype=float)
        uc, v0 = point_vers_pixel(centre[0], centre[1], z, m)
        u = (rose - vert) / np.linalg.norm(rose - vert)
        n = np.array([-u[1], u[0]])
        rel = centre - vert
        milieu = np.linalg.norm(rose - vert) / 2
        long, travers = rel @ u - milieu, rel @ n
        print(f"  centrage : centre de la pièce à {long * 1000:+.1f} mm du "
              f"milieu des capuchons le long des mors, {travers * 1000:+.1f} "
              f"mm en travers (pince vue à {self.part_pince * 100:.0f} %, "
              f"décalée de {self._pince_lue['decalage_mm']} mm)")
        self.n_centrage = getattr(self, "n_centrage", 0) + 1
        if DOSSIER_CENTRAGE is not None:
            cv2.imwrite(f"{DOSSIER_CENTRAGE}/brute_{self.n_centrage:02d}.png",
                        image)
            import json
            with open(f"{DOSSIER_CENTRAGE}/pince_{self.n_centrage:02d}.json",
                      "w") as f:
                json.dump(dict(self._pince_lue, xy_pion=np.asarray(
                    xy_pion).tolist()), f)
            dessin = image.copy()
            pv = point_vers_pixel(vert[0], vert[1], z, m)
            pr = point_vers_pixel(rose[0], rose[1], z, m)
            cv2.line(dessin, tuple(map(int, pv)), tuple(map(int, pr)),
                     (255, 255, 255), 1)
            cv2.circle(dessin, tuple(map(int, pv)), 4, (0, 255, 0), 1)
            cv2.circle(dessin, tuple(map(int, pr)), 4, (255, 0, 255), 1)
            # Pince retrouvée : son dessin ajusté, en contour bleu.
            q_, o_ = self._pince_lue["q"], self._pince_lue["ouverture"]
            d_ = self.jeu._dessin_pince(
                np.asarray(q_), o_, self.manip.pince,
                np.asarray(self._pince_lue["decalage_mm"]) / 1000,
                np.zeros(2), image.shape[:2])
            contours, _ = cv2.findContours((d_ > 0).astype(np.uint8),
                                           cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(dessin, contours, -1, (255, 128, 0), 1)
            cv2.drawMarker(dessin, (int(uc), int(v0)), (0, 255, 255),
                           cv2.MARKER_CROSS, 10, 1)
            x0, y0 = int(uc) - 90, int(v0) - 110
            cv2.imwrite(f"{DOSSIER_CENTRAGE}/centrage_{self.n_centrage:02d}.jpg",
                        cv2.resize(dessin[max(y0, 0):y0 + 180,
                                          max(x0, 0):x0 + 180], None,
                                   fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
        if abs(travers) > 0.015 or abs(long) > 0.02:
            print("  centrage : mesure aberrante (pièce hors des mors)")
            return "inconnu"
        # Écart de la pièce au point visé, gardé pour la carte du bras : même
        # dans la tolérance, la prise suivante doit tomber au milieu.
        self.dernier_ecart = long * u + travers * n
        piece = (self.board.piece_at(chess.parse_square(de))
                 if de in chess.SQUARE_NAMES else None) or self.en_route.get(de)
        tolerance = CENTRAGE_TRAVERS_PIECE_M.get(
            piece.symbol().upper() if piece else "", CENTRAGE_TRAVERS_M)
        if abs(travers) < tolerance and abs(long) < CENTRAGE_LONG_M:
            return "ok"
        return "pas_centre"

    def _suivre_pose(self, de, vers, plateau, xy_vers, plan, transport,
                     type_piece, occupation, erreur_utilisee):
        """Pièce posée par le bras : là où elle est (vue à la caméra, pince
        remontée), et le museau d'un cavalier, qui a tourné avec la pince.
        L'écart entre où elle est et où on la voulait mesure l'erreur du bras
        à la pose (POSES_VUES)."""
        museau = self.museaux.pop(de, None)
        piece = (self.board.piece_at(chess.parse_square(de))
                 or self.en_route.get(de)) \
            if de in chess.SQUARE_NAMES else None
        if piece is None:
            piece = chess.Piece(chess.Piece.from_symbol(type_piece).piece_type,
                                self.couleur_bras)
        self.places.pop(de, None)
        self.vues.pop(de, None)
        if not plateau:
            return
        self.places[vers] = tuple(xy_vers)
        self.vues.pop(vers, None)
        apres = {c: t for c, t in occupation.items() if c != de}
        apres[vers] = type_piece
        self.manip.attendre_immobile()
        pieces = self.observer(self.photo())
        vu = self.pied_vu(vers, pieces, apres, piece)
        if vu is not None:
            ecart = vu - np.asarray(xy_vers)
            print(f"  pose vue à {ecart[0] * 1000:+.1f}, {ecart[1] * 1000:+.1f}"
                  f" mm de {vers}")
            POSES_VUES.append(dict(case=vers, type=type_piece,
                                   ecart_mm=np.round(ecart * 1000, 1).tolist(),
                                   erreur_utilisee_mm=np.round(
                                       erreur_utilisee * 1000, 1).tolist()))
            self.places[vers] = tuple(vu)
            # Pions seuls : leur silhouette est le profil ajusté (Echecs.
            # PROFIL_AJUSTEMENT) ; une dame ou un cavalier vus à 7-13 mm
            # d'un côté puis de l'autre (16 décembre 2026) fausseraient la
            # carte.
            if type_piece == "P" and np.linalg.norm(ecart) < POSE_APPRISE_MAX_M:
                self.apprendre_pose(vers, xy_vers, ecart)
        else:
            print(f"  pose en {vers} : pièce pas vue (pince devant ?)")
        if museau is not None:
            tour = self.manip.axe_des_mors(transport["pose"].q) \
                - self.manip.axe_des_mors(plan["prise"].q)
            self.museaux[vers] = museau + tour

    def suivre_coup_adverse(self, coup) -> None:
        """Coup joué à la main (avant board.push) : les pièces bougées ne
        sont plus là où le bras les avait posées ; un cavalier garde son
        museau."""
        b = self.board
        depart, arrivee = (chess.square_name(coup.from_square),
                           chess.square_name(coup.to_square))
        for case in self.cases_du_coup(b, coup):
            self.places.pop(case, None)
            self.vues.pop(case, None)
        museau = self.museaux.pop(depart, None)
        self.museaux.pop(arrivee, None)
        if museau is not None:
            self.museaux[arrivee] = museau

    def bras_lache_sur_place(self, plan, resultat) -> None:
        """Pièce serrée mais pas encore levée : la relâcher là et remonter
        par le chemin de la descente."""
        self.bras.ouvrir_pince(jusqu_a=PINCE_FERMEE + plan["ouverture"])
        self.manip.jouer(plan["descente"][::-1])

    @property
    def bras(self):
        return self.app.bras

    def jouer_bras(self, coup, image) -> None:
        print(f"\n  Le bras joue {self.board.san(coup)} ({coup.uci()})")
        debut = time.monotonic()
        pieces = self.observer(image)
        occupation = self.occupation()
        etapes = self.etapes(coup)
        self.rafraichir(pieces, occupation, autour=[
            self.plateau.case(c) for e in etapes for c in e[:2]
            if c in chess.SQUARE_NAMES])
        for depart, arrivee, type_piece in etapes:
            fait, de = self.amener(depart, arrivee, type_piece, occupation,
                                   pieces)
            if not fait:
                self.repos(occupation)
                taper()
                occupation.pop(de, None)
                self.places.pop(de, None)
                self.vues.pop(de, None)
                museau = self.museaux.pop(de, None)
                if arrivee != "cimetière":
                    occupation[arrivee] = type_piece
                    self.places.pop(arrivee, None)
                    if museau is not None:
                        self.museaux[arrivee] = museau
            if arrivee == "cimetière":
                if fait:
                    x, y = self.cimetiere[self.occupes]
                    self.au_cimetiere.append((x, y, self.hauteurs[type_piece]))
                self.occupes += 1
        self.repos(occupation)
        print(f"  coup joué en {time.monotonic() - debut:.0f} s")
        if coup.promotion:
            print("  Promotion : remplace le pion par une dame, puis Entrée.")
            taper()

    def amener(self, depart, arrivee, type_piece, occupation, pieces):
        """La pièce de `depart` jusqu'à `arrivee`, par des relais s'il le
        faut (RELAIS_MAX au plus) ; `occupation` suit. Chaque étape est
        replanifiée depuis là où la caméra voit la pièce : un relais posé à
        1 cm près peut demander un autre chemin. (fait, case où est la
        pièce)."""
        de = depart
        # Posée sur un relais, la pièce n'est pas encore dans self.board :
        # pied_vu la cherche là quand même.
        piece = self.board.piece_at(chess.parse_square(depart)) \
            if depart in chess.SQUARE_NAMES else None
        self.en_route = {}
        for n in range(RELAIS_MAX + 1):
            etapes = self.planifier_etape(de, arrivee, type_piece,
                                          occupation, self.occupes)
            if etapes is None or (n == RELAIS_MAX and len(etapes) > 1):
                print(f"  Hors de ma portée : fais {de} → {arrivee} à la "
                      "main, puis Entrée.")
                return False, de
            _, vers, _, xy_vers, plateau, _ = etapes[0]
            print(f"  {de} → {vers}" + ("  [relais]" if len(etapes) > 1
                                         else ""))
            etat = self._executer(de, vers, xy_vers, plateau, type_piece,
                                  occupation, pieces)
            if etat != "posee":
                print(f"  Je n'y arrive pas ({etat}) : mets la pièce de {de} "
                      f"sur {arrivee} à la main, puis Entrée.")
                return False, de
            occupation.pop(de, None)
            if plateau:
                occupation[vers] = type_piece
            if vers == arrivee:
                self.en_route = {}
                return True, vers
            self.en_route = {vers: piece}
            de = vers
        return False, de

    def choisir(self, moteur):
        """Le meilleur coup de Stockfish que le bras sait jouer."""
        infos = moteur.analyse(self.board,
                               chess.engine.Limit(time=self.temps),
                               multipv=COUPS_CANDIDATS)
        for info in infos:
            coup = info["pv"][0]
            if self.faisable(coup):
                return coup
        print("  aucun des meilleurs coups n'est faisable par le bras : je "
              "joue le meilleur, tu m'aideras")
        return infos[0]["pv"][0]

    # ------------------------------------------------------------------
    def jouer(self, moteur) -> None:
        self.repos()
        reference = self.photo()
        while not self.board.is_game_over():
            if self.board.turn == self.couleur_bras:
                coup = self.choisir(moteur)
                self.jouer_bras(coup, reference)
                if self.occupes >= len(self.cimetiere):
                    print("  Cimetière plein : vide-le, puis Entrée.")
                    taper()
                    self.occupes = 0
            else:
                coup = self.attendre_coup(reference)
                self.suivre_coup_adverse(coup)
            self.board.push(coup)
            print(self.board)
            if self.board.turn != self.couleur_bras:
                self.repos()
            reference = self.photo()
        print(f"\n  Partie terminée : {self.board.result()}")

    # ------------------------------------------------------------------
    def calibrer(self) -> None:
        """Emplacements du cimetière où le bras sait poser la plus haute des
        pièces (calcul seul : ni caméra ni bras)."""
        print("  cimetière")
        roi = self.hauteurs["K"]
        tenu = self.manip.pince.point_tenu(OUVERTURE_PRISE_DEG["K"],
                                           OUVERTURE_TENUE_DEG["K"])
        bons = []
        for xy in CIMETIERE_CANDIDATS:
            for incl in INCLINAISONS_DEG:
                pose = self.manip.pose(xy, roi, "K", incl, tenu,
                                       plateau=False, poser=True)
                if pose is not None:
                    bons.append(xy)
                    print(f"  {xy} : à {incl:.0f}°")
                    break
            else:
                print(f"  {xy} : hors de portée")
        self.cimetiere = bons
        self._enregistrer()
        print(f"  {len(bons)} emplacements, enregistrés dans {FICHIER}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibrer", action="store_true",
                        help="emplacements du cimetière (calcul seul)")
    parser.add_argument("--simu", action="store_true",
                        help="bras simulé (vérifier les calculs)")
    parser.add_argument("--moteur", default=shutil.which("stockfish")
                        or "/usr/games/stockfish")
    parser.add_argument("--bras", choices=("noirs", "blancs"), default="noirs",
                        help="couleur jouée par le bras (défaut : noirs, "
                             "près de sa base ; les blancs commencent)")
    parser.add_argument("--reprendre", nargs="*", default=[], metavar="COUP",
                        help="coups déjà joués, pour reprendre une partie "
                             "(ex. --reprendre e2e4 e7e5)")
    parser.add_argument("--deplacer", metavar="COUP",
                        help="le bras joue ce coup (ex. e7e5) dans la position "
                             "de --reprendre, puis s'arrête")
    parser.add_argument("--temps", type=float, default=TEMPS_MOTEUR_S,
                        help="réflexion de Stockfish par coup, s")
    parser.add_argument("--port", default="/dev/ttyACM0")
    args = parser.parse_args()

    calibrer = args.calibrer
    if not calibrer and not args.deplacer and not Path(args.moteur).exists():
        sys.exit("Stockfish introuvable : sudo apt install stockfish")
    app = Application(argparse.Namespace(
        couleur="bleu", simu=args.simu, hauteur=0.05, port=args.port,
        frequence=50.0, recul=0.015, lissage=0.45,
        vitesse=VITESSE_PARTIE_DEG_S))
    moteur = None
    try:
        app.vision.start()
        app.asser.demarrer()
        jeu = Echecs(app)
        jeu.regarder = lambda: []       # la partie connaît la position
        partie = Partie(app, jeu)
        partie.temps = args.temps
        for coup in args.reprendre:
            coup = partie.board.parse_uci(coup)
            partie.suivre_coup_adverse(coup)
            partie.board.push(coup)
        partie.couleur_bras = chess.WHITE if args.bras == "blancs" \
            else chess.BLACK
        if calibrer:
            partie.calibrer()
        elif args.deplacer:
            partie.repos()
            try:
                partie.jouer_bras(partie.board.parse_uci(args.deplacer),
                                  partie.photo())
            finally:
                print("  journal :", json.dumps(partie.manip.journal))
        else:
            moteur = chess.engine.SimpleEngine.popen_uci(args.moteur)
            partie.jouer(moteur)
    except KeyboardInterrupt:
        print("\n  partie interrompue")
    finally:
        if moteur is not None:
            moteur.quit()
        app.fermer()


if __name__ == "__main__":
    main()
