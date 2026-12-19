"""Prendre et poser une pièce : visée exacte, mouvement lisse, chaque étape vérifiée.

Ce qui faisait rater les prises (mesuré le 2 décembre 2026, 12 poses de
pré-saisie au-dessus des cases vides des rangées 3 à 6) :

  1. le code lisait la position et serrait dès que la CONSIGNE était à 1,5°
     du but : le bras roulait encore, bout des mors 2 à 6 mm à côté ;
  2. arrêté, le bras s'affaisse sous son poids (servos à gain proportionnel
     seul) : 0,15 à 1,5° à l'épaule, 1 à 7 mm au bout des mors ;
  3. l'IK d'ikpy, surcontrainte, plaçait la pince à 5-15 mm près.

Les codeurs, eux, sont justes : relus, et l'écart reporté dans la consigne,
ils amènent le bout des mors à 0,3-1,7 mm de la cible (même mesure). La
caméra, étalonnée avec le bras sur 196 poses, s'accorde avec la cinématique à
1,7 mm en médiane... mais pas dans la profondeur de son champ, qui est
justement l'axe de fermeture de la pince (elle regarde depuis le côté de la
colonne A) : 5 à 6 mm d'écart sur le capuchon vert pour 3 poses sur 12, et
des pieds de pièce vus 3 mm trop loin en moyenne (position de départ, 14
pièces). Elle ne peut donc pas corriger le dernier millimètre ; elle donne
le damier, la position des pièces (fusionnée avec le centre de la case, voir
apps.partie) et vérifie chaque coup.

D'où ce module :
  - IK exacte (cinematique.ik_exacte) : le milieu des mors placé à 1e-9 m
    près, à l'inclinaison voulue, la même à la prise et à la pose (la pièce
    tourne avec la pince) ;
  - trajectoires calculées d'avance (materiel.trajectoire), jouées à 50 Hz :
    transfert articulaire quintique pince vide, descente verticale sur la
    pièce, puis une seule courbe lisse de la prise à la pose, pièce droite ;
  - au-dessus de la pièce puis en bas, on attend le bras RÉEL et l'on
    compense son affaissement d'après les codeurs (`affiner`) ;
  - avant de partir, chaque posture et chaque trajectoire est vérifiée sur
    un modèle de la pince, du poignet et de la pièce tenue, contre les autres
    pièces (cylindres) et la table ;
  - en descente, un mors qui se pose sur une tête se voit aux codeurs (le
    bout des mors reste au-dessus de sa consigne) : arrêt avant d'appuyer,
    remontée, nouvel essai après une nouvelle photo ;
  - pince refermée sur rien, pièce perdue en route : vu à l'angle de la
    pince, et nouvel essai.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cinematique.ik_exacte import (dans_les_butees, outil, posture_valide,
                                   resoudre)
from cinematique.jacobienne import reperes
from cinematique.securite import posture_sure
from materiel.etalonnage import (AXE_PINCE, AXES_BRAS, LIMITES_DEG,
                                 PINCE_FERMEE, PINCE_OUVERTE,
                                 degres_vers_angles, servo_vers_urdf,
                                 urdf_vers_servo)
from materiel.trajectoire import (arrondie, articulaire, articulaire_par,
                                  direction_d_approche, droite, parcours)

Z_PLATEAU_M = 0.002
# Géométrie mesurée de la pince (apps.etalonner_pince) : centres des deux
# capuchons, repère de la pince, le rose à plusieurs ouvertures.
FICHIER_PINCE = Path(__file__).resolve().parent.parent / "pince.json"

# --- Prise --------------------------------------------------------------
# Milieu des capuchons sous le sommet de la pièce : SOUS la tête, au cou.
# Les capuchons sont bombés : une tête ronde serrée à son équateur s'échappe
# de côté au moindre décalage (h7, 2 décembre 2026, fermeture lente filmée :
# poussée jusqu'au mors fixe, elle file vers la caméra ; 3 prises ratées sur
# 3). Sous la tête, les mors se ferment sur le cou (pion : arrêtés vers 3°,
# 8 mm entre les capuchons) et la tête repose dessus : la pièce monte même
# mal serrée (2 prises sur 3). Hauteurs : celles qui prenaient, rapportées
# aux sommets mesurés (pion : milieu des capuchons à 18 mm).
# 16 décembre 2026 : le capuchon rose recalé (pince.json) met le milieu des
# capuchons 1,18 mm (à 16°) et 1,04 mm (à 18°) plus près du bout des doigts
# qu'avant : à hauteur visée égale, les mors montaient d'autant (pions serrés
# vers 1,8° au lieu de 3°, au-dessus du cou ; fous lâchés). Ajouté ici, les
# consignes redeviennent celles qui prenaient.
# Fou : pris au cou sous la mitre, comme un pion sous sa tête. Pris plus
# haut, dans le bas de la mitre (qui se rétrécit vers le bas), il remontait
# dans les mors en serrant et se posait 5 à 6 mm au-dessus du plateau : fou
# blanc f1 -> c4 tombé (16 décembre 2026).
BOUT_SOUS_SOMMET_M = {"P": 0.013 + 0.00118, "N": 0.015 + 0.00104,
                      "R": 0.0105 + 0.00104, "B": 0.0105 + 0.00118 + 0.0055,
                      "Q": 0.015 + 0.00104, "K": 0.018 + 0.00104}
BOUT_SOUS_SOMMET_DEFAUT_M = 0.0075
PART_TETE = 1 / 3
# Ouverture à la prise (degrés depuis PINCE_FERMEE), tête centrée entre les
# mors. Mesuré (pince.json) : à 20°, 38 mm entre les centres des capuchons,
# 16 mm pince fermée (ils se touchent par le bord) : une tête de 12 à 16 mm
# a 4 à 6 mm de jeu de chaque côté. Le cavalier est pris en travers de sa
# tête (mince), le museau à côté des doigts (voir apps.partie).
# 4 décembre 2026 : -4° partout (le mors rose touchait la voisine d'un
# cavalier) ; pion 20° aux essais de précision.
OUVERTURE_PRISE_DEG = {"P": 16.0, "B": 16.0, "R": 18.0, "Q": 18.0, "K": 18.0,
                       "N": 18.0}
# Ouverture prévue une fois la tête serrée (le diamètre de la tête), pour
# vérifier la pose avant la prise ; la vraie se mesure à la fermeture.
OUVERTURE_TENUE_DEG = {"P": 11.0, "B": 9.0, "R": 13.0, "Q": 12.0, "K": 12.0,
                       "N": 8.0}
SERRAGE_PIECE_DEG = 8.0
# Refermée à moins de ça de PINCE_FERMEE : elle n'a rien pris. Pince fermée,
# 4 mm restent entre les capuchons ; le cou d'un pion l'arrête vers 3°,
# refermée à vide elle va à 0,2°.
PINCE_VIDE_DEG = 1.2
# Pince qui se referme de plus que ça pendant le transport : pièce perdue.
PERTE_DEG = 4.0

# --- Pose ----------------------------------------------------------------
# Bout des mors à la hauteur de la prise, plus ceci : la pièce effleure le
# plateau sans y être enfoncée (3 mm la faisaient pivoter, 2 décembre).
POSE_AU_DESSUS_M = 0.0005
# Pose au contact (Manipulateur.poser_au_contact) : le bras réel n'est pas à
# la hauteur que disent ses codeurs, et l'écart change avec la posture ; fou
# lâché 5 à 6 mm au-dessus du plateau en c4 et a2 (prises à 45-50°), tombé
# (16-17 décembre 2026). Le transport s'arrête SONDE_HAUT_M au-dessus de la
# pose ; puis descente lente jusqu'à POSE_SOUS_M dessous.
SONDE_HAUT_M = 0.005
SONDE_PAS_M = 0.001
# Au plus bas : 6 mm sous la pose calculée. Contacts vus de -4,5 mm (pose
# verticale) à +0,9 mm (penchée) ; pions descendus à -8 mm de consigne
# (-4 à -5 mm lus) posés debout (17 décembre 2026).
POSE_SOUS_M = 0.006
VITESSE_POSE_M_S = 0.01
# Lâcher : le mors mobile s'écarte d'autant (10 mm au bout pour 8°), moins
# si une voisine est trop près ; 25° les balayaient (2 décembre 2026).
OUVERTURES_LACHER_DEG = (8.0, 6.0, 4.0)
VITESSE_PINCE_LACHER = 150      # pas/s
# Puis le mors fixe s'écarte de la tête avant de remonter, pour ne pas
# l'entraîner en frottant.
DECOLLEMENT_M = 0.0015

# --- Approche et transport ----------------------------------------------
# Départ de la descente : bout des mors à cette distance du point de prise,
# à la verticale, sinon penché vers l'extérieur (près de la base, le poignet
# arrive en butée) ; la pince y marque un temps pour compenser.
APPROCHES = ((0.0, 0.03), (25.0, 0.03), (-25.0, 0.03), (45.0, 0.03),
             (-45.0, 0.03), (0.0, 0.02), (45.0, 0.02), (-45.0, 0.02))
# (penché vers l'extérieur en degrés, négatif vers la base ; longueur, m)
# Transport : levée verticale, traversée, descente verticale, angles
# arrondis. Hauteur de traversée au-dessus du plus haut des deux bouts, de la
# plus basse à la plus haute : une pièce peut passer ENTRE ses voisines (la
# dame en d8, près de la base, ne peut pas monter au-dessus du roi).
SURELEVATIONS_M = (0.012, 0.025, 0.04, 0.055, 0.07, 0.09, 0.11)
RAYON_ARRONDI_M = 0.02
RAYONS_ARRONDI_M = (RAYON_ARRONDI_M, 0.01, 0.005)   # transport : essayés dans l'ordre
ECHAPPEE_M = 0.025              # écart horizontal d'une grande voisine (transport)
PAS_PLAFOND_M = 0.005
# Pièce tenue : son pied passe au-dessus des autres pièces d'au moins ça.
DEGAGEMENT_M = 0.012
# Le mouvement d'ensemble (pince vide) passe au moins à ça au-dessus de tout.
SURVOL_M = 0.025
# Pièce tenue au-dessus des pièces sur son passage : son pied passe d'autant
# au-dessus de leur sommet (b8c6 du 6 décembre 2026 : le cavalier poussait
# les pions de la rangée 7, voisines non comptées comme obstacles).
SURVOL_PIECES_M = 0.012

# --- Modèle de collision -------------------------------------------------
# Pièces : un socle large, un corps plus fin au-dessus (pion : socle de
# 24 mm, tête de 16 mm).
RAYON_PIECE_M = 0.012
HAUTEUR_SOCLE_M = 0.014          # plateau compris
RAYON_CORPS_PIECE_M = 0.0095
RAYON_DOIGT_M = 0.007
BAS_CAPUCHON_M = 0.0066         # bas d'un capuchon sous son centre
RAYON_CORPS_M = 0.022
RAYON_BRAS_M = 0.022
MARGE_COLLISION_M = 0.003
# Asservissement visuel : capuchon cherché à ce rayon de là où le modèle le
# place sur l'image.
RAYON_CAPUCHON_PX = 60
FICHIER_AFFAISSEMENT = Path(__file__).resolve().parent.parent / "affaissement.json"
RAYON_CAPUCHON_M = 0.004
Z_TABLE_MIN_M = 0.004           # rien du bras plus bas (pièces à part)

# --- Vitesses (plafonds articulaires : materiel.trajectoire) -------------
# Plus vite pour la démonstration (17 décembre 2026) : 0,06 / 0,15 / 0,08.
VITESSE_DESCENTE_M_S = 0.08
ACCEL_DESCENTE_M_S2 = 0.30
VITESSE_TRANSPORT_M_S = 0.22
ACCEL_TRANSPORT_M_S2 = 0.50
VITESSE_RECUL_M_S = 0.12
ACCEL_RECUL_M_S2 = 0.40

# --- Précision -------------------------------------------------------------
TOLERANCE_ARTICULAIRE_DEG = 0.13   # 1,5 pas de codeur : en deçà, c'est le jeu
CORRECTION_MAX_DEG = 3.0
# Descente : le bout des mors plus haut que sa consigne de plus que ça (en
# tenant compte du retard du servo, RETARD_CYCLES) : il s'est posé sur
# quelque chose. Surveillé sur les SURVEILLANCE_M derniers mètres. Mesuré à
# vide (e6, b5, g6, 2 décembre 2026) : retard de 5 à 6 cycles ; bout des
# mors jusqu'à 2,6 mm au-dessus de sa consigne retardée en fin de descente,
# 1,8 à 2,4 mm une fois arrêté (le coude reste un peu ouvert ; `affiner` le
# ramène). Un mors posé sur une tête le laisse 6 mm (pion) à 12 mm (roi)
# trop haut.
CONTACT_M = 0.007
RETARD_CYCLES = 5
SURVEILLANCE_M = 0.015

# Pince verticale chaque fois que c'est possible (3 décembre 2026) ; penchée
# seulement là où la verticale est hors de portée (rangées 1 à 4 au loin,
# 4 décembre 2026), axe des mors toujours parallèle aux rangées. Essayées
# dans cet ordre : la première qui passe est retenue.
INCLINAISONS_DEG = (90.0, 85.0, 80.0, 75.0, 70.0, 65.0, 60.0, 55.0, 50.0,
                    45.0, 40.0, 35.0, 30.0)

# --- Roulis de la pince ----------------------------------------------------
# Choisi à chaque prise (voir Manipulateur.roulis_candidats) : l'axe des mors
# peut prendre toutes les directions, pour passer entre les voisines d'une
# pièce décalée ou prendre un cavalier en travers de sa tête. Essayés tous
# les PAS_ROULIS_DEG, à MARGE_ROULIS_DEG des butées du servo.
PAS_ROULIS_DEG = 1.0      # 15 laissait l'axe des mors jusqu'à 7,5° de travers
# Axe des mors parallèle aux rangées à ça près, sinon pas de prise.
ECART_AXE_MAX_DEG = 1.5
MARGE_ROULIS_DEG = 5.0


def hauteur_bout(sommet: float, type_piece: str) -> float:
    """Hauteur du milieu des capuchons pour saisir une pièce de dessus
    `sommet` (pièce inconnue : dans le tiers haut)."""
    if type_piece in BOUT_SOUS_SOMMET_M:
        return sommet - BOUT_SOUS_SOMMET_M[type_piece]
    return sommet - min(BOUT_SOUS_SOMMET_DEFAUT_M, sommet * PART_TETE)


class Pince:
    """Géométrie de la pince : le capuchon vert au bout du mors fixe, le rose
    au bout du mors mobile.

    Mesurée par apps.etalonner_pince (pince.json) : les capuchons triangulés
    à la caméra, pince à plusieurs roulis, le rose à plusieurs ouvertures.
    L'ancien modèle (une charnière passant par le capuchon vert pince fermée
    et par le rose grand ouvert) oubliait l'épaisseur des capuchons : pince
    fermée, ils se touchent par le bord, leurs centres à 16 mm. Il plaçait
    le bout mobile 10 à 13 mm trop près du fixe, donc la tête 4,6 mm trop
    près du mors fixe, qui venait la toucher et la chasser à la fermeture :
    prises « refermées sur rien », pièces repoussées (2 décembre 2026).
    Sans pince.json, l'ancien modèle sert encore."""

    def __init__(self, modele):
        self.verte = np.array(modele["pastille_m"], dtype=float)
        rose = np.array(modele["rose_m"], dtype=float)
        self.mesure = None
        try:
            mesure = json.loads(FICHIER_PINCE.read_text(encoding="utf-8"))
            ouvertures = np.array([o for o, _ in
                                   mesure["rose_m_par_ouverture"]], float)
            roses = np.array([p for _, p in mesure["rose_m_par_ouverture"]],
                             float)
            ordre = np.argsort(ouvertures)
            self.mesure = (ouvertures[ordre], roses[ordre])
            verte_mesuree = np.array(mesure["verte_m"], dtype=float)
        except (FileNotFoundError, KeyError, ValueError):
            verte_mesuree = None
        # Le mors mobile pivote autour d'un axe parallèle à y (repère pince).
        # Son bout est contre le mors fixe à PINCE_FERMEE, sur le capuchon
        # rose à PINCE_OUVERTE : d'où la charnière et la longueur (81 mm).
        phi = np.radians(PINCE_OUVERTE - PINCE_FERMEE)
        a, b = self.verte[[0, 2]], rose[[0, 2]]
        corde = np.linalg.norm(b - a)
        self.longueur = corde / (2 * np.sin(phi / 2))
        h = np.sqrt(max(self.longueur ** 2 - (corde / 2) ** 2, 0.0))
        normale = np.array([-(b - a)[1], (b - a)[0]]) / corde
        candidates = [(a + b) / 2 + s * h * normale for s in (1.0, -1.0)]
        self.charniere = min(candidates, key=lambda c: abs(
            abs(self._angle(a - c, b - c)) - phi))
        self.sens = float(np.sign(self._angle(a - self.charniere,
                                              b - self.charniere)))
        if verte_mesuree is not None:
            self.verte = verte_mesuree

    @staticmethod
    def _angle(u, v) -> float:
        return float(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))

    def bout_mobile(self, ouverture_deg: float) -> np.ndarray:
        """Centre du capuchon rose (repère pince), pince ouverte de
        `ouverture_deg` depuis PINCE_FERMEE : interpolé entre les ouvertures
        mesurées, prolongé en ligne droite au-delà."""
        if self.mesure is not None:
            ouvertures, roses = self.mesure
            i = int(np.clip(np.searchsorted(ouvertures, ouverture_deg), 1,
                            len(ouvertures) - 1))
            o0, o1 = ouvertures[i - 1], ouvertures[i]
            return roses[i - 1] + (ouverture_deg - o0) / (o1 - o0) \
                * (roses[i] - roses[i - 1])
        t = self.sens * np.radians(ouverture_deg)
        c, s = np.cos(t), np.sin(t)
        u = self.verte[[0, 2]] - self.charniere
        x, z = self.charniere + np.array([c * u[0] - s * u[1],
                                          s * u[0] + c * u[1]])
        return np.array([x, self.verte[1], z])

    def ecart(self, ouverture_deg: float) -> float:
        """Jour entre les capuchons (m) : distance de leurs centres, moins
        celle de la pince fermée (capuchons bord à bord)."""
        return float(np.linalg.norm(self.bout_mobile(ouverture_deg)
                                    - self.verte)
                     - np.linalg.norm(self.bout_mobile(0.0) - self.verte))

    def milieu(self, ouverture_deg: float) -> np.ndarray:
        """Milieu des bouts des mors : là où se met le centre de la tête (à la
        prise), là où il se trouve une fois serré (à la pose)."""
        return (self.verte + self.bout_mobile(ouverture_deg)) / 2

    def point_prise(self, ouverture_deg: float) -> np.ndarray:
        """Là où se met le centre de la pièce à la prise (repère pince) : au
        milieu des capuchons, le plus loin possible des deux. Le bras
        tremble ; à 10 mm du vert, le capuchon vert touchait la tête du pion
        en descendant (pièces heurtées, 16 décembre 2026). En fermant, le
        rose pousse la pièce contre le vert."""
        return self.milieu(ouverture_deg)

    def point_tenu(self, o_prise: float, o_tenue: float) -> np.ndarray:
        """Centre de la tête une fois serrée (repère pince). En serrant, le
        mors mobile la pousse contre le mors fixe : elle glisse le long de
        l'axe des mors, jusqu'au milieu des mors serrés ; sa hauteur dans la
        pince ne change pas. Posée avec ce point, la pièce retrouve
        exactement la hauteur de sa prise."""
        prise, serre = self.point_prise(o_prise), self.milieu(o_tenue)
        return np.array([serre[0], prise[1], prise[2]])

    def capsules(self, ouverture_deg: float):
        """[(a, b, rayon)] dans le repère pince : doigts et corps de la pince."""
        mobile = self.bout_mobile(ouverture_deg)
        charniere = np.array([self.charniere[0], self.verte[1],
                              self.charniere[1]])
        vers = (charniere - mobile) / np.linalg.norm(charniere - mobile)
        dos = np.array([0.0, 0.0, -1.0])
        # Bas des capuchons à 6,6 mm sous leur centre (pince fermée posée
        # sur le damier, palpé) : bas des capsules au même niveau.
        bas = BAS_CAPUCHON_M - RAYON_DOIGT_M
        return [
            (self.verte + np.array([0.002, 0.0, bas]),
             self.verte + np.array([0.002, 0.0, 0.0]) + 0.06 * dos,
             RAYON_DOIGT_M),
            (mobile - bas * vers, mobile + 0.06 * vers, RAYON_DOIGT_M),
            # Corps de la pince, au-dessus de la charnière (8 cm au-dessus
            # des bouts) ; plus large en travers des doigts (son servo).
            # Ajusté sur les photos du 2 décembre, modèle projeté dessus.
            (np.array([-0.012, 0.0, -0.072]), np.array([-0.012, 0.0, -0.115]),
             RAYON_CORPS_M),
            (np.array([-0.015, -0.02, -0.08]), np.array([-0.015, 0.02, -0.08]),
             0.016),
        ]


def _points_capsule(a, b, pas: float = 0.006):
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / pas)))
    return a + np.linspace(0.0, 1.0, n + 1)[:, None] * (b - a)


@dataclass
class Pose:
    """Une posture de prise ou de pose, et ce qui la décrit."""
    inclinaison: float
    point: np.ndarray        # point de la pince positionné (repère pince)
    cible: np.ndarray        # où va ce point (repère du bras)
    q: np.ndarray


class Manipulateur:
    def __init__(self, app, roulis: float):
        self.app = app
        self.asser = app.asser
        self.bras = app.bras
        self.pince = Pince(app.modele)
        # Compensation d'affaissement trouvée en bas des prises, à peu près
        # la même partout (4 décembre 2026) : gardée (fichier), la descente
        # y mène directement au lieu d'arriver en arrière puis de se
        # rattraper une fois en bas.
        self.correction_en_bas = None
        if FICHIER_AFFAISSEMENT.exists():
            self.correction_en_bas = np.radians(json.loads(
                FICHIER_AFFAISSEMENT.read_text(encoding="utf-8"))["degres"])
        self.marge_m = MARGE_COLLISION_M
        self.roulis = roulis
        # Compensation d'affaissement en cours (rad, 4 axes), appliquée à la
        # consigne par-dessus chaque trajectoire.
        self.correction = np.zeros(4)
        self.journal = []        # mesures de chaque prise, pour analyse

    @staticmethod
    def _dire(texte: str) -> None:
        print(f"  {texte}", flush=True)

    # ------------------------------------------------------------------
    # Modèle de collision
    # ------------------------------------------------------------------
    def _points(self, q, ouverture, tenue=None):
        """Sphères du bras et de la pince (centres (n, 3), rayons (n,)), et
        la pièce tenue `tenue` = (sommet, type, point tenu) : None, ou son
        axe (x, y) et la hauteur de son pied (elle reste droite : pince à
        inclinaison et roulis constants depuis la prise)."""
        suite = reperes(q)
        T = suite[-1]
        pts, rayons = [], []
        self._n_doigts = 0
        for k, (a, b, r) in enumerate(self.pince.capsules(ouverture)):
            p = _points_capsule(T[:3, :3] @ a + T[:3, 3],
                                T[:3, :3] @ b + T[:3, 3])
            pts.append(p)
            rayons.append(np.full(len(p), r))
            if k < 2:                       # les deux doigts d'abord
                self._n_doigts += len(p)
        # Avant-bras et poignet : coude -> poignet -> roulis.
        for i, j in ((4, 5), (5, 6)):
            p = _points_capsule(suite[i][:3, 3], suite[j][:3, 3], 0.015)
            pts.append(p)
            rayons.append(np.full(len(p), RAYON_BRAS_M))
        bras = (np.vstack(pts), np.concatenate(rayons))
        if tenue is None:
            return bras, None
        sommet, type_piece, point = tenue
        centre = T[:3, :3] @ point + T[:3, 3]
        pied = centre[2] - (hauteur_bout(sommet, type_piece) - Z_PLATEAU_M)
        return bras, (centre[0], centre[1], pied)

    @staticmethod
    def _valide(q) -> bool:
        # Butées à 0,3° près : la pose de repos relevée a le coude pile sur
        # la sienne (44,0°).
        return dans_les_butees(q, -0.3) and posture_sure(q)[0]

    def collision(self, q, ouverture, obstacles, tenue=None,
                  contacts=None) -> str | None:
        """Motif de collision de la posture q (None : rien ne touche).
        `obstacles` : [x, y, sommet] des autres pièces, ou [x, y, sommet,
        voisine] : une voisine (1) de la case prise ou posée n'est évitée que
        par le corps de la pince et le bras ; les doigts, eux, descendent
        entre elles (visée au milieu des mors, 6 mm de jeu). Les ignorer en
        entier laissait le corps de la pince ou la pièce tenue heurter une
        grande voisine (dame couchée en d7, 16 décembre 2026). `contacts`
        (voir `contacts_tenue`) : voisines que la pièce tenue touchait à la
        prise.

        Distances exactes. Chaque pièce est un socle (RAYON_PIECE_M, jusqu'à
        HAUTEUR_SOCLE_M) sous un corps (RAYON_CORPS_PIECE_M, jusqu'à son
        sommet) ; le bras, des sphères ; la pièce tenue, un socle droit.
        L'ancien test prenait chaque sphère pour un cylindre descendant
        jusqu'à son point le plus bas : le corps de la pince (rayon 22 mm,
        à 7 cm au-dessus des mors) « touchait » la tête du roi pour un pion
        poussé à 27 mm de lui, prise impossible quel que soit le geste (e7,
        2 décembre 2026), alors qu'il passe à 5 mm au-dessus."""
        if not self._valide(q):
            return "posture"
        (pts, rayons), tenue_xyz = self._points(q, ouverture, tenue)
        if (pts[:, 2] - rayons < Z_TABLE_MIN_M).any():
            return "table"
        if not len(obstacles):
            return None
        obs = np.asarray(obstacles, dtype=float)
        haut_socle = np.minimum(HAUTEUR_SOCLE_M, obs[:, 2])
        dxy = np.hypot(pts[:, None, 0] - obs[None, :, 0],
                       pts[:, None, 1] - obs[None, :, 1])
        z = pts[:, 2:3]
        socle = np.hypot(np.maximum(dxy - RAYON_PIECE_M, 0.0),
                         np.maximum(z - haut_socle[None, :], 0.0))
        corps = np.hypot(np.maximum(dxy - RAYON_CORPS_PIECE_M, 0.0),
                         np.maximum(z - obs[None, :, 2], 0.0))
        touche = np.minimum(socle, corps) < (rayons + self.marge_m)[:, None]
        if obs.shape[1] > 3:
            touche[:self._n_doigts, obs[:, 3] > 0] = False
        if touche.any():
            return "pièce"
        if tenue_xyz is not None:
            d, jeu = self._jeu_tenue(tenue_xyz, obs)
            proche = jeu < MARGE_COLLISION_M
            if contacts is not None:
                # Voisine déjà touchée à la prise (pièce poussée contre
                # elle) : la pièce tenue peut monter droit le long d'elle ou
                # s'en écarter, pas s'en rapprocher tant qu'elle n'est pas
                # passée au-dessus.
                touchee = np.isfinite(contacts)
                dessus = tenue_xyz[2] > obs[:, 2] + MARGE_COLLISION_M
                proche = np.where(touchee,
                                  (d < contacts - 0.001) & ~dessus, proche)
            if proche.any():
                return "pièce tenue"
        return None

    @staticmethod
    def _chemin_tenue_libre(chemin, obstacles, tenue, contacts) -> bool:
        """La pièce tenue, menée par son point tenu le long de `chemin`, ne
        touche aucun obstacle (même règle que `collision`, sans la
        cinématique inverse : la pièce pend droite sous ce point)."""
        if not len(obstacles):
            return True
        sommet, type_piece, _ = tenue
        obs = np.asarray(obstacles, dtype=float)
        pts = np.asarray(chemin, dtype=float)
        pied = pts[:, 2:3] - (hauteur_bout(sommet, type_piece) - Z_PLATEAU_M)
        haut_socle = np.minimum(HAUTEUR_SOCLE_M, obs[:, 2])[None, :]
        d = np.hypot(obs[None, :, 0] - pts[:, 0:1], obs[None, :, 1] - pts[:, 1:2])
        socle = np.hypot(np.maximum(d - 2 * RAYON_PIECE_M, 0.0),
                         np.maximum(pied - haut_socle, 0.0))
        corps = np.hypot(np.maximum(d - RAYON_PIECE_M - RAYON_CORPS_PIECE_M,
                                    0.0),
                         np.maximum(pied - obs[None, :, 2], 0.0))
        proche = np.minimum(socle, corps) < MARGE_COLLISION_M
        if contacts is not None:
            touchee = np.isfinite(contacts)[None, :]
            dessus = pied > obs[None, :, 2] + MARGE_COLLISION_M
            proche = np.where(touchee, (d < contacts[None, :] - 0.001) & ~dessus,
                              proche)
        return not proche.any()

    @staticmethod
    def _jeu_tenue(tenue_xyz, obs):
        """(distances d'axe à axe, jeu) entre la pièce tenue (axe (x, y),
        pied à la hauteur donnée) et chaque obstacle."""
        x, y, pied = tenue_xyz
        haut_socle = np.minimum(HAUTEUR_SOCLE_M, obs[:, 2])
        d = np.hypot(obs[:, 0] - x, obs[:, 1] - y)
        socle = np.hypot(np.maximum(d - 2 * RAYON_PIECE_M, 0.0),
                         np.maximum(pied - haut_socle, 0.0))
        corps = np.hypot(np.maximum(d - RAYON_PIECE_M
                                    - RAYON_CORPS_PIECE_M, 0.0),
                         np.maximum(pied - obs[:, 2], 0.0))
        return d, np.minimum(socle, corps)

    def contacts_tenue(self, q_prise, ouverture, obstacles, tenue):
        """Pour chaque obstacle, la distance d'axe à axe à la prise s'il
        touche déjà la pièce prise (modèle plus large que les vraies
        pièces, et pièce poussée contre une voisine), sinon l'infini ; None
        s'il n'y en a pas."""
        if not len(obstacles):
            return None
        _, tenue_xyz = self._points(q_prise, ouverture, tenue)
        d, jeu = self._jeu_tenue(tenue_xyz, np.asarray(obstacles, float))
        contacts = np.where(jeu < MARGE_COLLISION_M, d, np.inf)
        return contacts if np.isfinite(contacts).any() else None

    def trajet_libre(self, trajectoire, ouverture, obstacles, tenue=None,
                     pas: int = 2, contacts=None) -> str | None:
        """Motif de la première collision le long de la trajectoire."""
        indices = list(range(0, len(trajectoire), pas))
        if indices[-1] != len(trajectoire) - 1:
            indices.append(len(trajectoire) - 1)
        for i in indices:
            motif = self.collision(trajectoire[i], ouverture, obstacles, tenue,
                                   contacts)
            if motif:
                return motif
        return None

    # ------------------------------------------------------------------
    # Planification
    # ------------------------------------------------------------------
    @staticmethod
    def axe_des_mors(q) -> float:
        """Direction (rad, repère du bras) de l'axe des mors, du mobile vers
        le fixe, projeté sur le plan de la table."""
        x = reperes(q)[-1][:3, 0]
        return float(np.arctan2(x[1], x[0]))

    def sens_des_mors(self, q, ouverture_deg: float) -> np.ndarray:
        """Vecteur unitaire vert -> rose sur le plan de la table."""
        T = reperes(q)[-1]
        d = (T[:3, :3] @ (self.pince.bout_mobile(ouverture_deg)
                          - self.pince.verte))[:2]
        return d / np.linalg.norm(d)

    def roulis_candidats(self, xy, sommet, type_piece, inclinaison,
                         axe_voulu: float, rose_vers=None,
                         sens_mors=None) -> list:
        """[(roulis, écart en degrés)] pour prendre la pièce en `xy`, du roulis
        dont l'axe des mors est le plus proche de `axe_voulu` (rad, direction
        sans sens) au plus éloigné ; à écart égal, le moins tourné depuis le
        repos (transfert plus court). Postures seules : collisions à voir."""
        o = OUVERTURE_PRISE_DEG.get(type_piece, 22.0)
        bas, haut = LIMITES_DEG[AXES_BRAS[4]]
        repos = urdf_vers_servo(AXES_BRAS[4], self.roulis)
        candidats = []
        for servo in np.arange(bas + MARGE_ROULIS_DEG,
                               haut - MARGE_ROULIS_DEG + 1e-9, PAS_ROULIS_DEG):
            roulis = servo_vers_urdf(AXES_BRAS[4], float(servo))
            prise = self.pose(xy, sommet, type_piece, inclinaison,
                              self.pince.point_prise(o), roulis=roulis)
            if prise is None:
                continue
            ecart = abs((np.degrees(self.axe_des_mors(prise.q) - axe_voulu)
                         + 90.0) % 180.0 - 90.0)
            if ecart > ECART_AXE_MAX_DEG:
                continue
            # Même côté que le premier geste de la saisie : pas de bascule
            # de 180° d'une visée ou d'un essai à l'autre.
            if sens_mors is not None and \
                    self.sens_des_mors(prise.q, o) @ sens_mors <= 0:
                continue
            # Capuchon rose du côté de `rose_vers` (la caméra) : vu en
            # entier, le vert caché derrière, pas l'inverse.
            cote = 0
            if rose_vers is not None:
                T = reperes(prise.q)[-1]
                d = T[:3, :3] @ (self.pince.bout_mobile(o) - self.pince.verte)
                cote = 0 if d[:2] @ (np.asarray(rose_vers) - xy) > 0 else 1
            candidats.append((cote, ecart, abs(servo - repos),
                              roulis, ecart))
        candidats.sort()
        return [(roulis, ecart) for _, _, _, roulis, ecart in candidats]

    def pose(self, xy, sommet, type_piece, inclinaison, point, depart=None,
             plateau: bool = True, poser: bool = False, roulis=None):
        """Posture qui place `point` (repère pince : le milieu des mors à la
        prise, le centre de la tête serrée à la pose) au niveau de la tête
        d'une pièce en `xy`. None si hors de portée. `plateau` faux : sur la
        table (cimetière), 2 mm plus bas que le damier."""
        # Pince inclinée ou non, le milieu des capuchons sur la tête. Visé
        # au-delà (ENFONCEMENT_M·cos(inclinaison) à l'horizontale, repris
        # d'apps.suivi sans sa part verticale), la tête n'était plus entre
        # les bouts des mors : pion e2 manqué à 65°, mors posés sur a1, b1,
        # g1 à 30-45° ; la carte du bras l'annulait (+12 mm en rangée 1)
        # (16 décembre 2026).
        decale = np.asarray(xy, dtype=float)
        z = hauteur_bout(sommet, type_piece)
        if poser:
            z += POSE_AU_DESSUS_M
        if not plateau:
            z -= Z_PLATEAU_M
        cible = np.array([decale[0], decale[1], z])
        roulis = self.roulis if roulis is None else roulis
        q = resoudre(cible, inclinaison, roulis, point, depart)
        if q is None or not posture_valide(q):
            return None
        return Pose(inclinaison, np.asarray(point, float), cible, q)

    def inclinaisons(self, depart_xy, arrivee_xy, sommet, type_piece,
                     obstacles_depart, obstacles_arrivee,
                     arrivee_plateau: bool = True, candidates=None,
                     roulis=None) -> list:
        """Inclinaisons avec lesquelles prendre la pièce en `depart_xy` ET la
        poser en `arrivee_xy` (postures seules, sans les trajets), de la plus
        verticale à la plus couchée. `arrivee_xy` None : prise seule."""
        o_prise = OUVERTURE_PRISE_DEG.get(type_piece, 22.0)
        o_tenue = OUVERTURE_TENUE_DEG.get(type_piece, 12.0)
        milieu = self.pince.point_prise(o_prise)
        tenu = self.pince.point_tenu(o_prise, o_tenue)
        bonnes = []
        for incl in candidates or INCLINAISONS_DEG:
            prise = self.pose(depart_xy, sommet, type_piece, incl, milieu,
                              roulis=roulis)
            if prise is None or self.collision(prise.q, o_prise,
                                               obstacles_depart):
                continue
            if arrivee_xy is not None:
                pose = self.pose(arrivee_xy, sommet, type_piece, incl, tenu,
                                 plateau=arrivee_plateau, poser=True,
                                 roulis=roulis)
                if pose is None or self.collision(
                        pose.q, o_tenue, obstacles_arrivee,
                        (sommet, type_piece, tenu)) \
                        or self.collision(
                            pose.q, o_tenue + OUVERTURES_LACHER_DEG[-1],
                            obstacles_arrivee):
                    continue
            bonnes.append(incl)
        return bonnes

    def planifier_prise(self, xy, sommet, type_piece, inclinaison, obstacles,
                        q_depart, roulis=None):
        """{"haut", "prise", "transfert", "descente"} pour prendre la pièce,
        depuis la posture q_depart ; None si impossible."""
        o = OUVERTURE_PRISE_DEG.get(type_piece, 22.0)
        prise = self.pose(xy, sommet, type_piece, inclinaison,
                          self.pince.point_prise(o), roulis=roulis)
        if prise is None or self.collision(prise.q, o, obstacles):
            return None
        roulis = prise.q[4]
        for penche, longueur in APPROCHES:
            haut_xyz = prise.cible + longueur * direction_d_approche(
                prise.cible, penche)
            haut = resoudre(haut_xyz, inclinaison, roulis, prise.point,
                            prise.q)
            if haut is None or not posture_valide(haut):
                continue
            descente = droite(haut_xyz, prise.cible, inclinaison, roulis,
                              prise.point, haut, VITESSE_DESCENTE_M_S,
                              ACCEL_DESCENTE_M_S2)
            if descente is None or self.trajet_libre(descente, o, obstacles):
                continue
            transfert = self.transfert(q_depart, descente[0], o, obstacles)
            if transfert is None:
                continue
            return dict(prise=prise, haut=descente[0], descente=descente,
                        transfert=transfert, ouverture=o)
        return None

    def transfert(self, q_depart, q_arrivee, ouverture, obstacles):
        """Mouvement articulaire, pince vide, de q_depart à q_arrivee ; par un
        point haut si le trajet direct frôle une pièce. None si rien ne passe."""
        direct = articulaire(q_depart, q_arrivee)
        if not self.trajet_libre(direct, ouverture, obstacles):
            return direct
        # Par la verticale de l'arrivée, au-dessus de tout.
        p, _, _ = outil(q_arrivee, self.pince.verte)
        plus_haute = max([o[2] for o in obstacles], default=0.0)
        for montee in (0.04, 0.07, 0.10):
            z = max(p[2] + montee, plus_haute + SURVOL_M + 0.03)
            q_mi = None
            for incl in (90.0, 75.0, 60.0, 45.0):
                q_mi = resoudre(np.array([p[0], p[1], z]), incl, q_arrivee[4],
                                self.pince.verte, q_arrivee)
                if q_mi is not None and posture_valide(q_mi):
                    break
                q_mi = None
            if q_mi is None:
                continue
            # D'un trait, le coin arrondi ; sinon en deux temps (arrêt au
            # point haut).
            par = articulaire_par([q_depart, q_mi, q_arrivee])
            if not self.trajet_libre(par, ouverture, obstacles):
                return par
            un = articulaire(q_depart, q_mi)
            deux = articulaire(q_mi, q_arrivee)
            if not self.trajet_libre(un, ouverture, obstacles) \
                    and not self.trajet_libre(deux, ouverture, obstacles):
                return np.vstack([un, deux[1:]])
        return None

    def planifier_transport(self, q_prise, arrivee_xy, sommet, type_piece,
                            inclinaison, o_prise, o_tenue, obstacles,
                            plateau: bool = True, hauteur_libre: float = 0.0):
        """{"pose", "transport"} : la pièce tenue (tête serrée à `o_tenue`)
        de la prise (posture q_prise) à la pose, en une seule courbe ; None
        si impossible. `hauteur_libre` : hauteur des pièces sur le passage ;
        la pièce tenue est levée d'autant (plus SURVOL_PIECES_M) avant de
        passer, pour sauter par-dessus au lieu de les pousser."""
        point = self.pince.point_tenu(o_prise, o_tenue)
        roulis = q_prise[4]
        pose = self.pose(arrivee_xy, sommet, type_piece, inclinaison, point,
                         plateau=plateau, poser=True, roulis=roulis)
        if pose is None:
            return None
        tenue = (sommet, type_piece, point)
        contacts = self.contacts_tenue(q_prise, o_tenue, obstacles, tenue)
        if self.collision(pose.q, o_tenue, obstacles, tenue, contacts):
            return None
        depart, _, _ = outil(q_prise, point)
        # Plus haut point atteignable à la verticale de chaque bout (près de
        # la base, le poignet arrive vite en butée).
        plafond_depart = self._plafond(depart, inclinaison, point, q_prise)
        plafond_arrivee = self._plafond(pose.cible, inclinaison, point, pose.q)
        reference = max(depart[2], pose.cible[2])
        levee_min = hauteur_libre + SURVOL_PIECES_M if hauteur_libre else 0.0

        def essayer(sommets):
            """(transport, recul, lâcher) par ces sommets ; None si ça
            touche, False si ça passe mais que rien ne dégage la pince."""
            # Coins arrondis ; plus serrés si l'arrondi fait partir la pièce
            # en biais avant qu'elle ait passé une grande voisine.
            for rayon in RAYONS_ARRONDI_M:
                chemin = arrondie(sommets, rayon)
                if not self._chemin_tenue_libre(chemin, obstacles, tenue,
                                                contacts):
                    continue        # tri rapide, sans cinématique inverse
                transport = parcours(chemin, inclinaison,
                                     roulis, point, q_prise,
                                     VITESSE_TRANSPORT_M_S,
                                     ACCEL_TRANSPORT_M_S2)
                if transport is not None and not self.trajet_libre(
                        transport, o_tenue, obstacles, tenue,
                        contacts=contacts):
                    break
            else:
                return None
            for lacher in OUVERTURES_LACHER_DEG:
                if self.collision(pose.q, o_tenue + lacher, obstacles):
                    continue
                recul = self.planifier_recul(pose, o_tenue + lacher,
                                             obstacles)
                if recul is not None:
                    return transport, recul, lacher
            return False

        approche = pose.cible + np.array([0.0, 0.0, SONDE_HAUT_M])
        a = b = None
        for surelevation in SURELEVATIONS_M:
            if surelevation < levee_min and surelevation != SURELEVATIONS_M[-1]:
                continue
            z = reference + max(surelevation, levee_min)
            a = np.array([depart[0], depart[1], min(z, plafond_depart)])
            b = np.array([pose.cible[0], pose.cible[1],
                          min(z, plafond_arrivee)])
            r = essayer([depart, a, b, approche])
            if r is False:
                return None
            if r is not None:
                return dict(pose=pose, transport=r[0], recul=r[1],
                            lacher=r[2], hauteur=surelevation)
            if z > max(plafond_depart, plafond_arrivee):
                break            # plus haut, rien ne changerait
        if a is None:
            return None
        # Près de la base, le poignet ne monte la pièce que de 4 cm : une
        # grande voisine (dame, roi) peut rester plus haute, et le trajet
        # direct la frôler (fou c8 -> f5 à 24 mm de l'axe de la dame d8,
        # 16 décembre 2026). La pièce s'écarte d'abord d'elle à
        # l'horizontale, au départ ou à l'arrivée ; directions les plus
        # proches du trajet d'abord.
        vers = (b - a)[:2] / max(np.linalg.norm((b - a)[:2]), 1e-9)
        angles = np.radians(np.arange(0, 360, 45))
        directions = sorted((np.array([np.cos(t), np.sin(t), 0.0])
                             for t in angles), key=lambda d: -d[:2] @ vers)
        for d in directions:
            for sommets in ([depart, a, a + ECHAPPEE_M * d, b, approche],
                            [depart, a, b - ECHAPPEE_M * d, b, approche]):
                r = essayer(sommets)
                if r is False:
                    return None
                if r is not None:
                    return dict(pose=pose, transport=r[0], recul=r[1],
                                lacher=r[2], hauteur=surelevation)
        return None

    def _plafond(self, xyz, inclinaison, point, q) -> float:
        """Hauteur la plus haute (pas de 5 mm, 12 cm au plus) que `point`
        peut atteindre à la verticale de `xyz`, à cette inclinaison."""
        haut = xyz[2]
        for dz in np.arange(PAS_PLAFOND_M, 0.12 + 1e-9, PAS_PLAFOND_M):
            q = resoudre(np.array([xyz[0], xyz[1], xyz[2] + dz]), inclinaison,
                         q[4], point, q)
            if q is None or not posture_valide(q):
                break
            haut = xyz[2] + dz
        return haut

    def planifier_recul(self, pose, o_lache, obstacles):
        """Écarter le mors fixe de la tête, puis remonter : à la verticale,
        sinon penché (vers la base au loin, vers l'extérieur près d'elle)."""
        T = reperes(pose.q)[-1]
        a = pose.cible
        b = a + DECOLLEMENT_M * T[:3, 0]
        decolle = droite(a, b, pose.inclinaison, pose.q[4], pose.point,
                         pose.q, 0.02, 0.2)
        if decolle is None:
            b, decolle = a, pose.q[None, :]
        for penche, longueur in APPROCHES:
            fin = b + longueur * direction_d_approche(b, penche)
            recul = droite(b, fin, pose.inclinaison, pose.q[4], pose.point,
                           decolle[-1], VITESSE_RECUL_M_S, ACCEL_RECUL_M_S2)
            if recul is not None and not self.trajet_libre(recul, o_lache,
                                                           obstacles):
                return np.vstack([decolle, recul[1:]])
        return None

    # ------------------------------------------------------------------
    # Exécution
    # ------------------------------------------------------------------
    def consigne_voulue(self) -> np.ndarray:
        """La consigne actuelle, compensation retirée : là où le bras est
        censé être."""
        q = np.array(degres_vers_angles(self.asser.etat()["consigne_deg"]))
        q[:4] -= self.correction
        return q

    def angles_lus(self) -> np.ndarray:
        return np.array(self.bras.lire_positions())[:5]

    def jouer(self, trajectoire, surveiller=None, correction_fin=None) -> bool:
        """Joue une trajectoire, compensation d'affaissement comprise (menée
        de sa valeur actuelle à `correction_fin` le long du trajet), et
        attend sa fin. `surveiller(i)`, appelé pendant la lecture avec
        l'indice en cours, rend vrai pour tout arrêter : le bras est alors
        figé sur sa position RÉELLE (il cesse de pousser) et l'on rend False."""
        t = np.array(trajectoire, dtype=float)
        debut_c = self.correction.copy()
        fin_c = debut_c if correction_fin is None else np.asarray(correction_fin)
        poids = np.linspace(0.0, 1.0, len(t))[:, None]
        t[:, :4] += debut_c + poids * (fin_c - debut_c)
        self.correction = fin_c.copy()
        self.asser.jouer(t)
        debut = time.monotonic()
        limite = debut + len(t) * self.asser.dt + 5.0
        while self.asser.en_cours():
            if not self.asser._tourne:
                return False
            if surveiller is not None:
                i = min(int((time.monotonic() - debut) / self.asser.dt),
                        len(t) - 1)
                if surveiller(i):
                    self.asser.immobiliser()
                    self.correction = np.zeros(4)
                    return False
            if time.monotonic() > limite:
                self._dire("trajectoire trop longue : arrêt")
                self.asser.immobiliser()
                return False
            # Une lecture des codeurs par cycle au plus : le bus est partagé
            # avec la boucle d'asservissement.
            time.sleep(0.015 if surveiller is not None else 0.01)
        return self.asser._tourne

    def attendre_immobile(self, delai: float = 1.0) -> np.ndarray:
        """Attend que le bras RÉEL ne bouge plus (trois relevés de suite à
        moins de 0,1° l'un de l'autre) ; rend les angles lus (rad)."""
        fin = time.monotonic() + delai
        avant = self.bras.degres_servo(AXES_BRAS)
        calmes = 0
        while time.monotonic() < fin and calmes < 3:
            time.sleep(0.03)
            maintenant = self.bras.degres_servo(AXES_BRAS)
            bouge = max(abs(maintenant[s] - avant[s]) for s in AXES_BRAS)
            calmes = calmes + 1 if bouge < 0.1 else 0
            avant = maintenant
        return np.array(degres_vers_angles(avant))

    def affiner(self, q_voulu, iterations: int = 2) -> np.ndarray:
        """Amène le bras RÉEL sur q_voulu : on lit les codeurs et l'on reporte
        l'écart restant dans la consigne (affaissement sous le poids), jusqu'à
        TOLERANCE_ARTICULAIRE_DEG. Rend les derniers angles lus."""
        q = self.attendre_immobile()
        for _ in range(iterations):
            ecart = np.asarray(q_voulu)[:4] - q[:4]
            if np.degrees(np.abs(ecart)).max() < TOLERANCE_ARTICULAIRE_DEG:
                break
            self.correction = np.clip(self.correction + ecart,
                                      -np.radians(CORRECTION_MAX_DEG),
                                      np.radians(CORRECTION_MAX_DEG))
            consigne = np.array(q_voulu, dtype=float)
            consigne[:4] += self.correction
            self.asser.tenir(consigne)
            time.sleep(0.06)
            q = self.attendre_immobile()
        return q

    def _surveillance_contact(self, descente, point):
        """surveiller(i) pour la descente : vrai si le bout des mors reste
        au-dessus de sa consigne (retardée du temps de réponse du servo)."""
        z_voulu = np.array([outil(q, point)[0][2] for q in descente])
        fin = z_voulu[-1]
        releves = []

        def surveiller(i):
            k = max(0, i - RETARD_CYCLES)
            if z_voulu[k] - fin > SURVEILLANCE_M:
                return False
            z = outil(self.angles_lus(), point)[0][2]
            releves.append((i, round((z - z_voulu[k]) * 1000, 2)))
            return z - z_voulu[k] > CONTACT_M
        surveiller.releves = releves
        return surveiller

    def remonter(self, q_haut) -> bool:
        """Retour lent au-dessus de la pièce (après un contact ou un raté)."""
        depart = self.consigne_voulue()
        return self.jouer(articulaire(depart, q_haut, echelle=0.3))

    def aller_en_haut(self, plan) -> bool:
        """Transfert jusqu'au-dessus de la pièce, pince ouverte, affaissement
        compensé."""
        # Pince ouverte AVANT le transfert, pas pendant : pas d'appel de
        # courant de tous les moteurs à la fois (réponses de servo perdues).
        self.bras.ouvrir_pince(jusqu_a=PINCE_FERMEE + plan["ouverture"])
        self.asser.jouer(self._avec_correction(plan["transfert"]))
        if not self._attendre_trajectoire(plan["transfert"]):
            self._dire("transfert interrompu : "
                       f"{self.asser.motif_arret or 'délai dépassé'}")
            return False
        self.affiner(plan["haut"], iterations=2)
        return True

    def erreur_vue(self, image, modele):
        """Erreur (x, y) du bras vue par la caméra, pince immobile : où les
        capuchons sont vus, moins où le modèle les calcule pour les angles lus
        (moyenne des capuchons vus ; l'un cache souvent l'autre). None si
        aucun n'est vu."""
        from vision.detection import DetecteurCouleur
        from vision.etalonnage_3d import pixel_vers_point, point_vers_pixel
        q = self.attendre_immobile()
        ouverture = self.bras.degres_servo((AXE_PINCE,))[AXE_PINCE] \
            - PINCE_FERMEE
        T = reperes(q)[-1]
        calcules = {"pastille": T[:3, :3] @ self.pince.verte + T[:3, 3],
                    "rose": T[:3, :3] @ self.pince.bout_mobile(ouverture)
                    + T[:3, 3]}
        vus = []
        for couleur, p in calcules.items():
            u0, v0 = point_vers_pixel(*p, modele)
            taches = [c for c in DetecteurCouleur(couleur, surface_min=8)
                      .detecter_plusieurs(image)
                      if np.hypot(c.u - u0, c.v - v0) < RAYON_CAPUCHON_PX]
            if not taches:
                continue
            c = min(taches, key=lambda c: np.hypot(c.u - u0, c.v - v0))
            vus.append((c.aire, np.array(pixel_vers_point(
                c.u, c.v, p[2], modele))[:2] - p[:2]))
        # Le capuchon le plus entièrement visible (plus grande tache) fait
        # foi : le centre d'un capuchon en partie caché est faux.
        return max(vus, key=lambda v: v[0])[1] if vus else None

    def capuchons_vus(self, image, modele):
        """(vert, rose) en (x, y), pince immobile : le capuchon visible
        mesuré à la caméra, l'autre placé par la géométrie de la pince (rigide,
        ouverture lue). None si aucun n'est vu."""
        q = self.attendre_immobile()
        ouverture = self.bras.degres_servo((AXE_PINCE,))[AXE_PINCE] \
            - PINCE_FERMEE
        T = reperes(q)[-1]
        calc = {"pastille": T[:3, :3] @ self.pince.verte + T[:3, 3],
                "rose": T[:3, :3] @ self.pince.bout_mobile(ouverture)
                + T[:3, 3]}
        erreur = self.erreur_vue(image, modele)
        if erreur is None:
            return None
        return calc["pastille"][:2] + erreur, calc["rose"][:2] + erreur

    def prendre(self, plan, deja_en_haut: bool = False,
                verifier=None) -> dict:
        """Exécute une prise planifiée. Rend {"etat": "tenue" | "bloquee" |
        "vide" | "pas_centre" | "echec", "ouverture": ouverture de la tête
        serrée}. `verifier()` rend "ok" ou autre chose : la pince ne se
        ferme que sur "ok"."""
        prise, o = plan["prise"], plan["ouverture"]
        if not deja_en_haut and not self.aller_en_haut(plan):
            return dict(etat="echec")
        surveiller = self._surveillance_contact(plan["descente"], prise.point)
        if not self.jouer(plan["descente"], surveiller,
                          correction_fin=self.correction_en_bas):
            self._dire("descente arrêtée : un mors touche la pièce")
            self.journal.append(dict(contact=surveiller.releves[-8:]))
            self.remonter(plan["haut"])
            return dict(etat="bloquee")
        # Bras arrêté : un mors posé sur la tête le tient au-dessus de sa
        # consigne. À voir AVANT de compenser, qui appuierait davantage.
        q = self.attendre_immobile()
        dz = (outil(q, prise.point)[0][2] - prise.cible[2]) * 1000
        if dz > CONTACT_M * 1000:
            self._dire(f"mors posé sur la pièce ({dz:+.1f} mm) : pas de serrage")
            self.journal.append(dict(contact_arret_mm=round(dz, 2)))
            self.remonter(plan["haut"])
            return dict(etat="bloquee")
        q = self.affiner(prise.q, iterations=2)
        # Moyenne glissante : une prise un peu à part ne la déplace qu'à moitié.
        self.correction_en_bas = self.correction.copy() \
            if self.correction_en_bas is None \
            else (self.correction_en_bas + self.correction) / 2
        FICHIER_AFFAISSEMENT.write_text(json.dumps(dict(
            date=time.strftime("%Y-%m-%d %H:%M:%S"),
            note="compensation d'affaissement en bas des prises (degrés, "
                 "axes 1 à 4), appliquée pendant la descente",
            degres=np.round(np.degrees(self.correction_en_bas), 3).tolist()),
            indent=1), encoding="utf-8")
        p, _, _ = outil(q, prise.point)
        erreur = (p - prise.cible) * 1000
        self._dire(f"en place à {np.linalg.norm(erreur):.1f} mm "
                   f"({erreur[0]:+.1f}, {erreur[1]:+.1f}, {erreur[2]:+.1f})")
        self.journal.append(dict(erreur_prise_mm=np.round(erreur, 2).tolist(),
                                 descente=surveiller.releves[-6:]))
        # Photo juste avant de fermer : pièce entre les mors, sinon on ne
        # ferme pas. Pas de recentrage : la visée doit être juste du premier
        # coup (carte du bras) ; cette photo ne fait que garder d'une erreur
        # grossière.
        if verifier is not None and verifier() != "ok":
            self._dire("pièce pas centrée entre les mors : je ne ferme pas")
            self.remonter(plan["haut"])
            return dict(etat="pas_centre")
        atteint = self.bras.fermer_pince(serrage=SERRAGE_PIECE_DEG)
        tenue = float(atteint) - PINCE_FERMEE
        if tenue < PINCE_VIDE_DEG:
            self._dire("pince refermée sur rien")
            self.bras.ouvrir_pince(jusqu_a=PINCE_FERMEE + o)
            self.remonter(plan["haut"])
            return dict(etat="vide")
        self._dire(f"tête serrée à {self.pince.ecart(tenue) * 1000:.0f} mm "
                   f"({tenue:.1f}°)")
        return dict(etat="tenue", ouverture=tenue, q=q)

    def _avec_correction(self, trajectoire):
        t = np.array(trajectoire, dtype=float)
        t[:, :4] += self.correction
        return t

    def _attendre_trajectoire(self, trajectoire) -> bool:
        limite = time.monotonic() + len(trajectoire) * self.asser.dt + 5.0
        while self.asser.en_cours():
            if not self.asser._tourne or time.monotonic() > limite:
                return False
            time.sleep(0.01)
        return self.asser._tourne

    def transporter_et_poser(self, plan_transport, o_tenue, obstacles) -> str:
        """Pièce tenue : jusqu'à la pose, lâcher, se dégager. Rend « posee »,
        « perdue » (la pince s'est refermée en route) ou « echec »."""
        serre = self.bras.degres_servo((AXE_PINCE,))[AXE_PINCE]
        if not self.jouer(plan_transport["transport"]):
            return "echec"
        pose = plan_transport["pose"]
        maintenant = self.bras.degres_servo((AXE_PINCE,))[AXE_PINCE]
        if maintenant < serre - PERTE_DEG:
            self._dire(f"pince refermée de {serre - maintenant:.0f}° en route : "
                       "pièce perdue")
            return "perdue"
        contact = self.poser_au_contact(pose)
        q = self.attendre_immobile(0.5)
        p, _, _ = outil(q, pose.point)
        erreur = (p - pose.cible) * 1000
        self._dire(f"posée à {np.linalg.norm(erreur[:2]):.1f} mm à plat, "
                   f"{erreur[2]:+.1f} mm de la hauteur calculée "
                   f"({'au contact' if contact else 'sans contact senti'})")
        self.journal.append(dict(erreur_pose_mm=np.round(erreur, 2).tolist(),
                                 contact=contact,
                                 inclinaison=pose.inclinaison))
        if getattr(self, "avant_lacher", None) is not None:
            self.avant_lacher(pose)            # mesures (photo du pied)
        self.bras.ouvrir_pince(de=plan_transport["lacher"],
                               vitesse=VITESSE_PINCE_LACHER)
        # Recul repris d'où le bras s'est arrêté (quelques mm de la pose
        # calculée) ; à défaut, celui du plan.
        ici = Pose(pose.inclinaison, pose.point, p, q)
        recul = self.planifier_recul(
            ici, self.bras.degres_servo((AXE_PINCE,))[AXE_PINCE] - PINCE_FERMEE,
            obstacles)
        if recul is None:
            recul = plan_transport.get("recul")
        if recul is None or not self.jouer(recul):
            return "echec"
        return "posee"

    def poser_au_contact(self, pose) -> bool:
        """Pièce tenue, SONDE_HAUT_M au-dessus de sa pose : descente lente et
        continue jusqu'à POSE_SOUS_M sous la pose calculée ; le servo, souple,
        s'arrête sur le plateau et appuie à peine. Le contact ne se sent pas
        aux codeurs : en l'air, l'écart lu - consigne dérive de 3 à 6 mm
        pendant la descente (b3, a4, 17 décembre 2026), et le croire avait
        fait lâcher un pion 8 mm au-dessus de h4. Rend toujours False
        (contact non senti) ; le bras reste en bas."""
        q_prec = self.consigne_voulue()
        dz = SONDE_HAUT_M
        while dz >= -POSE_SOUS_M - 1e-9:
            cible = pose.cible + np.array([0.0, 0.0, dz])
            q = resoudre(cible, pose.inclinaison, pose.q[4], pose.point,
                         q_prec)
            if q is None:
                break
            consigne = np.array(q, dtype=float)
            consigne[:4] += self.correction
            self.asser.tenir(consigne)
            time.sleep(SONDE_PAS_M / VITESSE_POSE_M_S)
            q_prec = q
            dz -= SONDE_PAS_M
        lu = self.attendre_immobile(0.4)
        self.journal.append(dict(pose_finale_mm=round(
            (outil(lu, pose.point)[0][2] - pose.cible[2]) * 1000, 2)))
        return False

    def aller(self, q_arrivee, obstacles, correction_fin=None) -> bool:
        """Transfert pince vide jusqu'à q_arrivee (pose de repos...)."""
        ouverture = self.bras.degres_servo((AXE_PINCE,))[AXE_PINCE] \
            - PINCE_FERMEE
        trajet = self.transfert(self.consigne_voulue(), q_arrivee, ouverture,
                                obstacles)
        if trajet is None:
            self._dire("transfert : aucun passage sûr")
            return False
        return self.jouer(trajet, correction_fin=correction_fin)
