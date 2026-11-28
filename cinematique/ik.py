"""Cinématique directe et inverse du SO-ARM101, à partir de l'URDF officiel.

La géométrie exacte vient de urdf/so101_new_calib.urdf, chargée par ikpy
(remplace l'ancienne approximation manuelle, cf. project_bras_robot_cinematique).
"""

import warnings
from pathlib import Path

import numpy as np
from ikpy.chain import Chain

URDF_PATH = Path(__file__).parent.parent / "urdf" / "so101_new_calib.urdf"

# ikpy suit automatiquement la branche gripper_frame_joint (point de préhension)
# plutôt que la branche "gripper" (mâchoire mobile) : c'est la bonne chaîne pour
# le positionnement, la mâchoire étant pilotée séparément (voir materiel/interface.py).
#
# Le chargement émet trois avertissements à chaque import, examinés et sans
# conséquence ici :
#   - « Joint gripper_frame_joint ... has an 'axis' attribute » : l'URDF officiel
#     déclare un axe sur un joint fixe, ce qui est hors spec ; ikpy l'ignore, et
#     c'est bien ce qu'on veut d'un joint fixe.
#   - « Link Base link / gripper_frame_joint ... set as active » : ikpy part d'un
#     masque où tout est actif, y compris ces deux liens fixes. On le remplace
#     juste en dessous par MASQUE_LIENS_ACTIFS, qui les désactive.
# On les tait ici plutôt qu'au lancement de chaque outil : les masquer au plus
# près de leur cause évite de cacher au passage des avertissements utiles.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=UserWarning, module="ikpy")
    bras = Chain.from_urdf_file(str(URDF_PATH))

# Les deux liens fixes (origine + point de préhension) ne sont pas des degrés de
# liberté : on les exclut des angles à faire varier pendant l'IK.
MASQUE_LIENS_ACTIFS = [
    False if link.joint_type == "fixed" else True for link in bras.links
]

# Le roulis du poignet est retiré de l'optimisation, bien qu'il soit un vrai
# degré de liberté.
#
# Motif : la cible d'une IK est ici un point (x, y, z), sans orientation. Or
# wrist_roll tourne l'outil autour de son propre axe et ne déplace le point de
# préhension que de ~1 cm : pour l'optimiseur, c'est un paramètre quasi libre,
# qu'il fixe donc arbitrairement. Mesuré le 5 septembre 2026 : trois cibles
# distantes de 1 cm donnent +161,5°, +55,9° et +160,8° de roulis, toutes à
# 0,00 mm de la cible. Le résultat est juste, mais le poignet fait un demi-tour
# entre deux points voisins.
#
# Conséquence concrète : `BrasServos.aller_angles` refusait la plupart des
# mouvements, l'écart sur l'axe 5 dépassant les ECART_MAX_DEG autorisés — le
# garde-fou faisait son travail, mais sur un symptôme.
#
# En le gelant, les cibles ci-dessus repassent à 0,00 mm d'erreur avec des
# écarts articulaires de 4 à 25°, sans changer de configuration. Les 4 axes
# restants suffisent largement à atteindre un point de l'espace.
#
# Le roulis n'est pas perdu pour autant : ikpy conserve la valeur fournie dans
# `initial_position`, donc il garde celle du bras et reste pilotable
# explicitement — comme la pince, déjà commandée à part du positionnement.
# C'est d'ailleurs par là qu'il faudra passer pour orienter la pince avant une
# saisie.
#
# (L'alternative essayée, `regularization_parameter`, a été écartée : elle coûte
# 18 à 27 mm de précision à 0,01, et jusqu'à 273 mm à 0,1, sans même stabiliser
# le roulis.)
INDICE_WRIST_ROLL = [l.name for l in bras.links].index("wrist_roll")
MASQUE_LIENS_ACTIFS[INDICE_WRIST_ROLL] = False

bras.active_links_mask = MASQUE_LIENS_ACTIFS

# ikpy fait de l'optimisation locale : partir toujours d'angles à zéro peut
# converger vers un mauvais minimum local sur certaines cibles pourtant
# atteignables (observé jusqu'à 72 mm d'erreur lors du benchmark). On limite
# ce risque avec plusieurs essais depuis des points de départ différents,
# et on s'arrête dès qu'un essai est assez précis (pas la peine de tous les
# faire à chaque fois).
N_ESSAIS_MULTI_DEPART = 6
SEUIL_ARRET_ANTICIPE_M = 0.001  # 1 mm : au-delà, pas la peine d'essayer un autre départ
_rng = np.random.default_rng()


def _borner(angles):
    """Ramène un vecteur d'angles dans les butées déclarées par l'URDF.

    La position réelle du bras peut les dépasser de un ou deux degrés : les
    courses mesurées à la main sur le bras monté sont un peu plus larges que
    celles du modèle (l'épaule va jusqu'à 101,6° pour 100° déclarés). Or
    scipy refuse un point de départ hors bornes. Comme ce n'est qu'un point de
    départ d'optimisation, le ramener dans les bornes est sans conséquence.
    """
    bornes = []
    for angle, link in zip(angles, bras.links):
        bas, haut = link.bounds
        if bas is not None:
            angle = max(bas, angle)
        if haut is not None:
            angle = min(haut, angle)
        bornes.append(angle)
    return np.array(bornes)


def _points_de_depart(angles_initiaux):
    """Construit la liste des vecteurs de départ à essayer pour l'IK, dans l'ordre :
    1. les angles initiaux fournis par l'appelant (souvent la position actuelle du
       bras : le meilleur départ possible, la cible n'étant généralement pas loin) ;
    2. tous les angles à zéro (le défaut historique) ;
    3. des tirages aléatoires dans les butées de chaque articulation, pour
       échapper aux minima locaux propres à la pose zéro.
    """
    departs = []
    if angles_initiaux is not None:
        departs.append(_borner(np.array(angles_initiaux, dtype=float)))
    departs.append(np.zeros(len(bras.links)))
    while len(departs) < N_ESSAIS_MULTI_DEPART:
        tirage = [0.0]
        for link in bras.links[1:-1]:
            bas, haut = link.bounds
            tirage.append(_rng.uniform(bas, haut))
        tirage.append(0.0)
        departs.append(np.array(tirage))

    # wrist_roll étant gelé (voir MASQUE_LIENS_ACTIFS), ikpy ne l'optimise plus
    # mais recopie tel quel ce que contient le point de départ. Or les départs
    # ci-dessus lui donnent une valeur aléatoire, et le départ à zéro lui donne
    # zéro : sans cette correction, on remplacerait un roulis arbitraire choisi
    # par l'optimiseur par un roulis arbitraire choisi au tirage — voire on
    # ramènerait le poignet à zéro à chaque mouvement.
    #
    # On impose donc à tous les départs le roulis actuel du bras : l'IK le
    # laisse alors strictement où il est.
    roulis = (float(angles_initiaux[INDICE_WRIST_ROLL])
              if angles_initiaux is not None else 0.0)
    for depart in departs:
        depart[INDICE_WRIST_ROLL] = roulis
    return departs


def angles_pour(x: float, y: float, z: float, angles_initiaux=None) -> np.ndarray:
    """Cinématique inverse : position cible (x, y, z) en mètres -> angles des 5 servos (rad).

    Essaie plusieurs points de départ (voir _points_de_depart) et retourne la
    meilleure solution trouvée, pour limiter le risque de mauvaise convergence.
    Retourne le vecteur complet des liens ikpy (avec des 0 aux liens fixes) ;
    utiliser angles_utiles(...) pour les 5 angles moteurs utiles.
    """
    cible = np.array([x, y, z])
    meilleure_solution, meilleure_erreur = None, np.inf

    for depart in _points_de_depart(angles_initiaux):
        solution = bras.inverse_kinematics(cible, initial_position=depart)
        erreur = np.linalg.norm(bras.forward_kinematics(solution)[:3, 3] - cible)
        if erreur < meilleure_erreur:
            meilleure_solution, meilleure_erreur = solution, erreur
        if meilleure_erreur < SEUIL_ARRET_ANTICIPE_M:
            break

    return meilleure_solution


def position_de(angles) -> np.ndarray:
    """Cinématique directe : angles (vecteur complet ikpy) -> position (x, y, z) atteinte."""
    return bras.forward_kinematics(angles)[:3, 3]


# --- Approche par le dessus -------------------------------------------
#
# Par défaut, l'IK ne contraint que la position : l'angle d'abordage de la
# pince (horizontal, par le dessus, de biais...) sort au hasard de ce que
# l'optimiseur trouve. Pour un objet haut et fin, ça pousse l'objet au lieu
# de le pincer (observé le 23 octobre 2026 sur un paquet de mouchoirs de
# poche debout). Une approche par le dessus est mécaniquement plus sûre pour
# ce genre d'objet.
#
# ikpy sait viser une orientation d'axe (orientation_mode="Z" contraint
# l'axe Z du repère de préhension, qui est l'axe d'approche — voir
# `cinematique.orientation`), en laissant le roulis libre, exactement comme
# le découpage déjà en place entre position (ici) et roulis (orientation.py).
#
# Mesuré sur ce bras : viser la verticale pure (90°) sature `wrist_flex` à sa
# butée URDF (±95°, cohérente avec la butée mesurée à la main) et coûte
# jusqu'à 47 mm d'erreur de position selon l'endroit visé. Viser 70° depuis
# l'horizontale reste loin de cette butée et retombe à quelques mm d'erreur,
# tout en restant une approche nettement plongeante. 70° est donc le réglage
# par défaut, pas 90°.
ANGLE_APPROCHE_PAR_DESSUS_DEG = 70.0


def direction_approche_par_dessus(x: float, y: float,
                                  angle_deg: float = ANGLE_APPROCHE_PAR_DESSUS_DEG
                                  ) -> np.ndarray:
    """Vecteur unitaire d'approche, incliné vers le bas au-dessus de (x, y).

    Dans le plan vertical contenant la cible et la base du bras : `angle_deg`
    est l'inclinaison depuis l'horizontale (90° = vertical pur, voir le
    commentaire ci-dessus sur ses limites).
    """
    horizontale = np.array([x, y, 0.0])
    norme = np.linalg.norm(horizontale)
    horizontale = horizontale / norme if norme > 1e-9 else np.array([1.0, 0.0, 0.0])
    a = np.radians(angle_deg)
    direction = np.cos(a) * horizontale + np.array([0.0, 0.0, -np.sin(a)])
    return direction / np.linalg.norm(direction)


def angles_pour_oriente(x: float, y: float, z: float, direction_approche,
                        angles_initiaux=None,
                        essais: int = N_ESSAIS_MULTI_DEPART) -> np.ndarray:
    """Comme `angles_pour`, mais contraint aussi l'axe d'approche de la pince.

    `direction_approche` est un vecteur unitaire du monde (voir
    `direction_approche_par_dessus`). Le roulis reste libre : il est gelé par
    MASQUE_LIENS_ACTIFS comme pour `angles_pour`, à régler ensuite avec
    `cinematique.orientation.roulis_pour_aligner`.

    Contrairement à `angles_pour`, l'erreur de position n'est pas toujours
    proche de zéro : position et orientation sont deux cibles conjointes pour
    4 articulations utiles (le roulis étant gelé), donc le système est
    légèrement surcontraint. Retourne la meilleure solution trouvée ; appeler
    `position_de` sur le résultat pour connaître l'erreur réellement obtenue.

    Surcontraint, le système n'atteint presque jamais le seuil d'arrêt
    anticipé : les six départs sont alors tous essayés. Avec un bon
    `angles_initiaux`, `essais=1` suffit — et planifier une saisie passe de
    ~100 résolutions (1 s) à une quinzaine.
    """
    cible = np.array([x, y, z])
    direction_approche = np.asarray(direction_approche, dtype=float)
    direction_approche = direction_approche / np.linalg.norm(direction_approche)
    meilleure_solution, meilleure_erreur = None, np.inf

    for depart in _points_de_depart(angles_initiaux)[:essais]:
        solution = bras.inverse_kinematics(
            cible, target_orientation=direction_approche,
            orientation_mode="Z", initial_position=depart)
        erreur = np.linalg.norm(bras.forward_kinematics(solution)[:3, 3] - cible)
        if erreur < meilleure_erreur:
            meilleure_solution, meilleure_erreur = solution, erreur
        if meilleure_erreur < SEUIL_ARRET_ANTICIPE_M:
            break

    return meilleure_solution


# --- Conversions entre le vecteur complet ikpy (7 valeurs, liens fixes inclus)
# et les 5 angles moteurs utiles (shoulder_pan, shoulder_lift, elbow_flex,
# wrist_flex, wrist_roll) manipulés par materiel.interface.Bras. ---

def vecteur_complet(angles_5) -> np.ndarray:
    """5 angles moteurs -> vecteur ikpy complet (0 aux liens fixes, indices 0 et 6)."""
    return np.array([0.0, *angles_5, 0.0])


def angles_utiles(vecteur_complet_ikpy) -> np.ndarray:
    """Vecteur ikpy complet -> 5 angles moteurs utiles (retire les liens fixes)."""
    return np.array(vecteur_complet_ikpy[1:6])


if __name__ == "__main__":
    cible = [0.20, 0.05, 0.15]
    sol = angles_pour(*cible)
    atteint = position_de(sol)
    erreur_mm = np.linalg.norm(np.array(cible) - atteint) * 1000
    print("Angles (rad) :", np.round(sol, 4))
    print("Position atteinte :", np.round(atteint, 4))
    print(f"Erreur : {erreur_mm:.2f} mm")
