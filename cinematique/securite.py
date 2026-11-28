"""Vérifications de sécurité avant d'envoyer un mouvement au bras réel ou simulé."""

import numpy as np

from cinematique.ik import bras, angles_pour, position_de

SEUIL_ERREUR_MM = 5.0

# --- Zone de travail ---------------------------------------------------
#
# Les butées bornent chaque axe séparément, et c'est insuffisant : l'épaule a
# le droit d'aller jusqu'à +142°, assez pour basculer tout le bras par-dessus
# son socle. Le 28 novembre 2026, une cible fausse (une tache bleue sur le
# socle lui-même) a été acceptée par le filtre d'atteignabilité, et la saisie
# a envoyé le bras se retourner jusqu'au mur derrière lui — chaque axe dans
# ses butées.
#
# Deux règles, donc, qui portent sur la posture entière et non axe par axe.

# 1. Où la vision a le droit de proposer une cible : la zone couverte par
# l'étalonnage 3D (grille x 0,17-0,31, y -0,15-0,06), un peu élargie. Ailleurs
# le modèle de caméra est extrapolé, et le socle, ses gommettes et le mur
# sont dehors.
ZONE_X_M = (0.14, 0.34)
ZONE_Y_M = (-0.17, 0.09)

# 2. Aucun maillon derrière le socle, du côté du mur. Valeurs tirées des poses
# connues : en pose de repos le coude est à x = -0,045 m (bras replié, c'est
# normal), et sur les 69 poses de l'étalonnage le poignet ne descend jamais
# sous x = 0,046 m.
X_MINI_MAILLONS_M = {
    "elbow_flex": -0.06,
    "wrist_flex": 0.03,
    "wrist_roll": 0.03,
    "gripper_frame_joint": 0.03,
}

# 3. Rien sous la table. Le plancher de l'asservissement (2,5 cm) ne vaut que
# pour une cible cartésienne : par `viser_angles`, le coude en butée envoie la
# pince à z = -0,064 m. Le point de préhension de l'URDF est 2 cm devant le
# bout des mors (voir apps.suivi, ENFONCEMENT_M) et la pose de repos, posée
# sur la table, le met à z = -0,004 m : d'où un plancher sous zéro pour lui.
Z_MINI_MAILLONS_M = {
    "wrist_roll": 0.02,
    "gripper_frame_joint": -0.015,
}


def dans_zone(x: float, y: float) -> bool:
    """Vrai si (x, y) est dans la zone de travail, voir ZONE_X_M."""
    return ZONE_X_M[0] <= x <= ZONE_X_M[1] and ZONE_Y_M[0] <= y <= ZONE_Y_M[1]


def posture_sure(angles_5):
    """Aucun maillon derrière le socle ni sous la table ? -> (ok, motif).

    `angles_5` : les cinq angles moteurs (rad, repère URDF). Assez rapide
    (une cinématique directe) pour tourner à chaque cycle de l'asservissement.
    """
    reperes = bras.forward_kinematics(np.array([0.0, *angles_5, 0.0]),
                                      full_kinematics=True)
    for lien, repere in zip(bras.links, reperes):
        mini = X_MINI_MAILLONS_M.get(lien.name)
        if mini is not None and repere[0, 3] < mini:
            return False, (f"{lien.name} à x = {repere[0, 3]:+.3f} m, derrière "
                           f"le socle (mini {mini:+.3f})")
        mini = Z_MINI_MAILLONS_M.get(lien.name)
        if mini is not None and repere[2, 3] < mini:
            return False, (f"{lien.name} à z = {repere[2, 3]:+.3f} m, sous la "
                           f"table (mini {mini:+.3f})")
    return True, "OK"


def ik_est_valide(x: float, y: float, z: float, angles_initiaux=None):
    """Résout l'IK pour (x, y, z) et vérifie la convergence + les butées articulaires.

    Retourne (ok: bool, angles: np.ndarray, erreur_mm: float, message: str).
    """
    angles = angles_pour(x, y, z, angles_initiaux=angles_initiaux)
    atteint = position_de(angles)
    erreur_mm = float(np.linalg.norm(np.array([x, y, z]) - atteint) * 1000)

    if erreur_mm >= SEUIL_ERREUR_MM:
        return False, angles, erreur_mm, f"Convergence IK insuffisante ({erreur_mm:.1f} mm >= {SEUIL_ERREUR_MM} mm) : cible probablement hors de portée."

    for i, (angle, link) in enumerate(zip(angles, bras.links)):
        if link.joint_type == "fixed":
            continue
        bas, haut = link.bounds
        if not (bas <= angle <= haut):
            return False, angles, erreur_mm, f"Angle hors butée sur '{link.name}' : {angle:.3f} rad (bornes [{bas:.3f}, {haut:.3f}])"

    return True, angles, erreur_mm, "OK"


def interpoler(angles_depart, angles_arrivee, n_pas: int):
    """Découpe un mouvement en n_pas étapes linéaires entre deux jeux d'angles.

    Retourne une liste de n_pas + 1 vecteurs d'angles (départ inclus, arrivée incluse),
    à envoyer un par un aux servos pour un mouvement fluide plutôt qu'un saut brusque.
    """
    depart = np.array(angles_depart, dtype=float)
    arrivee = np.array(angles_arrivee, dtype=float)
    return [depart + (arrivee - depart) * t for t in np.linspace(0, 1, n_pas + 1)]


if __name__ == "__main__":
    ok, angles, erreur_mm, message = ik_est_valide(0.20, 0.05, 0.15)
    print(f"Valide: {ok} | erreur: {erreur_mm:.2f} mm | {message}")

    ok2, angles2, erreur_mm2, message2 = ik_est_valide(1.0, 1.0, 1.0)  # hors de portée
    print(f"Valide: {ok2} | erreur: {erreur_mm2:.2f} mm | {message2}")

    etapes = interpoler([0] * len(angles), angles, n_pas=5)
    print(f"{len(etapes)} étapes d'interpolation générées")
