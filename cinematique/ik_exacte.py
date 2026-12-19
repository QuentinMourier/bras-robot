"""Cinématique inverse exacte pour la saisie par le dessus.

Pourquoi un autre solveur
-------------------------
`cinematique.ik.angles_pour_oriente` demande à ikpy une position ET un axe
d'approche complet : cinq contraintes pour quatre axes utiles (le roulis est
fixé à part). Le système est surcontraint, l'optimiseur transige, et la
position sort fausse de 5 à 15 mm — erreur que `apps.suivi` acceptait jusqu'à
15 mm et qui suffisait à poser un mors sur la tête d'une pièce.

Or l'axe d'approche de la pince est parallèle à l'axe du roulis, donc toujours
dans le plan vertical du bras : seule son INCLINAISON est libre. Position
(3 contraintes) + inclinaison (1) = 4 contraintes pour 4 axes (base, épaule,
coude, poignet) : le système est carré, et Newton le résout exactement
(1e-9 m) en quelques itérations, en moins d'une milliseconde.

Le point positionné est un point quelconque du repère de la pince (le bout
du mors fixe, où est collée la pastille verte, ou le milieu des mors) : on le
donne une fois, au lieu de décaler la cible à tâtons.
"""

import numpy as np

from cinematique.jacobienne import _FIXES, _MOBILES, reperes
from cinematique.securite import posture_sure
from materiel.etalonnage import (AXES_BRAS, LIMITES_DEG, degres_vers_angles,
                                 urdf_vers_servo)

TOLERANCE_M = 1e-6
ITERATIONS_MAX = 30
PAS_MAX_RAD = np.radians(15.0)

# Posture de saisie type (degrés servo) : point de départ de Newton quand on
# n'en a pas de meilleur. Relevée sur une saisie réussie (28 novembre 2026).
POSTURE_TYPE_DEG = {1: 0.0, 2: 88.0, 3: -92.0, 4: 72.0, 5: 0.0}


def outil(angles, point_pince):
    """(position du point, axe d'approche, repères) pour 5 angles (rad)."""
    suite = reperes(angles)
    T = suite[-1]
    return T[:3, :3] @ point_pince + T[:3, 3], T[:3, 2], suite


def inclinaison(axe) -> float:
    """Inclinaison (degrés) d'un axe d'approche : 90 = vertical vers le bas."""
    return float(np.degrees(np.arcsin(np.clip(-axe[2], -1.0, 1.0))))


def _vectoriel(u, v):
    # np.cross est dix fois plus lent sur des vecteurs de trois composantes.
    return np.array([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                     u[0] * v[1] - u[1] * v[0]])


def _jacobienne(suite, p, a):
    """d(position)/dq et d(axe)/dq pour les quatre axes de positionnement."""
    Jp, Ja = np.zeros((3, 4)), np.zeros((3, 4))
    for j in range(4):
        i = _MOBILES[j]
        avant = suite[i] @ _FIXES[i]
        z, o = avant[:3, 2], avant[:3, 3]
        Jp[:, j] = _vectoriel(z, p - o)
        Ja[:, j] = _vectoriel(z, a)
    return Jp, Ja


def dans_les_butees(angles, marge_deg: float = 0.0) -> bool:
    for sid, angle in zip(AXES_BRAS, angles):
        bas, haut = LIMITES_DEG[sid]
        if not bas + marge_deg <= urdf_vers_servo(sid, angle) <= haut - marge_deg:
            return False
    return True


def resoudre(cible, inclinaison_deg: float, roulis: float, point_pince,
             depart=None):
    """Angles (5, rad) qui placent `point_pince` (repère de la pince) en
    `cible` (repère du bras), l'axe d'approche incliné de `inclinaison_deg`
    sous l'horizontale et pointant vers l'extérieur ; None si impossible
    (hors de portée, ou Newton qui ne converge pas).

    Part de `depart` (la posture voisine, pour rester dans la même
    configuration), et à défaut de la posture de saisie type : depuis la
    pose de repos, pince dressée, Newton ne converge pas.

    Ne vérifie ni les butées ni la posture : voir `posture_valide`.
    """
    cible = np.asarray(cible, dtype=float)
    type_ = np.array(degres_vers_angles(POSTURE_TYPE_DEG))
    type_[0] = np.arctan2(cible[1], cible[0])
    premiere = None
    for essai in ((depart, type_) if depart is not None else (type_,)):
        q = _newton(cible, inclinaison_deg, roulis,
                    np.asarray(point_pince, dtype=float), essai)
        if q is None:
            continue
        # Depuis une posture lointaine (le repos, pince dressée), Newton peut
        # converger vers une posture interdite alors qu'une bonne existe.
        if posture_valide(q):
            return q
        premiere = q if premiere is None else premiere
    return premiere


def _newton(cible, inclinaison_deg, roulis, point_pince, depart):
    q = np.array(depart, dtype=float)
    q[4] = roulis
    sin_voulu = np.sin(np.radians(inclinaison_deg))
    for _ in range(ITERATIONS_MAX):
        p, a, suite = outil(q, point_pince)
        residu = np.append(p - cible, -a[2] - sin_voulu)
        if np.linalg.norm(residu[:3]) < TOLERANCE_M and abs(residu[3]) < 1e-7:
            # Axe vers l'extérieur (sinon : poignet replié par-dessus).
            radial = cible[:2] / max(np.linalg.norm(cible[:2]), 1e-9)
            if inclinaison_deg < 89.5 and a[:2] @ radial < 0:
                return None
            return q
        Jp, Ja = _jacobienne(suite, p, a)
        J = np.vstack([Jp, -Ja[2]])
        try:
            dq = -np.linalg.solve(J, residu)
        except np.linalg.LinAlgError:
            dq = -np.linalg.lstsq(J, residu, rcond=None)[0]
        plus_grand = np.abs(dq).max()
        if plus_grand > PAS_MAX_RAD:
            dq *= PAS_MAX_RAD / plus_grand
        q[:4] += dq
        if not np.all(np.isfinite(q)):
            return None
    return None


def posture_valide(angles, marge_deg: float = 1.0) -> bool:
    """Dans les butées (à `marge_deg` près) et sans maillon derrière le socle
    ni sous la table."""
    return angles is not None and dans_les_butees(angles, marge_deg) \
        and posture_sure(angles)[0]


# Le long d'un chemin, d'un point au suivant (1 à 2 mm), aucun axe ne doit
# sauter de plus que ça : sinon Newton a basculé dans une autre configuration
# du bras (coude retourné), et la « trajectoire » serait un saut.
SAUT_MAX_DEG = 6.0


def chemin(points, inclinaison_deg: float, roulis: float, point_pince,
           q_depart):
    """Postures (n, 5) pour une suite de points rapprochés (même inclinaison,
    même roulis) ; None si un point est impossible, hors des butées, ou si
    la posture saute d'un point au suivant."""
    postures, q = [], q_depart
    for point in points:
        suivant = resoudre(point, inclinaison_deg, roulis, point_pince, q)
        if suivant is None or not posture_valide(suivant):
            return None
        if q is not None and np.degrees(
                np.abs(suivant[:4] - np.asarray(q)[:4])).max() > SAUT_MAX_DEG:
            return None
        postures.append(suivant)
        q = suivant
    return np.array(postures)


def ligne(depart, arrivee, inclinaison_deg: float, roulis: float,
          point_pince, q_depart, pas_m: float = 0.002):
    """Postures le long du segment droit `depart` -> `arrivee` (même
    inclinaison, même roulis), une tous les `pas_m` ; None si impossible."""
    depart, arrivee = np.asarray(depart, float), np.asarray(arrivee, float)
    n = max(1, int(np.ceil(np.linalg.norm(arrivee - depart) / pas_m)))
    points = depart + np.linspace(0.0, 1.0, n + 1)[:, None] * (arrivee - depart)
    return chemin(points, inclinaison_deg, roulis, point_pince, q_depart)


if __name__ == "__main__":
    import time

    rng = np.random.default_rng(1)
    pastille = np.array([0.00209, -0.00045, -0.00496])
    from materiel.etalonnage import servo_vers_urdf
    roulis = servo_vers_urdf(5, -4.74 + 90.0)
    reussis, temps, pires = 0, [], 0.0
    for _ in range(300):
        x, y = rng.uniform(0.12, 0.40), rng.uniform(-0.17, 0.14)
        z = rng.uniform(0.02, 0.10)
        theta = rng.choice([90.0, 80.0, 70.0, 60.0, 45.0, 30.0])
        t0 = time.perf_counter()
        q = resoudre((x, y, z), theta, roulis, pastille)
        temps.append(time.perf_counter() - t0)
        if q is not None:
            p, a, _ = outil(q, pastille)
            pires = max(pires, np.linalg.norm(p - (x, y, z)))
            assert abs(-a[2] - np.sin(np.radians(theta))) < 1e-6
            reussis += 1
    print(f"{reussis}/300 résolus ; erreur max {pires * 1e9:.1f} nm ; "
          f"{np.median(temps) * 1000:.2f} ms en médiane, "
          f"{max(temps) * 1000:.1f} ms au pire")
