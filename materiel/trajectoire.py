"""Trajectoires calculées d'avance : des mouvements lisses, rapides et sûrs.

Le bras était mené par un générateur réactif (une vitesse bornée vers un but)
et chaque étape d'une saisie attendait la précédente : départ, freinage,
arrêt, plusieurs fois par coup. Ici, chaque mouvement est calculé en entier
avant de partir, échantillonné à la cadence de l'asservissement (50 Hz), puis
joué tel quel (Asservissement.jouer) :

  - `articulaire` : d'une posture à une autre, tous les axes ensemble, profil
    quintique (vitesse et accélération nulles aux deux bouts, à-coup borné) ;
  - `parcours` : la pince le long d'un chemin (segment droit, `bosse`) à
    inclinaison et roulis constants, même profil le long du chemin, une IK
    exacte par millimètre. Une pièce tenue reste ainsi droite tout du long.

La durée de chaque mouvement est la plus courte qui respecte les vitesses et
accélérations maximales, cartésiennes ET articulaires ; rien n'est laissé au
hasard d'un freinage.
"""

import numpy as np

from cinematique.ik_exacte import chemin

DT = 0.02                     # s, cadence de l'asservissement
# Pics du profil quintique s(t) = 10t³ - 15t⁴ + 6t⁵ : vitesse 1,875·L/T,
# accélération 5,7735·L/T².
PIC_VITESSE = 1.875
PIC_ACCEL = 5.7735
# Plafonds articulaires (base, épaule, coude, poignet, roulis). La « charge »
# que lit la surveillance (arrêt au-delà de 400 ‰) est la commande du moteur :
# elle croît avec la vitesse, rien ne touchant. Mesuré le 2 décembre 2026,
# transfert repos <-> au-dessus de e6, pic par axe : poignet 184-220 ‰ à
# 54 deg/s, 300-328 à 90, 372-404 à 120 (arrêt à 180) ; épaule 204 à 80 ;
# coude 260 à 90 ; base 32. Plafonds tenus sous ~330 ‰.
VITESSES_ARTICULAIRES_DEG_S = np.array([120.0, 80.0, 90.0, 90.0, 90.0])
ACCELS_ARTICULAIRES_DEG_S2 = np.array([300.0, 200.0, 250.0, 300.0, 300.0])
PAS_CHEMIN_M = 0.001


def _s(n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n + 1)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def duree(longueur: float, vitesse_max: float, accel_max: float) -> float:
    """Durée minimale d'un profil quintique de cette longueur."""
    if longueur <= 0:
        return 0.0
    return max(PIC_VITESSE * longueur / vitesse_max,
               np.sqrt(PIC_ACCEL * longueur / accel_max), 2 * DT)


def articulaire(depart, arrivee, echelle: float = 1.0) -> np.ndarray:
    """(n, 5) postures de `depart` à `arrivee`, tous les axes ensemble,
    profil quintique ; durée la plus courte qui respecte les plafonds de
    chaque axe, multipliés par `echelle` (< 1 : plus lent)."""
    depart, arrivee = np.asarray(depart, float), np.asarray(arrivee, float)
    ecarts = np.degrees(np.abs(arrivee - depart))
    temps = max(duree(e, v * echelle, a * echelle ** 2) for e, v, a in zip(
        ecarts, VITESSES_ARTICULAIRES_DEG_S, ACCELS_ARTICULAIRES_DEG_S2))
    n = max(1, int(np.ceil(temps / DT)))
    return depart + _s(n)[:, None] * (arrivee - depart)


def _echantillonner(grille, abscisses, duree_s: float) -> np.ndarray:
    """Postures à chaque cycle, profil quintique le long de l'abscisse."""
    n = max(1, int(np.ceil(duree_s / DT)))
    s = _s(n) * abscisses[-1]
    return np.stack([np.interp(s, abscisses, grille[:, j])
                     for j in range(grille.shape[1])], axis=1)


def _depassement(trajectoire) -> float:
    """Facteur de temps qu'il faudrait pour respecter les plafonds
    articulaires (1 ou moins : ils sont respectés)."""
    if len(trajectoire) < 3:
        return 0.0
    vitesses = np.degrees(np.diff(trajectoire, axis=0)) / DT
    # L'IK est interpolée linéairement entre des points distants de 1 mm :
    # la différence seconde brute a des pointes à chaque point de grille,
    # sans réalité physique (le servo lisse bien plus). Accélération estimée
    # sur la vitesse moyennée sur 0,1 s.
    noyau = np.ones(5) / 5
    lissees = np.stack([np.convolve(vitesses[:, j], noyau, mode="same")
                        for j in range(vitesses.shape[1])], axis=1)
    v = np.abs(vitesses).max(axis=0)
    a = np.abs(np.diff(lissees, axis=0)).max(axis=0) / DT
    return float(max((v / VITESSES_ARTICULAIRES_DEG_S).max(),
                     np.sqrt(a / ACCELS_ARTICULAIRES_DEG_S2).max()))


def parcours(points, inclinaison_deg: float, roulis: float, point_pince,
             q_depart, vitesse_m_s: float, accel_m_s2: float):
    """(n, 5) postures qui mènent `point_pince` le long de `points` (chemin
    échantillonné finement, PAS_CHEMIN_M), inclinaison et roulis constants ;
    None si un point est hors de portée, hors des butées, ou si la posture
    change de configuration en route."""
    points = np.asarray(points, float)
    grille = chemin(points, inclinaison_deg, roulis, point_pince, q_depart)
    if grille is None:
        return None
    abscisses = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if abscisses[-1] < 1e-6:
        return grille[:1].copy()
    temps = duree(abscisses[-1], vitesse_m_s, accel_m_s2)
    trajectoire = _echantillonner(grille, abscisses, temps)
    facteur = _depassement(trajectoire)
    if facteur > 1.0:
        trajectoire = _echantillonner(grille, abscisses, temps * facteur * 1.05)
    return trajectoire


def segment(depart, arrivee, pas: float = PAS_CHEMIN_M) -> np.ndarray:
    depart, arrivee = np.asarray(depart, float), np.asarray(arrivee, float)
    n = max(1, int(np.ceil(np.linalg.norm(arrivee - depart) / pas)))
    return depart + np.linspace(0.0, 1.0, n + 1)[:, None] * (arrivee - depart)


def droite(depart_xyz, arrivee_xyz, inclinaison_deg: float, roulis: float,
           point_pince, q_depart, vitesse_m_s: float, accel_m_s2: float):
    """La pince en ligne droite (voir `parcours`)."""
    return parcours(segment(depart_xyz, arrivee_xyz), inclinaison_deg, roulis,
                    point_pince, q_depart, vitesse_m_s, accel_m_s2)


def direction_d_approche(point, penche_deg: float) -> np.ndarray:
    """Vecteur unitaire vers le haut, penché de `penche_deg` vers l'extérieur
    (à l'opposé de la base ; négatif : vers la base). Près de la base, le
    poignet arrive en butée avant que la pince, tenue verticale, ait pu
    monter de 3 cm ; au loin, c'est la portée qui manque."""
    radial = np.array([point[0], point[1], 0.0])
    radial /= max(np.linalg.norm(radial), 1e-9)
    a = np.radians(penche_deg)
    return np.array([0.0, 0.0, np.cos(a)]) + np.sin(a) * radial


def arrondie(sommets, rayon: float, pas: float = PAS_CHEMIN_M) -> np.ndarray:
    """Points d'une polyligne dont chaque angle est arrondi (raccord de
    Bézier quadratique, coupé à `rayon` du sommet au plus, et jamais à plus
    de 45 % du segment) : la tangente ne saute nulle part, la pince passe
    les angles sans s'arrêter."""
    sommets = [np.asarray(v, float) for v in sommets]
    # Sommets confondus retirés.
    propres = [sommets[0]]
    for v in sommets[1:]:
        if np.linalg.norm(v - propres[-1]) > 1e-6:
            propres.append(v)
    if len(propres) == 1:
        return propres[0][None, :]
    morceaux = []
    debut = propres[0]
    for i in range(1, len(propres) - 1):
        avant, v, apres = propres[i - 1], propres[i], propres[i + 1]
        l1, l2 = np.linalg.norm(v - avant), np.linalg.norm(apres - v)
        c = min(rayon, 0.45 * l1, 0.45 * l2)
        a = v + (avant - v) / l1 * c
        b = v + (apres - v) / l2 * c
        morceaux.append(segment(debut, a, pas))
        n = max(2, int(np.ceil(2 * c / pas)))
        t = np.linspace(0.0, 1.0, n + 1)[:, None]
        morceaux.append((1 - t) ** 2 * a + 2 * (1 - t) * t * v + t ** 2 * b)
        debut = b
    morceaux.append(segment(debut, propres[-1], pas))
    points = np.vstack(morceaux)
    # Rééchantillonnés à pas constant le long du chemin.
    longueurs = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    garde = np.concatenate([[True], np.diff(longueurs) > 1e-9])
    points, longueurs = points[garde], longueurs[garde]
    n = max(1, int(np.ceil(longueurs[-1] / pas)))
    s = np.linspace(0.0, longueurs[-1], n + 1)
    return np.stack([np.interp(s, longueurs, points[:, j])
                     for j in range(points.shape[1])], axis=1)


def articulaire_par(postures, rayon_rad: float = 0.3) -> np.ndarray:
    """(n, 5) postures de la première à la dernière de `postures` en passant
    près des autres, sans s'arrêter : polyligne articulaire aux coins
    arrondis (`arrondie`), profil quintique le long du chemin, durée la plus
    courte qui respecte les plafonds de chaque axe."""
    chemin = arrondie(postures, rayon_rad, pas=np.radians(0.5))
    abscisses = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(chemin, axis=0), axis=1))])
    if abscisses[-1] < 1e-9:
        return chemin[:1].copy()
    courses = np.degrees(np.abs(np.diff(chemin, axis=0)).sum(axis=0))
    temps = max(duree(c, v, a) for c, v, a in zip(
        courses, VITESSES_ARTICULAIRES_DEG_S, ACCELS_ARTICULAIRES_DEG_S2))
    trajectoire = _echantillonner(chemin, abscisses, temps)
    facteur = _depassement(trajectoire)
    if facteur > 1.0:
        trajectoire = _echantillonner(chemin, abscisses, temps * facteur * 1.05)
    return trajectoire


def enchainer(*morceaux) -> np.ndarray:
    """Concatène des trajectoires dont chacune part où finit la précédente."""
    morceaux = [m for m in morceaux if m is not None and len(m)]
    suite = [morceaux[0]]
    for m in morceaux[1:]:
        suite.append(m[1:] if np.allclose(m[0], suite[-1][-1], atol=1e-6) else m)
    return np.vstack(suite)
