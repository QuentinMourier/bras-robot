"""Visuels du post LinkedIn, à partir des photos de post_linkedin/sources/.

    venv/bin/python -m post_linkedin.generer_images

Hors ligne : ni caméra ni bras (application en simulation). Les calculs sont
ceux du programme de jeu (apps.echecs, apps.partie) ; seul le dessin est
propre à ce script.
"""

import argparse
import json
from pathlib import Path

import chess
import cv2
import numpy as np

import vision.camera as VC


class _SansCamera:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, nom):
        return lambda *a, **k: None


VC.Camera = _SansCamera

from apps.suivi import Application  # noqa: E402
from apps.echecs import Echecs, Z_PLATEAU_M  # noqa: E402
import apps.partie as AP  # noqa: E402
from cinematique.jacobienne import reperes  # noqa: E402
from vision.etalonnage_3d import point_vers_pixel  # noqa: E402

ICI = Path(__file__).resolve().parent
SOURCES = ICI / "sources"
ECHELLE = 2          # agrandissement des recadrages (Lanczos)


def partie():
    app = Application(argparse.Namespace(
        couleur="bleu", simu=True, hauteur=0.05, port="/dev/ttyACM0",
        frequence=50.0, recul=0.015, lissage=0.45, vitesse=90.0))
    return AP.Partie(app, Echecs(app)), app.modele


def px(modele, x, y, z=Z_PLATEAU_M):
    u, v = point_vers_pixel(x, y, z, modele)
    return np.array([u, v])


def recadrer(image, x0, y0, x1, y1, echelle=ECHELLE):
    h, w = image.shape[:2]
    x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), w), \
        min(int(y1), h)
    return cv2.resize(image[y0:y1, x0:x1], None, fx=echelle, fy=echelle,
                      interpolation=cv2.INTER_LANCZOS4)


def texte(image, t, centre, taille=0.42):
    (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, taille, 1)
    org = (int(centre[0] - w / 2), int(centre[1] + h / 2))
    cv2.putText(image, t, org, cv2.FONT_HERSHEY_SIMPLEX, taille, (0, 0, 0), 3,
                cv2.LINE_AA)
    cv2.putText(image, t, org, cv2.FONT_HERSHEY_SIMPLEX, taille,
                (255, 255, 255), 1, cv2.LINE_AA)


def echiquier(p, modele):
    """La grille des 64 cases calée sur le damier, cases nommées."""
    image = cv2.imread(str(SOURCES / "depart.png"))
    calque = image.copy()
    coins = []
    for col in "abcdefgh":
        for rang in "12345678":
            nom = col + rang
            poly = np.array([px(modele, *s) for s in p.plateau.sommets(nom)])
            coins.append(poly)
            cv2.polylines(calque, [np.round(poly * 16).astype(np.int32)],
                          True, (255, 220, 0), 1, cv2.LINE_AA, shift=4)
    image = cv2.addWeighted(calque, 0.75, image, 0.25, 0)
    for col in "abcdefgh":
        for rang in "12345678":
            texte(image, col + rang, px(modele, *p.plateau.case(col + rang)))
    tous = np.vstack(coins)
    (x0, y0), (x1, y1) = tous.min(0) - 25, tous.max(0) + 25
    return recadrer(image, x0, y0 - 60, x1, y1)


def detection_coup(p, modele):
    """e2-e4 : avant, après, et les pixels changés là où le coup reconnu
    devait changer l'image (le coup est lu par Partie.coup_dessine)."""
    avant = cv2.imread(str(SOURCES / "e2e4_avant.png"))
    apres = cv2.imread(str(SOURCES / "e2e4_apres.png"))
    p.board = chess.Board()
    coup, gain, avance = p.coup_dessine(apres, avant)
    assert coup.uci() == "e2e4", coup
    lab = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2LAB),
                                      (5, 5), 0).astype(int)
    change = cv2.morphologyEx(
        (np.abs(lab(avant) - lab(apres)).sum(2) > AP.CHANGEMENT_PIXEL)
        .astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    d0 = p.jeu.dessin(p.pieces_dessin(p.board), apres.shape)
    b = p.board.copy()
    b.push(coup)
    d1 = p.jeu.dessin(p.pieces_dessin(b), apres.shape)
    prevu = d0 != d1
    vue = apres.copy()
    vue[change] = (0.4 * vue[change] + 0.6 * np.array([255, 0, 255])) \
        .astype(np.uint8)
    contours, _ = cv2.findContours(prevu.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vue, contours, -1, (0, 255, 0), 1, cv2.LINE_AA)
    for case in ("e2", "e4"):
        poly = np.array([px(modele, *s) for s in p.plateau.sommets(case)])
        cv2.polylines(vue, [np.round(poly * 16).astype(np.int32)], True,
                      (255, 220, 0), 1, cv2.LINE_AA, shift=4)
    zone = np.vstack([np.array([px(modele, *s) for s in p.plateau.sommets(c)])
                      for c in ("d1", "f1", "d5", "f5")])
    (x0, y0), (x1, y1) = zone.min(0) - 30, zone.max(0) + 30
    y0 -= 70
    panneaux = [recadrer(im, x0, y0, x1, y1) for im in (avant, apres, vue)]
    blanc = np.full((panneaux[0].shape[0], 12, 3), 255, np.uint8)
    return np.hstack([panneaux[0], blanc, panneaux[1], blanc, panneaux[2]]), \
        dict(coup=coup.uci(), gain=gain, avance=avance)


def pince(p, modele, nom):
    """Pince retrouvée sur l'image (Echecs.ajuster_pince) : contours des
    capuchons et du bas des doigts ajustés, segment vert-rose, et la croix
    jaune : le centre de la pièce mesuré avant la descente."""
    image = cv2.imread(str(SOURCES / f"pince_{nom}.png"))
    info = json.loads((SOURCES / f"pince_{nom}.json").read_text())
    q, o = np.asarray(info["q"]), info["ouverture"]
    decalage, part = p.jeu.ajuster_pince(image, q, o, p.manip.pince)
    d = p.jeu._dessin_pince(q, o, p.manip.pince, decalage, np.zeros(2),
                            image.shape[:2])
    vue = image.copy()
    for etiquette, couleur in ((1, (255, 255, 255)), (2, (255, 0, 255)),
                               (3, (0, 255, 0))):
        contours, _ = cv2.findContours((d == etiquette).astype(np.uint8),
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vue, contours, -1, couleur, 1, cv2.LINE_AA)
    T = reperes(q)[-1]
    vert = T[:3, :3] @ p.manip.pince.verte + T[:3, 3]
    rose = T[:3, :3] @ p.manip.pince.bout_mobile(o) + T[:3, 3]
    z = (vert[2] + rose[2]) / 2
    pv = px(modele, *(vert[:2] + decalage), z)
    pr = px(modele, *(rose[:2] + decalage), z)
    pc = px(modele, *info["xy_pion"], z)
    cv2.line(vue, tuple(np.round(pv).astype(int)),
             tuple(np.round(pr).astype(int)), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.drawMarker(vue, tuple(np.round(pc).astype(int)), (0, 255, 255),
                   cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
    c = (pv + pr) / 2
    return recadrer(vue, c[0] - 95, c[1] - 125, c[0] + 95, c[1] + 65, 3), \
        dict(decalage_mm=np.round(decalage * 1000, 1).tolist(),
             part=round(part, 2))


def schema():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    etapes = [
        ("Camera", "Pi Camera (imx708)\n1280×720"),
        ("Board", "OpenCV chessboard corners\n+ homography → 64 squares"),
        ("Move detection", "colour classes + drawn piece\nsilhouettes + before/after diff"),
        ("Stockfish", "python-chess UCI\n1 s, best feasible move"),
        ("Square → 3D", "calibrated camera model\n(1.97 mm cross-validated)"),
        ("Grasp", "exact IK (Newton, 4×4)\n+ collision checks"),
        ("Jaw check", "gripper fitted in the image:\nclose only if centred"),
        ("Place", "slow descent, release"),
    ]
    fig, ax = plt.subplots(figsize=(16, 3.2), dpi=200)
    ax.set_xlim(0, len(etapes) * 2)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, (titre, detail) in enumerate(etapes):
        x = i * 2 + 0.1
        ax.add_patch(plt.Rectangle((x, 0.35), 1.7, 1.3, fc="#f3f5f8",
                                   ec="#2b4c7e", lw=1.6))
        ax.text(x + 0.85, 1.38, titre, ha="center", va="center",
                fontsize=11, weight="bold", color="#1d2b44")
        ax.text(x + 0.85, 0.85, detail, ha="center", va="center", fontsize=8,
                color="#333333")
        if i < len(etapes) - 1:
            ax.annotate("", xy=(x + 1.95, 1.0), xytext=(x + 1.75, 1.0),
                        arrowprops=dict(arrowstyle="->", lw=1.6,
                                        color="#2b4c7e"))
    fig.tight_layout()
    chemin = ICI / "05_pipeline.png"
    fig.savefig(chemin, bbox_inches="tight", facecolor="white")
    return chemin


def main():
    p, modele = partie()
    sorties = {}
    cv2.imwrite(str(ICI / "01_echiquier_grille.png"), echiquier(p, modele))
    img, info = detection_coup(p, modele)
    cv2.imwrite(str(ICI / "02_detection_coup_e2e4.png"), img)
    sorties["coup"] = info
    for nom, fichier in (("b6", "03_pince_capuchons_visibles.png"),
                         ("h7", "04_pince_capuchons_caches.png")):
        img, info = pince(p, modele, nom)
        cv2.imwrite(str(ICI / fichier), img)
        sorties[nom] = info
    schema()
    print(json.dumps(sorties, indent=1, default=str))


if __name__ == "__main__":
    main()
