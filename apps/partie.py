"""Partie d'échecs contre le bras, sans intervention extérieure.

    python -m apps.partie --calibrer     # une fois, jeu complet en place
    python -m apps.partie                # jouer (le bras a les blancs)

Le bras joue les blancs, rangées 1 et 2, loin de sa base : ce sont celles
qu'il atteint toutes ; les rangées 7 et 8, collées à sa base, lui sont presque
toutes interdites (levée impossible au-dessus des autres pièces). Tu joues les
noirs, de ton côté du bras.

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

Calibrage (--calibrer), tout par OpenCV, jeu complet en place :
  - grille du damier : le calage enregistré (plateau.json, damier scotché) ;
  - hauteur de chaque type de pièce, mesurée sur la position de départ ;
  - emplacements du cimetière atteignables ;
  - pour chaque case et chaque type de pièce, les inclinaisons d'approche
    possibles (le plus long : calculé une fois, gardé dans partie.json).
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

from apps.echecs import Echecs, PROCHE_CASE_M, calage_enregistre
from apps.suivi import Application
from materiel.approche import aller_au_repos_asservi
from vision.etalonnage_3d import point_vers_pixel

FICHIER = Path(__file__).resolve().parent.parent / "partie.json"

# Hauteurs par défaut (m), relevées le 2 décembre 2026 sur les noirs : pion
# 2,6-2,9, cavalier 3,4, tour 3,9, fou 4,8, dame 5,2, roi 6,2. Le calibrage
# les remplace par ce qu'il mesure.
HAUTEURS_DEFAUT = {"P": 0.028, "N": 0.034, "R": 0.039, "B": 0.048,
                   "Q": 0.052, "K": 0.062}
DEGAGEMENT_M = 0.01           # le pied de la pièce tenue passe au-dessus

# Cimetière : seuls ces points hors du damier sont atteignables (calcul du
# 2 décembre 2026 : au-delà des colonnes H et A, vers x = 0,28-0,32 m ; la
# rotation de la base, bornée par la multiprise et les câbles, interdit le
# reste).
# Espacés de 3,5 cm (socles de 2,5 à 3 cm) ; plus loin du damier, rien ne passe.
CIMETIERE_CANDIDATS = [(0.255, -0.20), (0.29, -0.20), (0.325, -0.20),
                       (0.29, 0.18), (0.325, 0.18)]
RAYON_CIMETIERE_M = 0.02

# Détection du coup adverse.
PERIODE_S = 0.25
# Main au-dessus du damier : la case qui change le plus d'une image à l'autre
# dépasse AGITATION (bruit mesuré entre deux images fixes : 1,9 au plus ; une
# pièce déplacée : 17 à 26 sur ses cases, 2 décembre 2026).
AGITATION = 8.0
CALME_S = 1.5                 # image stable aussi longtemps : main partie
CHANGEMENT_MIN = 12.0         # une case qui a vraiment changé
MARGE_COUP = 1.25             # le meilleur coup doit dominer le second
HAUTEUR_COLONNE_M = 0.04      # zone d'image d'une case : sa base et au-dessus

TEMPS_MOTEUR_S = 1.0
COUPS_CANDIDATS = 8


def taper(invite: str = "") -> str:
    """Lecture clavier bloquante."""
    if invite:
        print(invite, end="", flush=True)
    return sys.stdin.readline().strip()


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
        self.hauteurs = {**HAUTEURS_DEFAUT, **self.donnees.get("hauteurs", {})}
        self.cimetiere = [tuple(p) for p in
                          self.donnees.get("cimetiere", CIMETIERE_CANDIDATS)]
        self.occupes = 0
        self.angles = self.donnees.get("angles", {})
        self.board = chess.Board()
        self.temps = TEMPS_MOTEUR_S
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
        self.donnees.update(hauteurs=self.hauteurs, cimetiere=self.cimetiere,
                            angles=self.angles,
                            date=time.strftime("%Y-%m-%d %H:%M:%S"))
        FICHIER.write_text(json.dumps(self.donnees, indent=1) + "\n",
                           encoding="utf-8")

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------
    def repos(self) -> None:
        """Pince dressée au-dessus du socle : hors du champ de la caméra."""
        aller_au_repos_asservi(self.app.asser)
        self.app._attendre_immobile()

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

    def deviner(self, changes: dict):
        """(meilleur coup légal, sa note, celle du second)."""
        notes = []
        for coup in self.board.legal_moves:
            if coup.promotion not in (None, chess.QUEEN):
                continue
            # Chaque case du coup rapporte son changement moins un seuil :
            # une case qui aurait dû changer et n'a pas bougé coûte, une case
            # de plus qui a vraiment changé (roque, en passant) rapporte. Une
            # moyenne faisait préférer h8g8 au petit roque.
            cases = self.cases_du_coup(self.board, coup)
            notes.append((sum(changes[c] - CHANGEMENT_MIN / 2
                              for c in cases), coup))
        notes.sort(key=lambda n: n[0], reverse=True)
        second = notes[1][0] if len(notes) > 1 else 0.0
        return notes[0][1], notes[0][0], second

    def attendre_coup(self, reference):
        """Le coup joué par l'adversaire, vu par la caméra ou tapé."""
        print("\n  À toi (noirs). Joue ton coup ; ou tape-le (ex. e7e5).")
        precedente = self.photo()
        agite, calme_depuis = False, None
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
                continue
            calme_depuis = calme_depuis or time.monotonic()
            if time.monotonic() - calme_depuis < CALME_S:
                continue
            # Main partie, image stable : qu'est-ce qui a changé ?
            changes = self.changements(reference, self.photo())
            if max(changes.values()) < CHANGEMENT_MIN:
                agite = False          # passage de main sans coup
                continue
            coup, note, second = self.deviner(changes)
            if note > 0 and note >= MARGE_COUP * max(second, 1e-6):
                print(f"  vu : {self.board.san(coup)} ({coup.uci()})")
                return coup
            print(f"  coup incertain (meilleur : {coup.uci()}). Tape-le, ou "
                  "Entrée pour l'accepter :")
            texte = taper()
            if texte == "":
                return coup
            coup = self._coup_tape(texte)
            if coup is not None:
                return coup
            agite = False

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
    def _angles(self, case: str, type_piece: str) -> list:
        """Inclinaisons possibles pour cette pièce sur cette case (calibrées,
        sinon calculées et retenues)."""
        cle = self.angles.setdefault(case, {})
        if type_piece not in cle:
            self._regler_levee()
            with contextlib.redirect_stdout(io.StringIO()):
                cle[type_piece] = self.jeu.angles_possibles(
                    self.plateau.case(case), self.hauteurs[type_piece])
            self._enregistrer()
        return cle[type_piece]

    def _angles_point(self, point, type_piece: str) -> list:
        with contextlib.redirect_stdout(io.StringIO()):
            return self.jeu.angles_possibles(point, self.hauteurs[type_piece])

    def _regler_levee(self) -> None:
        """Lever au-dessus de la plus haute pièce restante."""
        haute = max(self.hauteurs[p.symbol().upper()]
                    for p in self.board.piece_map().values())
        levee = haute + DEGAGEMENT_M
        self.app.hauteurs_levee = (levee + 0.02, levee + 0.01, levee)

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

    def _angles_cimetiere(self, type_piece: str) -> list:
        if self.occupes >= len(self.cimetiere):
            return []
        cle = f"cimetière {self.occupes}"
        self.angles.setdefault(cle, {})
        if type_piece not in self.angles[cle]:
            self._regler_levee()
            self.angles[cle][type_piece] = self._angles_point(
                self.cimetiere[self.occupes], type_piece)
            self._enregistrer()
        return self.angles[cle][type_piece]

    def trajet(self, depart, arrivee, type_piece):
        """[(de, vers, angle)] : le déplacement, en deux temps par une case
        libre si départ et arrivée n'ont aucune inclinaison commune (la pièce
        tourne avec la pince : posée à un autre angle que celui de sa saisie,
        elle tombe). None si impossible."""
        au_depart = self._angles(depart, type_piece)
        a_l_arrivee = self._angles_cimetiere(type_piece) \
            if arrivee == "cimetière" else self._angles(arrivee, type_piece)
        communs = [a for a in au_depart if a in a_l_arrivee]
        if communs:
            return [(depart, arrivee, communs[0])]
        if not au_depart or not a_l_arrivee:
            return None
        libres = [chess.square_name(c) for c in chess.SQUARES
                  if self.board.piece_at(c) is None]
        vers = self.plateau.case(depart) if arrivee == "cimetière" \
            else self.plateau.case(arrivee)
        milieu = (self.plateau.case(depart) + vers) / 2
        libres.sort(key=lambda n: np.linalg.norm(self.plateau.case(n) - milieu))
        for relais in libres:
            ici = self._angles(relais, type_piece)
            un = [a for a in au_depart if a in ici]
            deux = [a for a in a_l_arrivee if a in ici]
            if un and deux:
                return [(depart, relais, un[0]), (relais, arrivee, deux[0])]
        return None

    def faisable(self, coup) -> bool:
        return all(self.trajet(d, a, t) is not None
                   for d, a, t in self.etapes(coup))

    def _position_reelle(self, image, case: str):
        """Le pied de la pièce sur `case`, vu dans `image` ; le centre de la
        case à défaut (pièces serrées, masques fondus)."""
        centre = self.plateau.case(case)
        if image is None:
            return centre
        proches = [p for p in self.jeu.pieces(image)
                   if np.hypot(p.x - centre[0], p.y - centre[1]) < 0.02]
        if not proches:
            return centre
        p = min(proches, key=lambda p: np.hypot(p.x - centre[0],
                                                p.y - centre[1]))
        return np.array([p.x, p.y])

    def jouer_bras(self, coup, image) -> None:
        print(f"\n  Le bras joue {self.board.san(coup)} ({coup.uci()})")
        self._regler_levee()
        self.jeu.tournee.observer()
        for depart, arrivee, type_piece in self.etapes(coup):
            trajet = self.trajet(depart, arrivee, type_piece) or []
            fait = bool(trajet)
            for i, (de, vers, angle) in enumerate(trajet):
                cible = np.array(self.cimetiere[self.occupes]) \
                    if vers == "cimetière" else self.plateau.case(vers)
                origine = self._position_reelle(image, de) if i == 0 \
                    else self.plateau.case(de)
                print(f"  {de} → {vers} ({angle:.0f}°)"
                      + ("  [relais]" if len(trajet) > 1 else ""))
                if not self.jeu.executer(origine, cible,
                                         self.hauteurs[type_piece], angle):
                    fait = False
                    print(f"  Je n'y arrive pas : mets la pièce de {de} "
                          f"sur {arrivee} à la main, puis Entrée.")
                    taper()
                    break
            if fait and arrivee == "cimetière":
                self.occupes += 1
            if not trajet:
                print(f"  Hors de ma portée : fais {depart} → {arrivee} à la "
                      "main, puis Entrée.")
                taper()
        if coup.promotion:
            print("  Promotion : remplace le pion par une dame, puis Entrée.")
            taper()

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
            if self.board.turn == chess.WHITE:
                coup = self.choisir(moteur)
                self.jouer_bras(coup, reference)
                if self.occupes >= len(self.cimetiere):
                    print("  Cimetière plein : vide-le, puis Entrée.")
                    taper()
                    self.occupes = 0
            else:
                coup = self.attendre_coup(reference)
            self.board.push(coup)
            print(self.board)
            if self.board.turn == chess.BLACK:
                self.repos()
            reference = self.photo()
        print(f"\n  Partie terminée : {self.board.result()}")

    # ------------------------------------------------------------------
    def calibrer(self, etapes=("hauteurs", "cimetiere", "angles")) -> None:
        """Hauteurs, cimetière et inclinaisons, jeu complet en place. Les
        deux dernières étapes ne font que calculer : ni caméra ni bras."""
        anciennes = dict(self.hauteurs)
        if "hauteurs" in etapes:
            self._calibrer_hauteurs()
        if "cimetiere" in etapes:
            self._calibrer_cimetiere()
        if "angles" in etapes:
            self._calibrer_angles()
        elif "hauteurs" in etapes:
            # Une hauteur qui change de plus de 5 mm périme ses inclinaisons.
            for t, h in self.hauteurs.items():
                if abs(h - anciennes.get(t, h)) > 0.005:
                    for case in self.angles.values():
                        case.pop(t, None)
                    print(f"  inclinaisons de {t} à recalculer (hauteur "
                          "changée) : faites à la demande pendant la partie")
        self._enregistrer()
        print(f"  calibrage enregistré dans {FICHIER}")

    def _calibrer_hauteurs(self) -> None:
        print("  hauteurs des pièces (position de départ)")
        self.repos()
        mesures = {}
        for _ in range(4):
            image = self.photo()
            for p in self.jeu.pieces(image):
                case = self.plateau.nom_de(p.x, p.y).lower()
                piece = self.board.piece_at(chess.parse_square(case))
                if piece is None or np.hypot(*(self.plateau.case(case)
                                               - (p.x, p.y))) > PROCHE_CASE_M:
                    continue
                mesures.setdefault(piece.symbol().upper(), []).append(p.hauteur)
        for t, valeurs in mesures.items():
            # Les blancs, serrés, se fondent souvent en une tache plus haute :
            # la médiane écarte ces mesures-là.
            self.hauteurs[t] = float(np.median(valeurs))
        print("  hauteurs (cm) :", {t: round(h * 100, 1)
                                    for t, h in self.hauteurs.items()},
              "— mesurées :", sorted(mesures))

    def _calibrer_cimetiere(self) -> None:
        print("  cimetière")
        self._regler_levee()
        self.cimetiere = list(CIMETIERE_CANDIDATS)   # zone permise pendant le test
        self.cimetiere = [p for p in CIMETIERE_CANDIDATS
                          if self._angles_point(p, "K")]
        print(f"  {len(self.cimetiere)} emplacements : {self.cimetiere}")

    def _calibrer_angles(self) -> None:
        print("  inclinaisons par case et par pièce (plusieurs minutes)")
        self.angles = {}
        debut = time.monotonic()
        for i, case in enumerate(chess.SQUARE_NAMES):
            for t in self.hauteurs:
                self._angles(case, t)
            print(f"  {case} ({i + 1}/64, {time.monotonic() - debut:.0f} s)",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibrer", nargs="*", metavar="ETAPE",
                        help="hauteurs, cimetiere, angles (toutes par défaut)")
    parser.add_argument("--simu", action="store_true",
                        help="sans bras (étapes de calcul du calibrage)")
    parser.add_argument("--moteur", default=shutil.which("stockfish")
                        or "/usr/games/stockfish")
    parser.add_argument("--temps", type=float, default=TEMPS_MOTEUR_S,
                        help="réflexion de Stockfish par coup, s")
    parser.add_argument("--port", default="/dev/ttyACM0")
    args = parser.parse_args()

    calibrer = args.calibrer is not None
    if not calibrer and not Path(args.moteur).exists():
        sys.exit("Stockfish introuvable : sudo apt install stockfish")
    app = Application(argparse.Namespace(
        couleur="bleu", simu=args.simu, hauteur=0.05, port=args.port,
        frequence=50.0, recul=0.015, lissage=0.45, vitesse=60.0))
    moteur = None
    try:
        app.vision.start()
        app.asser.demarrer()
        jeu = Echecs(app)
        jeu.regarder = lambda: []       # la partie connaît la position
        partie = Partie(app, jeu)
        partie.temps = args.temps
        if calibrer:
            partie.calibrer(args.calibrer or ("hauteurs", "cimetiere", "angles"))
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
