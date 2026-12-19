"""Relever à la main la posture de repos entre les coups (le repos unique du bras).

    python -m materiel.relever_repos relacher    # couple coupé (axes 1 à 5) :
                                                # TENIR LE BRAS, il retombe
    python -m materiel.relever_repos memoriser   # lit la posture, l'enregistre
                                                # dans pose_repos.json, et la tient

À lancer partie arrêtée (le port série n'admet qu'un programme).
"""
import json
import sys
import time
from pathlib import Path

from materiel.sts3215 import ADR_POS, BusServos, pas_en_degres

FICHIER = Path(__file__).resolve().parent.parent / "pose_repos.json"
AXES = (1, 2, 3, 4, 5)


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    with BusServos("/dev/ttyACM0") as bus:
        if action == "relacher":
            for sid in AXES:
                bus.couple(sid, False)
            print("couple coupé sur les axes 1 à 5 : placez le bras, puis "
                  "« memoriser »")
        elif action == "memoriser":
            degres = {sid: round(pas_en_degres(bus.lire(sid, ADR_POS, 2)), 2)
                      for sid in AXES}
            for sid in AXES:
                bus.tenir(sid)
            FICHIER.write_text(json.dumps(
                {"date": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "note": "repos entre les coups, posé à la main",
                 "degres": {str(s): v for s, v in degres.items()}},
                indent=2) + "\n", encoding="utf-8")
            print(f"posture tenue et enregistrée dans {FICHIER} : {degres}")
        else:
            print(__doc__)


if __name__ == "__main__":
    main()
