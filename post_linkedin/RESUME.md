# SO-ARM101 joue aux échecs : matériaux pour le post LinkedIn

Tout ce qui suit a été relu dans le code, relancé ou recompté le 19-20 décembre 2026.
Les numéros de ligne correspondent au commit `706a961`, sur la branche `partie-demonstration`.

---

## 1. Pipeline échecs (ce que fait réellement le code)

1. **Damier.** OpenCV cherche les 7×7 coins intérieurs (`cv2.findChessboardCornersSB`), sur plusieurs prétraitements (vert renforcé par CLAHE, gris…), puis sur une vue de dessus si l'image est trop en biais. Une homographie prolonge la grille d'une case. Les coins sont enregistrés dans `plateau.json`.
   - Code : `apps/echecs.py:184` `coins_du_damier`, `apps/echecs.py:116` `_coins_interieurs`.
2. **Case → point 3D.** Les 4 coins pixel sont projetés sur le plan du damier par le modèle de caméra étalonné, puis interpolés bilinéairement pour chaque case.
   - Code : `apps/echecs.py:259-302` `Plateau.caler`/`case`, `vision/etalonnage_3d.py:276` `pixel_vers_point`.
   - Ensuite, chaque pièce est relocalisée sur l'image : sa silhouette 3D projetée est ajustée sur le masque de sa couleur (`apps/echecs.py:589` `ajuster_piece`).
3. **Coup humain.** Chaque pixel est classé par couleur (case claire/foncée, pièce noire/blanche, capuchons, bras, fond), de façon insensible à la lumière (`vision/couleurs.py`).
   - Pour chaque coup légal (python-chess), le programme dessine la scène attendue (silhouettes projetées des pièces) et mesure son accord avec l'image, bras masqué. Il y ajoute les pixels qui ont réellement changé entre la photo d'avant et celle d'après, là où le coup devait changer le dessin.
   - Le meilleur coup est retenu s'il dépasse le statu quo de 500 px et le deuxième de 500 px ; sinon il est « incertain » et, après 3 doutes, demandé au clavier.
   - Code : `apps/partie.py:406` `coup_dessine`, `:463` `coup_vu_dessin`, `:483` `attendre_coup`, `apps/echecs.py:400` `dessin`, `:421` `accord`.
4. **Stockfish.** Le moteur est lancé via `chess.engine.SimpleEngine.popen_uci` (`apps/partie.py:1495`).
   - `choisir` (`apps/partie.py:1383`) analyse la position pendant 1 s en `multipv=8` (`TEMPS_MOTEUR_S`, `COUPS_CANDIDATS`, `:211`, `:220`). Il joue le meilleur coup que le bras sait exécuter (`faisable`, `:978` : portée, collisions avec les voisines).
5. **Saisie.** `jouer_bras` (`:1310`) découpe le coup en étapes : prise au cimetière d'abord, roque, relais par une case libre si besoin. Pour chaque étape, `_executer` (`:993`) :
   - localise la pièce sur la photo (`localiser`, `:825`), corrigée de la carte d'erreur du bras (`carte_bras.json`) ;
   - choisit l'inclinaison et l'orientation des mors sans toucher les voisines (`choisir_geste`, `:871`) ;
   - résout la cinématique inverse exacte (`cinematique/ik_exacte.py:76` `resoudre` : Newton sur 4 contraintes, position + inclinaison, pour 4 axes) ;
   - descend, prend une photo et ne ferme que si la pièce est centrée entre les mors (`apps/manipulation.py:1008` `prendre`, `apps/partie.py:1162` `verifier_centrage`).
6. **Transport et pose.** `apps/manipulation.py:1082` `transporter_et_poser` amène la pièce au-dessus de la case. `poser_au_contact` (`:1120`) descend lentement (10 mm/s) jusqu'à 6 mm sous la hauteur calculée, avec un servo souple, puis ouvre.
   - Une photo mesure où la pièce est réellement posée (`_suivre_pose`) et alimente `carte_pose.json`.
7. Les consignes passent par une boucle d'asservissement à 50 Hz qui envoie les 5 servos en une seule trame SYNC WRITE (`materiel/asservissement.py:66`).

---

## 2. Les marqueurs de pince (capuchons vert et rose)

Le capuchon vert est sur le mors fixe, le rose sur le mors mobile. Ils servent à deux choses.

**a) À l'étalonnage main-œil.** Le bras se place seul dans ~100 poses, et la caméra repère les capuchons dans chacune. Un ajustement en déduit le modèle de caméra, la position des pastilles sur la pince et les zéros réels des articulations.
- Code : `vision/etalonnage_3d.py`, indices `I_VERTE`, `I_ROSE`, `I_DECALAGES` (ligne 100).
- Commits : `f8cce9a`, `f8c9236`.

**b) Pendant la partie : une vérification, pas de l'asservissement visuel continu.**
- Le bras va droit sur la pièce, sans correction en l'air. Le code le dit : « sans s'arrêter pour corriger en l'air » (`apps/partie.py:1026`).
- En bas, mors ouverts autour de la tête, une seule photo est prise (`verifier_centrage`, `apps/partie.py:1162`). La pince ne se ferme que si la pièce est au milieu du segment vert-rose : à 1,5 mm près en travers (3,5 mm pour un cavalier) et 5 mm le long des mors (`apps/partie.py:151-157`). C'est un garde-fou : « Pas de recentrage : la visée doit être juste du premier coup ; cette photo ne fait que garder d'une erreur grossière » (`apps/manipulation.py:1051`).
- **Où sont les capuchons**, quand une pièce les cache : la pince entière (bas des doigts blancs + capuchons) est dessinée à sa position calculée par la cinématique directe. Ce dessin est recalé par une translation xy sur l'image (`Echecs.ajuster_pince`, `apps/echecs.py:532`), et le segment vert-rose s'en déduit. La mesure est refusée si moins de 30 % des capuchons attendus sont vus (`PART_PINCE_MIN`).
- **La croix jaune** n'est pas calculée à partir des marqueurs. C'est le centre de la pièce, mesuré sur la photo d'avant la descente, quand elle est bien visible : silhouette ajustée par `localiser`/`ajuster_piece`, puis corrigée de la carte d'erreur du bras. On la projette ensuite à la hauteur des capuchons (`apps/partie.py:~1180`).
  - Raison : entre les mors, une pièce noire se confond avec le capuchon vert à l'ombre.
  - Le test est géométrique : `travers = (centre − vert) · n` et `long = (centre − vert) · u − |rose − vert|/2`.
- **Apprentissage.** Même quand la prise est acceptée, l'écart mesuré est appris dans `carte_bras.json` (`apprendre_carte`), ce qui améliore la visée suivante sur cette case. C'est une correction par anticipation, apprise, et non un asservissement.
- **Les reprises au-dessus des cavaliers : oui, c'est ce mécanisme.**
  - Quand la vérification répond « pas centré », la pince ne ferme pas, remonte, reprend une photo et recommence la visée (jusqu'à 3 essais, `ESSAIS_PRISE`, `apps/partie.py:124`, boucle `:1006-1107`).
  - Le 17 décembre, les cavaliers avaient la tolérance de 1,5 mm. Résultat en partie : 2 à 3 essais pour b8 et g8 (commentaire `apps/partie.py:148-152`).
  - La tête d'un cavalier est longue le long du museau, et les mors la prennent en travers. La tolérance est donc remontée à 3,5 mm, valeur avec laquelle g1, b8, g8 et b1 avaient été pris du premier coup le 16 décembre.
  - Je ne l'ai pas encore revérifié en partie réelle depuis.

---

## 3. Chiffres clés et leur source

| Métrique | Valeur | Source | Statut |
|---|---|---|---|
| IK différentielle (jacobienne, une étape) | **231 µs, ×45** (README). Relancé aujourd'hui : **237 µs** contre 10,9 ms pour l'IK ikpy complète, **×46** | `README.md:118-121` ; banc `venv/bin/python -m cinematique.jacobienne` (`cinematique/jacobienne.py:207-223`) | ✅ vérifié. ⚠️ C'est le solveur du **suivi de cible** (`apps/suivi.py`), **pas** celui des échecs |
| IK utilisée pour les échecs (`ik_exacte.resoudre`, Newton 4×4) | médiane **1,9 ms**, p90 4,7 ms, max 6,3 ms (300 cibles aléatoires sur la zone du damier, 240 atteignables) ; précision 1e-6 m | mesuré le 19/12 (script ad hoc, non commité) ; `cinematique/ik_exacte.py:1-20` | ✅ vérifié |
| Erreur de l'ancien solveur ikpy surcontraint | 5 à 15 mm | `cinematique/ik_exacte.py:7-10` (commentaire) | non vérifié (constat écrit, pas de banc) |
| Calibration main-œil : **9,8 mm** | C'est l'erreur, en validation croisée, de **l'ancienne** homographie cliquée à la main (6,5 mm annoncés sur ses propres points ; parallaxe 27-30 mm à 3 cm sous le plan). **Ne pas l'utiliser comme précision actuelle** | `README.md:128-133` | ✅ chiffre réel, mais c'est le « avant » |
| Calibration actuelle (modèle 3D, relevé auto) | **1,97 mm** médiane en validation croisée, p90 4,22 mm, max 11,1 mm, 196 points (2 déc. 2026) | `etalonnage_3d/camera.json:36-42` | ✅ vérifié. ⚠️ Le README annonce **1,4 mm** (relevé plus ancien) : chiffre périmé |
| Zéros d'articulation mesurés | coude −5,8°, épaule −2,4°, roulis −2,4° | `README.md:135-140` | non revérifié (README) |
| Fréquence de la boucle | **50 Hz** | `materiel/asservissement.py:66` `FREQUENCE = 50.0` | ✅ consigne vérifiée ; cadence réelle non mesurée ici |
| SYNC WRITE | 15,00 ms → 0,25 ms par envoi | `README.md:112-116` | non revérifié (README, « mesuré sur le bras ») |
| Mouvement continu | 8,91 s → 1,98 s sur le même trajet | `README.md:105-109` | non revérifié (README) |
| Garde-fou de posture | 59 µs par cycle | `README.md:144` | non revérifié |
| Erreur mécanique du bras, avant correction | médiane **8,1 mm**, max 12,5 mm, 61 entrées (case × inclinaison). Apprise et compensée | `carte_bras.json` (recompté) | ✅ vérifié |
| Garde de centrage avant fermeture | 1,5 mm en travers (cavalier 3,5 mm), 5 mm le long | `apps/partie.py:146-157` | ✅ |
| Détection du coup humain | **27/27** coups reconnus sur une régression de photos réelles avant/après (une seule partie, celle qui a servi à régler la méthode ; **ni roque ni prise** parmi ces 27 coups), marge du gagnant ×1,4 à ×1,8 par rapport à l'ancienne méthode | script `regr.py` (scratchpad de session, **non commité**), relancé le 20/12 | ✅ vérifié, mais c'est un test de non-régression, pas une précision sur des données neuves |
| Détection en direct sur les bancs | 33/35 (17-19 déc., code en cours de modification) | journaux `det*/log` (scratchpad) | ⚠️ journaux de développement, pas un banc propre |
| Classification des couleurs | pièces noires 98-99 %, blanches 99 %, capuchon vert 95 %, rose 92 %, à luminosité ×0,5 à ×1,5 | docstring `vision/couleurs.py:17-21` | non revérifié (mesure écrite) |
| Taux de réussite des saisies | Dans les journaux du 17-19 déc. : 50 pièces serrées sur 59 étapes (85 %), dont 38 au premier essai ; 9 abandons | journaux `det*`, `roq*`, `prise1`, `partie.log` (scratchpad) | ⚠️ **non vérifié comme métrique** : code modifié entre les essais. Un vrai taux demande une partie complète enregistrée avec le code figé |
| Temps par coup du bras | 20-24 s pour un coup simple ; 43-70 s pour une prise, un roque ou un passage par une case relais | journaux du 17 déc. (`deplacer1.log`, `partie.log`, `roq3/log`, `prise1/log`) | ⚠️ partiel : peu de coups, mesures faites avant certains réglages |
| Réflexion de Stockfish | 1 s par coup, 8 candidats | `apps/partie.py:211`, `:220` | ✅ |

**À dire dans le post :** IK exacte en ~2 ms, calibration caméra-bras à ~2 mm (contre 9,8 mm au départ), boucle à 50 Hz, détection 27/27 sur les photos d'une partie (à présenter comme test de non-régression).
**À ne pas annoncer :** « 231 µs » pour les échecs (c'est un autre solveur), « 9,8 mm » comme précision actuelle, un taux de réussite des saisies.

---

## 4. Images exportées (`post_linkedin/`)

| Fichier | Contenu | Taille |
|---|---|---|
| `01_echiquier_grille.png` | Position de départ, grille des 64 cases calée et nommées (calcul `Plateau`, projection `point_vers_pixel`) | 1194×982 |
| `02_detection_coup_e2e4.png` | e2-e4 : avant / après / analyse. En magenta, les pixels changés entre les deux photos ; en vert, la zone que le coup reconnu devait changer ; en cyan, les cases e2 et e4. Coup trouvé par `coup_dessine` : gain 2133 px, avance 1753 px sur le 2ᵉ | 2154×556 |
| `03_pince_capuchons_visibles.png` | Pince retrouvée sur l'image au-dessus d'un pion (b6). Contours ajustés des capuchons (vert, rose) et du bas des doigts (blanc), segment vert-rose, croix jaune = centre de la pièce mesuré avant la descente | 570×570 |
| `04_pince_capuchons_caches.png` | Même chose en h7, capuchons en partie cachés par les pièces : la pince entière sert de repère | 570×570 |
| `05_pipeline.png` | Schéma du pipeline en 8 étapes (anglais) | 3180×620 |

- **Script :** `post_linkedin/generer_images.py` (`venv/bin/python -m post_linkedin.generer_images`) régénère tout hors ligne, avec les vraies fonctions du programme.
- **Photos sources :** `post_linkedin/sources/`, photos brutes de la caméra prises pendant les essais du 17-19 décembre.
- **Pour LinkedIn :** une photo ou une courte vidéo de la vraie partie, prise de côté, attirera plus que ces vues de caméra. Le 02 et le 03 sont les meilleurs visuels techniques.

---

## 5. Les vraies difficultés, et leur résolution

1. **Calibration caméra ↔ bras.**
   - Problème : l'homographie cliquée à la main donnait 9,8 mm en validation croisée et 27-30 mm de parallaxe sur un objet en hauteur.
   - Solution : un modèle 3D de caméra, relevé automatiquement par le bras (~10 min sans intervention), qui apprend aussi les zéros réels des articulations. Le coude était décalé de −5,8° ; le point de prise passe de 2,3 cm à 3 mm d'écart.
   - Ce qui restait : l'erreur mécanique du bras, médiane 8 mm selon la case et l'inclinaison. Elle est apprise par case dans `carte_bras.json`, à partir de la photo prise avant chaque fermeture.
   - Sources : `README.md:128-140`, commits `3e8e0ac`, `f8cce9a`, `f8c9236`.
2. **Lumière et couleurs.**
   - Problème : les seuils HSV fixes confondaient le capuchon rose avec les cases foncées (teintes 160-165 contre 176-179) et dépendaient de la lumière. La détection du damier échouait quand la pièce était plus sombre.
   - Solution : chaque pixel est rapporté à la médiane des cases claires de la même image (rapport log, invariant à l'intensité et à la teinte de la lumière), puis classé par gaussiennes apprises. Le damier est cherché sur plusieurs prétraitements et sur une vue de dessus.
   - Sources : `vision/couleurs.py:1-21`, `apps/echecs.py:195-199`.
3. **Détecter le coup humain, y compris le roque.**
   - Problème : vue en enfilade, des pièces en cachent d'autres, et la première méthode (changement par case, plusieurs détecteurs) lisait h8f8 au lieu du roque. Plusieurs systèmes coexistaient.
   - Solution : une seule méthode. Dessin de la scène attendue pour chaque coup légal, plus les pixels réellement changés avant/après. Résultat : 27/27 sur la régression, qui ne contient pas de roque ; le roque a été vérifié à part, sur quelques photos.
   - Source : commit `706a961`.
4. **Pions pincés puis catapultés.**
   - Problème : à ~2 mm d'erreur en travers, un mors chassait le pion. Les capuchons, cachés par les pièces voisines, faussaient la mesure.
   - Solution : la pince entière (doigts blancs + capuchons) est recalée sur l'image, la position de la pièce est mesurée avant la descente, et la garde est fixée à 1,5 mm.
   - Source : `apps/partie.py:140-146`.
5. **Les cavaliers.**
   - Problème : tête mince et asymétrique. Il faut la prendre en travers, perpendiculairement au museau, et suivre son orientation, qui tourne avec la pince. Avec 1,5 mm de tolérance, il fallait 2-3 essais. Le mors rose touchait aussi la voisine.
   - Solution : tolérance de 3,5 mm le long du museau, ouverture réduite de 4°.
   - Sources : `apps/partie.py:147-152`, `apps/manipulation.py:86-95`.
6. **Poser sans renverser.**
   - Problème : les codeurs ne sentent pas le contact (bruit de 3-6 mm), et le bras réel n'est pas à la hauteur qu'ils indiquent. Un fou a été lâché 5-6 mm au-dessus du plateau et est tombé ; une première détection de contact par la charge donnait de faux contacts.
   - Solution : descente lente et continue jusqu'à 6 mm sous la pose calculée, servo souple. Le fou est pris au cou sous la mitre.
   - Source : `apps/manipulation.py:79-82`, `:112-117`.
7. **Hauteur des pièces.**
   - Problème : les valeurs tirées des taches de couleur étaient 5-8 mm trop basses. La pince serrait le cou des pions ou les poussait.
   - Solution : hauteurs remesurées à la caméra, en remontant l'axe de chaque pièce.
   - Source : `apps/partie.py:66-75`.
8. **Cinématique inverse.**
   - Problème : ikpy, surcontraint (5 contraintes pour 4 axes), se trompait de 5-15 mm.
   - Solution : un solveur de Newton exact sur un système carré (position + inclinaison).
   - Source : `cinematique/ik_exacte.py:1-20`.
9. **Fluidité et vitesse.**
   - Problème : arrêt tous les 10°, puis 15 allers-retours série par pas.
   - Solution : consigne continue à 50 Hz et SYNC WRITE. Pour la démo : 90°/s, transport 1,4× plus vif, relecture limitée aux pièces proches du coup.
   - Sources : `README.md:105-116`, commit `706a961`.

**TODO/FIXME :** aucun dans le code. Les problèmes sont documentés dans des commentaires datés : 67 commentaires « décembre 2026 » dans `apps/`.
**Encore ouvert :**
- le roque joué par le bras lui-même n'est pas fiable (la tour passe par un relais et se pose trop près du roi) ;
- le roque blanc dans le coin h1 n'est pas fiable non plus (case cachée en enfilade) ;
- dans `_executer`, une prise « refermée sur rien » arrête les essais : la branche qui devait redescendre ou tourner les mors (`apps/partie.py:1078-1086`) n'est jamais atteinte.

---

## 6. État du dépôt GitHub (21 décembre 2026)

- `partie-demonstration` est fusionnée dans **`master`**, qui est poussé : le code échecs complet (Stockfish, damier OpenCV, détection du coup, saisie) est sur la branche affichée par défaut sur GitHub.
- `README.md` commence par une section **« Playing chess against the arm »**, avec deux images (`media/echecs-detection-coup.png`, `media/echecs-pince.png`). La section échecs de `README.fr.md` a été mise à jour (le bras joue les noirs, nouvelle détection, image).
- Chiffre de calibration corrigé dans les deux README : 1,4 → 1,97 mm.
- `chess` est ajouté à `requirements.txt`.
- `post_linkedin/` est commité, images comprises (`git add -f`, car `.gitignore` exclut `*.png`).
- Toujours hors dépôt : `comprendre_simulation.py.save` (fichier d'éditeur), et les scripts de test du scratchpad (`regr.py`, journaux).
- Reste à faire : un GIF ou une vidéo de partie filmée de côté, à mettre en tête du README.
