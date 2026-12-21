# Bras robotisé SO-ARM101 — saisie guidée par la vision

Pilotage complet d'un bras à 5 axes depuis un Raspberry Pi 5 : pilote série
écrit de zéro, cinématique inverse, étalonnage œil-main, asservissement continu
et saisie guidée par une caméra.

Aucun SDK constructeur, aucun framework robotique — tout est construit à partir
du protocole série et de l'URDF officiel, pour comprendre chaque maillon.

*(An English README is [here](README.md).)*

<p align="center">
  <img src="media/suivi-doigt.gif" alt="Le bras suit un doigt en direct" width="380">
</p>

<p align="center">
  <em>Le bras suit le doigt en direct : la caméra repère le repère coloré, une
  cinématique différentielle convertit l'écart en consigne articulaire, et une
  boucle à 50 Hz maintient la pince à 1,5 cm en avant.</em><br>
  <a href="https://youtube.com/shorts/wYSlx46ZlL8">▶ Démonstration complète (1 min)</a>
</p>

---

## Ce que ça fait

Un objet est posé sur la table. La caméra le repère, son modèle étalonné
convertit le pixel en position dans le repère du bras, à la hauteur de l'objet,
et la pince plonge dessus par le haut. À la pré-saisie, la caméra regarde la
pince elle-même et corrige sa position au millimètre ; puis elle descend
lentement, saisit, soulève, transporte, et repose l'objet en sentant la table
dans la charge des moteurs.

Une tournée de cinq déplacements d'un stick de 2 cm de diamètre, debout, à
travers la table et retour : **5 sur 5, déposes à 3-7 mm** de l'endroit visé,
environ 23 s par déplacement.

Le bras peut aussi suivre une cible mobile en direct, la pince se tenant en
retrait de quelques centimètres.

---

## Le matériel

| | |
|---|---|
| Bras | SO-ARM101, 5 axes + pince, servos Feetech STS3215 |
| Calculateur | Raspberry Pi 5 |
| Caméra | Module Camera 3 (capteur imx708) |
| Liaison | série demi-duplex 1 Mbaud, via carte USB |

---

## Architecture

Le code est découpé pour qu'aucune couche n'ait besoin de connaître les
suivantes.

```
cinematique/     la géométrie, sans aucun matériel
  ik.py            cinématique directe et inverse (ikpy + URDF officiel)
  jacobienne.py    cinématique différentielle, pour le suivi temps réel
  orientation.py   quel roulis de poignet pour saisir un objet donné
  securite.py      un mouvement est-il recevable ?
  enveloppe.py     où la pince peut-elle réellement aller ?

materiel/        le bras, réel ou simulé
  sts3215.py       pilote série, écrit à partir du protocole SMS/STS
  interface.py     les cinq questions qu'on pose à un bras
  servos.py        back-end sur les vrais servos
  simulation.py    back-end sans matériel, mêmes refus
  asservissement.py boucle de commande continue à 50 Hz
  etalonnage.py    butées mesurées, correspondance angle URDF <-> degré servo

vision/          les yeux
  camera.py        accès caméra, partagé par tout le reste
  detection.py     repérage par couleur, position ET orientation
  objets.py        objets reconnus par leur nom (YOLOE) : position et hauteur
  etalonnage_3d.py  étalonnage automatique : caméra, pastilles, zéros du bras

apps/            les applications
  suivi.py         suit une cible en direct ; saisie et dépose
  tournee.py       prise-dépose en boucle sur plusieurs emplacements
```

Le point qui tient l'ensemble est `materiel/interface.py` : une interface
abstraite de cinq méthodes. Le code de vision et d'application ne sait pas s'il
pilote des servos ou une simulation, ce qui permet d'écrire et d'éprouver une
séquence entière sans brancher le bras.

---

## Quelques problèmes résolus

Ce projet vaut surtout par les défauts qu'il a fallu trouver. Les chiffres
ci-dessous sont mesurés, pas estimés.

**Un axe que l'optimiseur choisissait au hasard.** La cible d'une cinématique
inverse est ici un point, sans orientation, et le roulis du poignet ne déplace
la pince que de 1 mm par 10°. Pour l'optimiseur, c'était donc un paramètre
libre, qu'il fixait arbitrairement : trois cibles distantes de 1 cm donnaient
+161°, +56° et +161° de roulis, toutes à 0,00 mm de la cible. Le garde-fou
d'écart articulaire refusait alors la plupart des mouvements. Le roulis a été
retiré de l'optimisation et rendu à sa vraie fonction, orienter la pince.

**Des à-coups qui venaient de l'architecture.** L'ancien pilotage découpait
chaque trajet en paliers de 10° et attendait l'arrivée à chacun : le bras
décélérait jusqu'à l'arrêt une dizaine de fois par mouvement. Le remplacement
par une consigne rafraîchie à 50 Hz, jamais interrompue, a donné sur le même
trajet **8,91 s → 1,98 s**, sans un seul arrêt intermédiaire.

**Quinze allers-retours série par palier.** Les consignes partaient registre par
registre et servo par servo, chacune attendant son accusé. L'instruction SYNC
WRITE du protocole permet de tout porter dans une trame unique : **15,00 ms →
0,25 ms**, mesuré sur le bras. Les cinq axes reçoivent désormais leur consigne
dans la même milliseconde.

**Une cinématique inverse trop lente pour suivre.** L'optimiseur met 18 ms en
médiane et jusqu'à 328 ms au pire — impossible d'asservir sur une cible mobile.
Pour un petit déplacement, une passe de cinématique directe donne la jacobienne
et la correction sort d'une inversion 3×3 : **231 µs, soit 45× plus rapide**. La
méthode ne peut de surcroît pas changer de configuration du bras, ce qui élimine
par construction les retournements d'axe à 150°.

**Deux tiers du capteur inutilisés.** Le capteur de la caméra expose un mode
recadré que la bibliothèque choisit silencieusement pour une sortie en 720p. En
forçant le mode pleine surface, le champ de vision gagne **un facteur 1,5 dans
chaque direction** — ce qui a résolu un problème de cadrage sans toucher à la
caméra.

**Une erreur mesurée honnêtement.** Le premier étalonnage, une homographie
pointée à la main, affichait 6,5 mm d'erreur, mais sur les points mêmes qui
avaient servi à l'ajuster ; en validation croisée, c'était **9,8 mm**. Et la
parallaxe d'un objet 3 cm plus bas que le plan étalonné valait **27 à 30 mm**.
Le modèle de caméra 3D qui l'a remplacé, relevé automatiquement, donne
aujourd'hui **1,97 mm** de médiane en validation croisée (90 % des points sous
4,2 mm, 196 points), quelle que soit la hauteur de l'objet.

**Des zéros d'articulation supposés, pas mesurés.** Le zéro de chaque axe était
déduit du milieu de sa course, en supposant l'URDF symétrique. L'étalonnage les
mesure désormais : coude décalé de **-5,8°**, épaule -2,4°, roulis -2,4°.
Le point de préhension semblait à 2,3 cm du bout des mors ; une fois les zéros
corrigés, il n'en est plus qu'à 3 mm. Le défaut n'était pas dans l'URDF.

**Un bras qui se retourne, chaque axe dans ses butées.** Une gommette bleue sur
le socle a été prise pour la cible ; la saisie a envoyé le bras par-dessus son
socle jusqu'au mur. Les butées bornent chaque axe séparément, et l'épaule a le
droit d'aller à +142°. La posture entière est maintenant vérifiée à chaque
cycle (59 µs) : aucun maillon derrière le socle ni sous la table.

**Sentir la table.** Déposé à vitesse normale, le stick était renversé : le bras
forçait contre la table et tremblait en lâchant. La dépose descend maintenant
lentement et s'immobilise au contact, lu dans la charge de l'épaule et du
coude (une chute d'environ 40 ‰). Piège : la simple mise en mouvement fait
sauter la charge autant qu'un contact ; la détection n'est armée qu'à 1,2 cm
de la hauteur attendue, en plein mouvement régulier.

**Réfléchir moins longtemps.** Planifier une saisie demandait ~100
résolutions de cinématique inverse (1 s) : l'IK orientée, surcontrainte,
n'atteint jamais son seuil d'arrêt et essayait ses six points de départ à
chaque appel. Avec un bon point de départ, un seul suffit : **55-90 ms**.

---

## L'étalonnage œil-main, sans mire imprimée

La caméra dit « objet au pixel (712, 383) », le bras va en mètres. Pour relier
les deux, la méthode habituelle est d'imprimer un damier. Ici, **le bras est sa
propre mire** : une pastille verte au bout du mors fixe, une rose au bout du
mors mobile, et le bras les promène sur une grille en 3D — dont des postures de
saisie, poignet plongeant et roulis d'un quart de tour. À chaque pose on relève
les degrés réellement lus sur les servos et les pastilles dans l'image. Cent
dix poses en une douzaine de minutes, sans intervention.

C'est même préférable à une mire : celle-ci donne la relation caméra ↔ mire,
qu'il reste à relier au bras, alors qu'on mesure ici directement la relation
caméra ↔ bras.

On en tire un modèle de caméra complet — focale, centre optique, position et
orientation dans le repère du bras —, la position des deux pastilles sur la
pince, qu'il n'a donc pas fallu mesurer, et **les décalages de zéro des axes 2
à 5** : le bras apprend ses propres défauts. Ils ne sont retenus que s'ils
améliorent la prédiction de poses jamais vues (validation croisée), et vont
dans `decalages_articulaires.json`, que `materiel/etalonnage.py` charge. Un
pixel devient un rayon, coupé avec le plan de la hauteur de l'objet : la
parallaxe disparaît.

```bash
python -m vision.etalonnage_3d cadrage    # la zone tient-elle dans le champ ?
python -m vision.etalonnage_3d capturer   # le bras parcourt une grille 3D
python -m vision.etalonnage_3d ajuster    # modèle + erreur en validation croisée
python -m apps.suivi --couleur rouge --hauteur 0.10   # objet à 10 cm de haut
python -m apps.tournee --couleur bleu --hauteur 0.055 # prise-dépose en boucle
python -m apps.tournee --objet "glue stick"   # idem, objet reconnu par son nom
```

---

## Sécurité

Faire aller un bras plus vite ne doit pas le rendre moins prudent.

- Toute consigne est bornée par les **butées mesurées à la main**, plus sûres
  que celles de l'URDF : le coude y est déclaré à +96,8° pour une butée réelle
  à +47,7°.
- **Vitesse et accélération articulaires bornées**, ce qui supprime les à-coups
  à la source.
- **Plancher cartésien** : aucune consigne ne descend sous 2,5 cm. Les butées
  articulaires n'empêchent nullement d'écraser la pince sur la table.
- **Surveillance de charge** en continu, un axe par cycle : au-delà du seuil,
  tout s'arrête.
- **Arrêt d'urgence par fichier témoin** : `touch /tmp/bras-stop` fige le bras
  depuis n'importe quelle session, sans toucher au bus série — deux processus
  qui émettent sur une liaison demi-duplex se brouilleraient.
- Une cible que le bras ne peut pas atteindre est **ignorée**, et non approchée
  au plus près ; une cible hors de la **zone de travail** (la zone étalonnée)
  aussi.
- **Posture entière vérifiée à chaque cycle** : aucun maillon derrière le
  socle, rien sous la table, quel que soit le mode de pilotage.
- Une saisie dont la cinématique inverse est imprécise ou la posture
  douteuse est **abandonnée**, jamais tentée « quand même ».

---

## Démarrer

```bash
git clone <ce dépôt> && cd bras-robot
python3 -m venv venv && venv/bin/pip install -r requirements.txt

# Sans aucun matériel : le bras simulé, mêmes sécurités, mêmes refus
venv/bin/python -m materiel.test_bras --simu etat
venv/bin/python -m materiel.simulation          # un cycle de saisie complet
venv/bin/python comprendre_simulation.py        # comment tout cela fonctionne

# Avec le bras
venv/bin/python -m materiel.test_servos scan
venv/bin/python -m materiel.pilote              # pilotage au clavier
venv/bin/python -m apps.suivi --couleur rouge   # suivi et saisie
venv/bin/python -m apps.tournee                 # prise-dépose en boucle
venv/bin/python -m vision.objets "glue stick"   # ce que voit YOLOE, hauteur comprise
```

### Jouer aux échecs contre le bras

<p align="center">
  <img src="media/echecs-detection-coup.png" alt="Coup e2-e4 détecté : avant, après, pixels changés" width="760">
</p>

Tu joues les blancs ; le bras a les noirs (rangées 7 et 8, près de sa base ;
`--bras blancs` pour l'inverse). Damier scotché, une fois pour toutes :

```bash
sudo apt install stockfish
venv/bin/python -m apps.echecs --caler          # damier VIDE : calage de la grille
venv/bin/python -m apps.partie --calibrer       # jeu complet en position de départ
venv/bin/python -m apps.partie                  # jouer
```

Pendant la partie, le bras attend pince dressée, hors du champ. Joue ton coup :
pour chaque coup légal, la caméra dessine la scène attendue (silhouettes 3D
des pièces, classes de couleur insensibles à la lumière) et la compare à la
photo, en tenant compte des pixels changés avant/après : le roque est reconnu
malgré la vue en enfilade. En cas de doute, il te demande de taper le coup
(`e2e4`) ; tu peux aussi le taper d'emblée. `q` arrête. Avant de fermer la
pince, une photo retrouve la pince entière dans l'image (doigts et capuchons,
même cachés) : il ne serre que si la pièce est centrée à 1,5 mm près (3,5 mm
pour un cavalier). Les pièces
qu'il prend vont au cimetière, hors du damier (six places : il te demande de le
vider quand il est plein). Une étape qu'il ne sait pas faire (case collée à sa
base, promotion), il te demande de la faire à la main.

`comprendre_simulation.py` est une leçon exécutable en cinq étapes : l'état, la
cinématique directe, la boucle de simulation, le problème inverse, et ce que la
simulation ne sait pas faire.

---

## Limites connues

Dites franchement, parce qu'elles décident de ce qui marche et de ce qui ne
marche pas.

- **La hauteur de l'objet doit être connue.** Avec une seule caméra, un pixel
  désigne un rayon, pas un point : c'est la hauteur donnée par `--hauteur` qui
  lève l'ambiguïté. Une hauteur fausse décale la position estimée.
- **Le bras s'affaisse sous son poids.** La boucle pilote des angles commandés,
  et le bras réel s'arrête jusqu'à 1,5 cm plus bas selon la posture. La
  correction visuelle à la pré-saisie le rattrape pour la saisie.
- **L'approche n'est pas verticale** : 70° depuis l'horizontale, la verticale
  saturant le poignet sur une bonne partie de la zone. Un objet haut et étroit
  est pincé un peu de biais.
- **La table est sentie 2 à 6 mm après le contact**, et pas toujours (une
  dépose sur cinq) : la charge lue est grossière. Sans conséquence pour des
  objets légers, qui glissent un peu dans la pince ; on lâche au plus 1 cm
  sous la hauteur prévue.
- **Le modèle de caméra et les zéros appris vont ensemble** : refaire
  `capturer` puis `ajuster` met les deux à jour.
- **La simulation ignore la physique.** Ni gravité, ni contact, ni couple : elle
  valide la géométrie et la logique, jamais la sûreté. Une trajectoire validée
  en simulation peut traverser la table.
- **Aucune détection de collision.** Ni avec la table, ni du bras avec lui-même.
  C'est la surveillance de charge qui protège, a posteriori.
- **La pince ouvre à environ 3,5 cm.** Au-delà, l'objet n'est pas saisissable
  autrement que par un coin.
- **Certaines orientations de saisie sont inatteignables** selon la posture : le
  roulis tourne autour de l'avant-bras, ce qui contraint le plan dans lequel les
  mors peuvent s'écarter. Le code le détecte et le signale plutôt que de serrer
  de travers.

---

## Ce qui reste à faire

- Approche la plus verticale possible selon l'emplacement, pour que l'objet
  ne pivote pas dans la pince
- Détection par apprentissage plutôt que par couleur, et hauteur de l'objet
  estimée plutôt que donnée

---

Le code et les commentaires sont en français. Les messages de commit
documentent les mesures et les impasses autant que les solutions : c'est
souvent ce qu'on ne retrouve plus six mois après.
