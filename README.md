# SO-ARM101 robotic arm — vision-guided grasping, and a game of chess

A complete control stack for a 5-axis arm running on a Raspberry Pi 5: a serial
driver written from scratch, inverse kinematics, hand-eye calibration, a
continuous control loop, and camera-guided grasping.

No vendor SDK, no robotics framework — everything is built up from the serial
protocol and the official URDF, so that every link in the chain is understood.

*(Le README en français est [ici](README.fr.md) — le code et les commentaires
sont en français.)*

<p align="center">
  <img src="media/suivi-doigt.gif" alt="The arm tracking a finger in real time" width="380">
</p>

<p align="center">
  <em>Live finger tracking: the camera locates the coloured marker, differential
  kinematics turn the error into a joint command, and a 50 Hz loop holds the
  gripper 1.5 cm ahead of it.</em><br>
  <a href="https://youtube.com/shorts/wYSlx46ZlL8">▶ Full demonstration (1 min)</a>
</p>

## Playing chess against the arm

You play white on a real board; the arm plays black. A single camera reads
your move, Stockfish answers, and the arm moves the piece itself — captures
first to the side of the board, castling included.

<p align="center">
  <img src="media/echecs-detection-coup.png" alt="Move e2-e4 detected: before, after, changed pixels" width="760">
</p>

- **Board:** OpenCV finds the 7×7 inner corners, a homography extends the grid,
  and the calibrated camera model turns every square into a point in the arm's
  frame (`apps/echecs.py`).
- **Your move:** every pixel is classified by colour relative to the board
  itself, which makes it less sensitive to lighting (`vision/couleurs.py`). For each legal
  move the expected scene is drawn from 3D piece silhouettes and compared with
  the photo, plus the pixels that actually changed before/after. 27/27 moves
  recognised on photos from a single game, the one the method was tuned on; it
  contains no castling and no capture, so this is a regression check, not an
  accuracy figure (`apps/partie.py`, `coup_dessine`).
- **Answer:** Stockfish (python-chess, UCI) analyses 1 s with 8 candidates;
  the arm plays the best one it can physically execute without hitting a
  neighbour.
- **Grasp:** exact inverse kinematics (Newton on a square 4×4 system, ~2 ms).
  Just before closing, the gripper is located in the image — fingers and
  coloured caps, even partly hidden — and the jaws close only if the piece is
  centred within 1.5 mm (3.5 mm for knights). The measured offset is learned
  per square for the next grasp.
- **Place:** encoders cannot feel contact, so the piece is lowered slowly below
  its computed height with a compliant servo, then released.

<p align="center">
  <img src="media/echecs-pince.png" alt="Gripper located in the image above a pawn" width="300"><br>
  <em>Jaw check before closing: fitted fingers and caps (white, green, pink),
  and the piece centre measured before the descent (yellow cross).</em>
</p>

---

## What it does

An object sits on the table. The camera finds it, its calibrated model turns
the pixel into a position in the arm's frame at the object's height, and the
gripper dives onto it from above. At the pre-grasp the camera looks at the
gripper itself and corrects its position to the millimetre; then it descends
slowly, grasps, lifts, carries, and sets the object down by feeling the table
through the motors' load.

A tour of five moves of a standing 2 cm-wide stick across the table and back:
**5 out of 5, placed within 3-7 mm** of the target, about 23 s per move.

The arm can also track a moving target live, holding the gripper a couple of
centimetres short of it.

---

## Hardware

| | |
|---|---|
| Arm | SO-ARM101, 5 axes + gripper, Feetech STS3215 servos |
| Computer | Raspberry Pi 5 |
| Camera | Camera Module 3 (imx708 sensor) |
| Link | half-duplex serial at 1 Mbaud, over a USB board |

---

## Architecture

The code is split so that no layer needs to know about the ones above it.

```
cinematique/     geometry, no hardware involved
  ik.py            forward and inverse kinematics (ikpy + official URDF)
  jacobienne.py    differential kinematics, for real-time tracking
  orientation.py   which wrist roll grasps a given object
  securite.py      is this motion acceptable?
  enveloppe.py     where can the gripper actually reach?

materiel/        the arm, real or simulated
  sts3215.py       serial driver, written from the SMS/STS protocol
  interface.py     the five questions you ask an arm
  servos.py        back-end driving the real servos
  simulation.py    back-end with no hardware, same refusals
  asservissement.py continuous 50 Hz control loop
  etalonnage.py    measured joint limits, URDF angle <-> servo degree mapping

vision/          the eyes
  camera.py        camera access, shared by everything else
  detection.py     colour tracking, position AND orientation
  objets.py        objects recognised by name (YOLOE): position and height
  etalonnage_3d.py  automatic calibration: camera, markers, arm zero offsets

apps/            applications
  suivi.py         tracks a target live; grasping and placing
  tournee.py       pick-and-place loop over several spots
```

What holds it together is `materiel/interface.py`: an abstract interface of five
methods. The vision and application code has no idea whether it is driving real
servos or a simulation, which makes it possible to write and exercise a whole
sequence without plugging the arm in.

---

## Problems worth solving

This project is mostly interesting for the faults that had to be found. Every
figure below is measured, not estimated.

**An axis the optimiser was picking at random.** The IK target here is a point,
with no orientation, and the wrist roll moves the gripper by only 1 mm per 10°.
To the optimiser it was therefore a free parameter, which it set arbitrarily:
three targets 1 cm apart produced +161°, +56° and +161° of roll, all within
0.00 mm of the target. The joint-travel guard then rejected most motions. The
roll was removed from the optimisation and given back its real job — orienting
the gripper.

**Jerky motion that came from the architecture.** The old controller split every
path into 10° steps and waited for arrival at each one, so the arm decelerated
to a standstill about ten times per move. Replacing that with a setpoint
refreshed at 50 Hz and never interrupted gave, on the same path, **8.91 s →
1.98 s**, with no intermediate stop at all.

**Fifteen serial round trips per step.** Commands went out register by register
and servo by servo, each waiting for its acknowledgement. The protocol's SYNC
WRITE instruction carries them all in a single frame: **15.00 ms → 0.25 ms**,
measured on the arm. All five axes now receive their setpoint within the same
millisecond.

**Inverse kinematics too slow to track.** The optimiser takes 18 ms median and
up to 328 ms worst case — hopeless for following a moving target. For a small
displacement, one forward-kinematics pass yields the Jacobian and the correction
falls out of a 3×3 solve: **231 µs, 45× faster**. As a bonus the method *cannot*
change the arm's configuration, which rules out 150° axis flips by construction.

**Two thirds of the sensor going unused.** The camera sensor exposes a cropped
mode that the library silently picks for 720p output. Forcing the full-sensor
mode widens the field of view by **a factor of 1.5 in each direction** — which
fixed a framing problem without touching the camera.

**An error measured honestly.** The first calibration, a hand-clicked
homography, reported 6.5 mm of error, but on the very points used to fit it;
cross-validation gave **9.8 mm**. And the parallax from an object 3 cm below the
calibrated plane was **27 to 30 mm**. The 3D camera model that replaced it,
collected automatically, now gives a **1.97 mm** cross-validated median (90 % of
points under 4.2 mm, 196 points), whatever the object's height.

**Joint zeros assumed, not measured.** Each axis's zero was derived from the
middle of its travel, assuming the URDF symmetric. Calibration now measures
them: elbow off by **-5.8°**, shoulder -2.4°, wrist roll -2.4°. The grasp point
seemed to sit 2.3 cm from the jaw tips; with the zeros corrected it is 3 mm
away. The URDF was not at fault.

**An arm that flips over, every axis within its limits.** A blue sticker on the
base was taken for the target, and the grasp sent the arm over its own base
into the wall. Joint limits bound each axis separately, and the shoulder may go
to +142°. The whole posture is now checked every cycle (59 µs): no link behind
the base, nothing below the table.

**Feeling the table.** Placed at normal speed, the stick got knocked over: the
arm pushed against the table and shook as it let go. Placing now descends
slowly and freezes on contact, read from the shoulder and elbow load (a drop of
about 40 ‰). The trap: merely starting to move makes the load jump as much as a
contact does, so detection is armed only within 1.2 cm of the expected height,
mid-motion.

**Thinking less.** Planning a grasp took ~100 inverse-kinematics solves (1 s):
the over-constrained oriented IK never reaches its early-exit threshold and
tried all six starting points on every call. From a good starting point one is
enough: **55-90 ms**.

---

## Hand-eye calibration without a printed target

The camera says "object at pixel (712, 383)"; the arm works in metres. The usual
way to bridge the two is to print a checkerboard. Here, **the arm is its own
calibration target**: a green marker on the fixed jaw tip, a pink one on the
moving jaw, and the arm walks them through a 3D grid — including grasp
postures, wrist diving and rolled a quarter turn. At each pose the servo
readings and the markers' image positions are recorded. A hundred and ten
poses in about twelve minutes, unattended.

This is actually preferable to a printed target: that would give you the
camera ↔ target relationship, which still has to be tied back to the arm,
whereas this measures the camera ↔ arm relationship directly.

From this comes a full camera model — focal length, optical centre, position
and orientation in the arm's frame —, both markers' positions on the gripper,
which therefore never had to be measured, and **the zero offsets of axes 2 to
5**: the arm learns its own defects. They are kept only if they improve the
prediction of unseen poses (cross-validation), and go into
`decalages_articulaires.json`, which `materiel/etalonnage.py` loads. A pixel
becomes a ray, intersected with the plane at the object's height: parallax
disappears.

```bash
python -m vision.etalonnage_3d cadrage    # does the work area fit in frame?
python -m vision.etalonnage_3d capturer   # the arm walks a 3D grid
python -m vision.etalonnage_3d ajuster    # model + cross-validated error
python -m apps.suivi --couleur rouge --hauteur 0.10   # object 10 cm tall
python -m apps.tournee --couleur bleu --hauteur 0.055 # pick-and-place loop
python -m apps.tournee --objet "glue stick"   # same, object found by name
```

---

## Safety

Making an arm faster must not make it less careful.

- Every setpoint is bounded by **hand-measured joint limits**, which are safer
  than the URDF's: the elbow is declared there at +96.8° against a real stop at
  +47.7°.
- **Joint velocity and acceleration are bounded**, which removes jerk at source.
- **Cartesian floor**: no setpoint ever goes below 2.5 cm. Joint limits do
  nothing to stop the gripper being driven into the table.
- **Continuous load monitoring**, one axis per cycle: past the threshold,
  everything stops.
- **Emergency stop through a sentinel file**: `touch /tmp/bras-stop` freezes the
  arm from any session without touching the serial bus — two processes
  transmitting on a half-duplex line would garble each other.
- A target the arm cannot reach is **ignored**, not approached as closely as
  possible; so is one outside the **work area** (the calibrated zone).
- **The whole posture is checked every cycle**: no link behind the base,
  nothing below the table, whatever the control mode.
- A grasp whose inverse kinematics is imprecise or whose posture is doubtful
  is **abandoned**, never attempted "anyway".

---

## Getting started

```bash
git clone https://github.com/QuentinMourier/bras-robot.git && cd bras-robot
python3 -m venv --system-site-packages venv
venv/bin/pip install -r requirements.txt

# No hardware at all: the simulated arm, same safeties, same refusals
venv/bin/python -m materiel.test_bras --simu etat
venv/bin/python -m materiel.simulation          # a full pick-and-place cycle
venv/bin/python comprendre_simulation.py        # how all of this works

# With the arm
venv/bin/python -m materiel.test_servos scan
venv/bin/python -m materiel.pilote              # keyboard jogging
venv/bin/python -m apps.suivi --couleur rouge   # tracking and grasping
venv/bin/python -m apps.tournee                 # pick-and-place loop
venv/bin/python -m vision.objets "glue stick"   # what YOLOE sees, height included
```

`comprendre_simulation.py` is a runnable lesson in five steps: state, forward
kinematics, the simulation loop, the inverse problem, and what the simulation
cannot do.

---

## Known limitations

Stated plainly, because they decide what works and what does not.

- **The object's height must be known.** With a single camera a pixel denotes
  a ray, not a point; the height given by `--hauteur` resolves the ambiguity.
  A wrong height shifts the estimated position.
- **The arm sags under its own weight.** The loop drives commanded angles, and
  the real arm stops up to 1.5 cm lower depending on posture. The visual
  correction at the pre-grasp makes up for it when grasping.
- **The approach is not vertical**: 70° from horizontal, vertical saturating
  the wrist over much of the area. A tall narrow object is pinched slightly
  askew.
- **The table is felt 2 to 6 mm after contact**, and not always (one placing
  in five): the load reading is coarse. Harmless for light objects, which
  slide a little in the gripper; release happens at most 1 cm below the
  expected height.
- **The camera model and the learned zeros go together**: rerunning
  `capturer` then `ajuster` updates both.
- **The simulation ignores physics.** No gravity, no contact, no torque: it
  validates geometry and logic, never safety. A trajectory validated in
  simulation can pass straight through the table.
- **No collision detection**, neither with the table nor of the arm with itself.
  Load monitoring is what protects, after the fact.
- **The gripper opens to about 3.5 cm.** Beyond that, an object can only be
  taken by a corner.
- **Some grasp orientations are unreachable** depending on posture: the roll
  turns about the forearm, which constrains the plane the jaws can open in. The
  code detects this and says so rather than closing at the wrong angle.

---

## Next

- The most vertical approach each spot allows, so the object does not pivot
  in the gripper
- Learned detection instead of colour thresholding, and the object's height
  estimated rather than given

---

Code and comments are in French. Commit messages document the measurements and
the dead ends as much as the solutions — that is usually what you can no longer
reconstruct six months later.
