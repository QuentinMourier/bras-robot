# SO-ARM101 robotic arm — vision-guided grasping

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

---

## What it does

An object sits on the table. The camera finds it, its calibrated model turns the
pixel into a position in the arm's frame at the object's height, inverse kinematics computes the joint
angles, and a 50 Hz control loop brings the gripper onto it without a single
jolt. On command, the jaws rotate perpendicular to the object and close on it.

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
  etalonnage_3d.py  automatic hand-eye calibration, 3D camera model

apps/            applications
  suivi.py         tracks a target live, grasps it on command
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
collected automatically over 69 poses, gives a **2.5 mm** cross-validated median
(90 % of points under 7 mm), whatever the object's height.

---

## Hand-eye calibration without a printed target

The camera says "object at pixel (712, 383)"; the arm works in metres. The usual
way to bridge the two is to print a checkerboard. Here, **the arm is its own
calibration target**: a green marker is stuck to the tip of one jaw, the arm
walks it through a 3D grid, and at each pose the joint angles actually read
from the servos are recorded alongside the marker's position in the image.
Some sixty poses in about ten minutes, unattended.

This is actually preferable to a printed target: that would give you the
camera ↔ target relationship, which still has to be tied back to the arm,
whereas this measures the camera ↔ arm relationship directly.

From this comes a full camera model — focal length, optical centre, position
and orientation in the arm's frame — plus the marker's position on the gripper,
which therefore never had to be measured. A pixel becomes a ray, intersected
with the plane at the object's height: parallax disappears.

```bash
python -m vision.etalonnage_3d cadrage    # does the work area fit in frame?
python -m vision.etalonnage_3d capturer   # the arm walks a 3D grid
python -m vision.etalonnage_3d ajuster    # model + cross-validated error
python -m apps.suivi --couleur rouge --hauteur 0.10   # object 10 cm tall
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
  possible.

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
  the real arm stops up to 1.5 cm lower depending on posture.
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

- Visual servoing at the end of the approach: correct the gripper ↔ object
  offset directly in the image, using the gripper's marker
- Learned detection instead of colour thresholding
- A fully autonomous grasp sequence, from spotting to placing

---

Code and comments are in French. Commit messages document the measurements and
the dead ends as much as the solutions — that is usually what you can no longer
reconstruct six months later.
