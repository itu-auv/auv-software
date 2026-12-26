"""Prop positions of the Singapore AUV Challenge world (worlds/sauvc_harmonic.sdf).

Limits come from the SAUVC 2027 rulebook (sauvc.org/rulebook, version 2027.4.1). Where
its text gives no number they are read off its arena drawing, which is not to scale.
World axes: origin at the drawing's bottom left corner, x along the 50 m side, y along
the 25 m side, water surface at z = 0.
"""

import math
import random
import xml.etree.ElementTree as ET

GATE_LINE_Y = 12.0  # rule 9.1: about 12 m from the starting side
GATE_X = (22.0, 50.0)  # drawing: 28 m long line
ORANGE_FLARE_X, ORANGE_FLARE_Y = (10.0, 50.0), (4.0, 8.0)  # rule 9.1
# Rule 9.4 allows the flares anywhere in the main arena; the drawing shows this band.
FLARE_X, FLARE_Y = (10.0, 50.0), (12.5, 18.3)
DRUM_OFFSETS = (-3.0, -1.0, 1.0, 3.0)  # along the 8 m mat
FLARE_COLOURS = ("red", "yellow", "blue")
RED_DRUMS = tuple(f"sauvc_drum_red_{i}" for i in (1, 2, 3))

WALL_MARGIN = 1.5  # room for the vehicle between a flare and a wall
FLARE_SPACING = 2.5
START_CLEARANCE = 1.5

STARTS = (
    "starting_zone",
    "gate",
    "flares",
    "drums",
    "surfacing",
    "qualification_1",
    "qualification_2",
    "qualification_3",
)


def floor_z(x):
    """Pool floor under x: 1.28 m deep, then 17.5 m of slope down to 2 m."""
    return -1.28 - 0.72 * min(max((x - 1.8) / 17.5, 0.0), 1.0)


def parse_seed(text):
    """Launch argument to seed: empty = the drawing's layout, or a number, or "random"."""
    if text == "":
        return None
    if text == "random":
        return random.randrange(1_000_000)
    try:
        return int(text)
    except ValueError:
        raise ValueError(
            f'layout_seed must be empty, a whole number or "random", not "{text}"'
        ) from None


def poses(world):
    """{model name: (x, y, z, roll, pitch, yaw)} of the models the world includes."""
    return {
        include.findtext("name"): tuple(
            float(v) for v in include.findtext("pose").split()
        )
        for include in ET.fromstring(world.encode()).iter("include")
    }


def arrange(world, seed=None):
    """The world text with its props moved to the random layout of this seed."""
    if seed is None:
        return world
    old = poses(world)
    new = _random_positions(random.Random(seed), old)
    root = ET.fromstring(world.encode())
    for include in root.iter("include"):
        name = include.findtext("name")
        if name in new:
            x, y = new[name]
            z = old[name][2] - floor_z(old[name][0]) + floor_z(x)
            angles = " ".join(f"{a:.6g}" for a in old[name][3:])
            include.find("pose").text = f"{x:.6f} {y:.6f} {z:.6f} {angles}"
    return ET.tostring(root, encoding="unicode")


def _random_positions(rng, old):
    new = {}
    half_gate = 0.75
    gate = (rng.uniform(GATE_X[0] + half_gate, GATE_X[1] - half_gate), GATE_LINE_Y)
    new["sauvc_gate"] = gate

    # start poses depend only on the gate and the fixed props
    placed = {**old, "sauvc_gate": (*gate, 0, 0, 0, 0)}
    starts = [start_pose(placed, name)[:2] for name in STARTS]

    def place(x_range, y_range, others):
        while True:
            spot = (
                rng.uniform(x_range[0] + WALL_MARGIN, x_range[1] - WALL_MARGIN),
                rng.uniform(*y_range),
            )
            if all(math.dist(spot, s) >= START_CLEARANCE for s in starts) and all(
                math.dist(spot, o) >= FLARE_SPACING for o in others
            ):
                return spot

    radius = 0.075
    new["sauvc_orange_flare"] = place(
        ORANGE_FLARE_X,
        (ORANGE_FLARE_Y[0] + radius, ORANGE_FLARE_Y[1] - radius),
        [old["sauvc_surfacing_square"][:2]],
    )

    taken = [gate]
    for colour in FLARE_COLOURS:
        spot = place(FLARE_X, FLARE_Y, taken)
        taken.append(spot)
        new[f"sauvc_flare_{colour}"] = new[f"sauvc_golf_ball_{colour}"] = spot

    mat_x, mat_y = old["sauvc_target_mat"][:2]
    offsets = rng.sample(DRUM_OFFSETS, len(DRUM_OFFSETS))
    for name, offset in zip(("sauvc_drum_blue", *RED_DRUMS), offsets):
        new[name] = (mat_x + offset, mat_y)
    new["sauvc_pinger"] = new[rng.choice(RED_DRUMS)]
    return new


def start_pose(world_poses, start):
    """(x, y, yaw) from which the vehicle begins the named part of the course."""
    north = math.pi / 2  # from the starting side towards the drums
    if start == "starting_zone":
        x, y = world_poses["sauvc_starting_zone"][:2]
        return x, y, north
    if start == "gate":
        return world_poses["sauvc_gate"][0], GATE_LINE_Y - 2.8, north
    if start == "flares":  # just through the gate
        return world_poses["sauvc_gate"][0], GATE_LINE_Y + 1.0, north
    if start == "drums":
        x, y = world_poses["sauvc_target_mat"][:2]
        return x, y - 2.7, north
    if start == "surfacing":
        x, y = world_poses["sauvc_surfacing_square"][:2]
        return x + 4.0, y, math.pi
    if start in STARTS:
        x, y = world_poses[start.replace("qualification", "sauvc_qualification_start")][
            :2
        ]
        return x + 0.7, y, 0.0
    raise ValueError(
        f"unknown start {start!r} for the sauvc world; use one of {STARTS}"
    )
