"""Pick the yellow cube into the upright red cup on one-vla-2. Preview by default."""
import argparse
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rua_harness.benches.pose import rotation_of
from rua_harness.real.piper.geometry import Station
from rua_harness.real.piper.proxy import Robot
from rua_harness.real.piper.session import PiperSession

ARM = "right"


def locate(robot):
    robot.look("head")
    objects = []
    for label in ("yellow cube", "red cup"):
        masks = [m for m in robot.find("head", label) if m.score >= .65]
        if len(masks) != 1:
            raise RuntimeError(f"Expected one {label}, found {len(masks)}")
        item = robot.measure(masks[0], cams=["head"])
        if not item.found or not np.isfinite([*item.center_xyz, item.top, *item.size]).all():
            raise RuntimeError(f"Missing RGB-D measurement: {label}")
        print(masks[0], item, flush=True)
        objects.append((masks[0], item))
    return objects


def plan(robot, base_xy):
    (_, cube), (mask, cup) = locate(robot)
    if not (.010 <= cube.top <= .040 and .015 <= cube.size[1] <= .040
            and .04 <= cup.top <= .11 and .045 <= cup.size[0] <= .10):
        raise RuntimeError("Measurements inconsistent with the tabletop cube and cup")
    pick = np.array(cube.center_xyz[:2])
    # The cup's visible body includes the near wall. Project the upper round rim
    # separately. The slanted camera sees a slightly compressed vertical diameter.
    x0, y0, x1, y1 = mask.box
    rim_pixel = ((x0 + x1) / 2, y0 + .45 * (x1 - x0))
    rim_z = max(.075, cup.top)
    rim = np.array(robot.to_world("head", rim_pixel, z=rim_z).xyz[:2])
    if np.linalg.norm(rim - cup.center_xyz[:2]) > .025 or y1 <= rim_pixel[1]:
        raise RuntimeError("Cup opening ambiguous")
    if np.linalg.norm(pick - rim) < .10:
        raise RuntimeError("Cube and cup too close for this approach")
    # Align the tilted wrist radially from the right base. All units are m and deg.
    def yaw(xy):
        dx, dy = xy - base_xy
        return math.degrees(math.atan2(dy, dx))

    low = float(np.clip(cube.top * .72, .015, .023))
    transit = rim_z + .055
    mid = (pick + rim) / 2
    return [
        ("approach", pick, .105, 80, yaw(pick)),
        ("align", pick, .050, 90, yaw(pick)),
        ("pick", pick, low, 90, yaw(pick)),
        ("lift", pick, .055, 90, yaw(pick)),
        ("clear", pick, transit, 78, yaw(pick)),
        ("transfer", mid, transit, 68, yaw(mid)),
        ("release", rim, transit, 60, yaw(rim)),
        ("withdraw", mid, transit, 68, yaw(mid)),
        ("away", pick, transit, 78, yaw(pick)),
    ]


def feedback(robot):
    state = robot.state(ARM)
    if state.controller["error"]:
        raise RuntimeError(str(state.controller))
    return state


def wait_pose(robot, xyz, pitch, yaw):
    # Recheck stability across multiple samples after synchronous goto.
    wanted = rotation_of(pitch, yaw, 0)
    consecutive = 0
    for _ in range(80):
        robot.wait(3)
        state = feedback(robot)
        delta = wanted.T @ rotation_of(*state.angles)
        angle = math.degrees(math.acos(np.clip((np.trace(delta)-1)/2, -1, 1)))
        if np.linalg.norm(np.asarray(state.at) - xyz) < .005 and angle < 5:
            consecutive += 1
            if consecutive == 3:
                return state
        else:
            consecutive = 0
    raise RuntimeError(f"Unconfirmed pose {xyz}, last feedback {state}")


def grip(robot, opening):
    robot.gripper(ARM, opening)
    widths = []
    for _ in range(25):
        robot.wait(3)
        width = feedback(robot).width_m
        widths.append(width)
        if len(widths) >= 4 and np.ptp(widths[-3:]) < .001:
            if opening == "open" and width > .050:
                return width
            if opening == "close" and .012 < width < .043:
                return width
    raise RuntimeError(f"Unconfirmed {opening}, measured width {width:.4f} m")


def run(robot, base_xy, execute=False):
    steps = plan(robot, np.asarray(base_xy))
    held = None
    if execute:
        feedback(robot)
        grip(robot, "open")
    for name, xy, z, pitch, yaw in steps:
        xyz = [*map(float, xy), z]
        result = robot.goto(ARM, xyz=xyz, pitch=pitch, yaw=yaw, roll=0, dry_run=not execute)
        print(name, result, flush=True)
        if not execute:
            continue
        state = wait_pose(robot, xyz, pitch, yaw)
        if held is not None and abs(state.width_m - held) > .005:
            raise RuntimeError(f"Grasp width changed during {name}, stopping sequence")
        if name == "pick":
            held = grip(robot, "close")
        elif name == "release":
            grip(robot, "open")
            held = None
    if execute:
        robot.look("head")
        for label in ("red cup", "yellow cube"):
            print("After release:", robot.find("head", label))
        print("Release sequence complete. Inspect the final image to confirm placement.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Send physical motion commands")
    parser.add_argument("--site", type=Path, default=os.getenv("PIPER_SITE", "station"))
    args = parser.parse_args()
    station = Station(args.site, args.site / "active")
    session = PiperSession(station, __doc__, allow_motion=args.execute)
    try:
        session.open(SimpleNamespace(sam3_url="http://127.0.0.1:18300"),
                     SimpleNamespace(event=lambda e: None), lambda *args: None)
        robot = Robot(session.dispatch)
        run(robot, station.models[ARM].base[:2, 3], args.execute)
        if args.execute:
            from PIL import Image
            path = Path("runs/cube-to-red-cup/after.png")
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(robot.image("head")).save(path)
            print(path)
    finally:
        session.close()


if __name__ == "__main__":
    main()
