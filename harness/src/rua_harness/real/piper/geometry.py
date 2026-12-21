"""World-frame PiPER geometry from a station calibration export."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


ARMS = ("left", "right")
CAMS = ("head", "left_wrist", "right_wrist")
GAP = .070


def rigid(value):
    t = np.asarray(value, float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(t[:3, :3]) < .999):
        raise ValueError("invalid rigid transform")
    return t


class Station:
    def __init__(self, site, calibration):
        setup = json.loads((Path(site) / "station.local.json").read_text())
        root = Path(calibration)
        arms = json.loads((root / "calibration.json").read_text())
        head = json.loads((root / "head_to_table.json").read_text())
        self.serials = setup["camera_serials"]
        if (arms["station_id"] != setup["station_id"] or head["station_id"] != setup["station_id"]
                or head["camera_serial"] != self.serials["head"]
                or head["generated_at"] != arms["lifecycle"]["generated_at"]
                or not head["all_quality_gates_passed"] or not arms["lifecycle"]["all_quality_gates_passed"]
                or setup["can_interfaces"] != {"left": "can0", "right": "can1"}):
            raise ValueError("station or calibration mismatch")
        self.intrinsics = {"head": head["intrinsics"]}
        for arm in ARMS:
            meta = arms["arms"][arm]["metadata"]
            if meta["camera_serial"] != self.serials[arm + "_wrist"]:
                raise ValueError("wrist serial mismatch")
            self.intrinsics[arm + "_wrist"] = meta["intrinsics"]
        self.active = arms["lifecycle"]["state"] == "active" and head["status"] == "active"
        self.depth_scale_correction = {"head": float(head.get("migration_delta", {}).get("depth_scale_correction", 1.0)),
                                       "left_wrist": 1.0, "right_wrist": 1.0}
        if not .9 < self.depth_scale_correction["head"] < 1.1:
            raise ValueError("invalid calibrated depth correction")
        self.head = rigid(head["T_world_from_camera"])
        self.models = {a: Arm(arms["arms"][a]) for a in ARMS}


class Arm:
    def __init__(self, cfg):
        self.base = rigid(cfg["T_world_from_arm_base"])
        self.wrist = rigid(cfg["T_gripper_from_camera"])
        self.tool = np.eye(4)
        # Gripper +Z approach, Y finger line. Harness uses approach as column 0.
        self.tool[:3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
        self.tool[:3, 3] = cfg["tcp_ab_midpoint_in_gripper_m"]
        rigid(self.tool)
        fk = cfg["fk"]["calibrated_fk"]
        self.origins = []
        for joint in fk["joint_origins"]:
            t = np.eye(4)
            t[:3, :3] = R.from_euler("xyz", joint["rpy_rad"]).as_matrix()
            t[:3, 3] = joint["xyz_m"]
            self.origins.append(rigid(t))
        self.offset = np.asarray(fk["joint_zero_offsets_rad"])
        if len(self.origins) != 6 or self.offset.shape != (6,) or not np.isfinite(self.offset).all():
            raise ValueError("expected six PiPER joints")

    def chain(self, q):
        t = self.base
        out = []
        for origin, angle in zip(self.origins, q + self.offset):
            c, s = math.cos(angle), math.sin(angle)
            t = t @ origin
            t[:3, :3] = t[:3, :3] @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            out.append(t)
        return out

    def tcp(self, q):
        return self.chain(q)[-1] @ self.tool


def arc_poses(start, center, axis, angle):
    """World TCP samples for the official three-pose move_c interface."""
    def at(turn):
        rot = R.from_rotvec(axis * turn).as_matrix()
        pose = start.copy()
        pose[:3, :3] = rot @ start[:3, :3]
        pose[:3, 3] = center + rot @ (start[:3, 3] - center)
        return pose

    return [start, at(angle / 2), at(angle)]
