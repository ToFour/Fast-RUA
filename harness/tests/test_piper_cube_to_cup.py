"""Task sequence tests without a ROS node or hardware."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from piper_cube_to_cup import run


class Robot:
    def __init__(self):
        self.moves = []
        self.width = .060
        self.closed = .024
        self.error = False
        self.pose = (0, 0, .20)
        self.angles = (0, 0, 0)

    def look(self, cam):
        pass

    def wait(self, steps):
        pass

    def state(self, arm):
        return Obj(controller={"error": self.error}, width_m=self.width,
                   at=self.pose, angles=self.angles)

    def find(self, cam, label):
        return [Obj(score=.95, label=label, box=(302, 149, 346, 208))]

    def measure(self, mask, cams):
        if mask.label == "yellow cube":
            return Obj(found=True, center_xyz=(.486, .025, .012), top=.018, size=(.025, .023, .01))
        return Obj(found=True, center_xyz=(.305, .14, .04), top=.06, size=(.065, .05, .04))

    def to_world(self, cam, pixel, z):
        return Obj(xyz=(.305, .133, z))

    def gripper(self, arm, opening):
        self.moves.append((arm, opening, self.pose))
        self.width = self.closed if opening == "close" else .065

    def goto(self, arm, xyz, pitch, yaw, roll, dry_run):
        if not dry_run:
            self.moves.append((arm, "goto", xyz))
            self.pose, self.angles = xyz, (pitch, yaw, roll)


class Task(unittest.TestCase):
    def setUp(self):
        self.r = Robot()
        self.base = [.642, -.283]

    def test_preview(self):
        run(self.r, self.base)
        self.assertFalse(self.r.moves)

    def test_sequence(self):
        run(self.r, self.base, True)
        self.assertEqual({a for a, _, _ in self.r.moves}, {"right"})
        commands = [(op, at) for _, op, at in self.r.moves if op != "goto"]
        self.assertEqual([op for op, _ in commands], ["open", "close", "open"])
        self.assertEqual(commands[1][1], [.486, .025, .015])
        self.assertEqual(commands[2][1], [.305, .133, .130])

    def test_empty(self):
        self.r.closed = 0
        with self.assertRaisesRegex(RuntimeError, "Unconfirmed close"):
            run(self.r, self.base, True)
        self.assertEqual(self.r.moves[-1][1], "close")

    def test_fault(self):
        self.r.error = True
        with self.assertRaisesRegex(RuntimeError, "error"):
            run(self.r, self.base, True)
        self.assertFalse(self.r.moves)

    def test_missing(self):
        with patch.object(self.r, "find", return_value=[]), self.assertRaises(RuntimeError):
            run(self.r, self.base, True)
        self.assertFalse(self.r.moves)


if __name__ == "__main__":
    unittest.main()
