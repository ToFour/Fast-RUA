"""The sandbox sees only this RPC surface, never ROS or camera handles."""
from ...benches.results import Move, Status
from ..franka.robolab_proxy import Robot as CameraAPI


class Robot(CameraAPI):
    def goto(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None,
             grip=None, speed=None, dry_run=False):
        return self._call("goto", (arm, xyz), dict(by=by, pitch=pitch, yaw=yaw,
                          roll=roll, grip=grip, speed=speed, dry_run=dry_run))

    def arc(self, arm, center, angle, *, axis="z", grip=None, speed=None, dry_run=False):
        return self._call("arc", (arm, center, angle),
                          dict(axis=axis, grip=grip, speed=speed, dry_run=dry_run))

    def gripper(self, arm, opening):
        return self._call("gripper", (arm, opening), {})

    def home(self, arm="both"):
        return self._call("home", (arm,), {})

    def state(self, arm="both"):
        return self._call("state", (arm,), {})

    def find(self, cam="head", text=None, **kwargs):
        return super().find(cam, text, **kwargs)

    def to_pixel(self, xyz, cam="head"):
        return super().to_pixel(xyz, cam)

    def image(self, cam="head"):
        return super().image(cam)

    def depth(self, cam="head"):
        return super().depth(cam)

    def camera(self, cam="head"):
        return super().camera(cam)


class PiperStatus(Status):
    """Keep Status compatible with ArmHost.point_of and expose driver diagnostics."""

    def __repr__(self):
        return f"{super().__repr__()}\ncontroller: {self.controller}"

    __str__ = __repr__



class PiperMove(Move):
    """Do not infer reachability or a stopped motion from a ROS submission."""

    def __init__(self, *, controller, **kwargs):
        super().__init__(**kwargs)
        self.controller = controller

    def __repr__(self):
        if self.dry_run:
            return f"Preview target={self.target} angles={self.target_angles}. {self.why}"
        if self.reached:
            return f"Reached target={self.target} at={self.at} angles={self.angles}. {self.why}"
        diag = f"\ncontroller: {self.controller}" if self.controller["error"] else ""
        return f"Submitted target={self.target} angles={self.target_angles} snapshot={self.at}. {self.why}{diag}"

    __str__ = __repr__
