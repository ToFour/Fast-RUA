"""Two ArmHosts, one world, shared RGB-D scene and episode budget."""
import time
import numpy as np

from ...benches.armhost import ArmHost, camera_checker
from ...benches.pose import angles_of, turn_deg
from ...errors import Refused
from ...kernel.host import CallFailed
from ...runtime.session import Session
from ...vision.rgbd import DepthScene
from .cameras import Cameras
from .controller import Ros
from .proxy import PiperMove, PiperStatus
from .geometry import ARMS, CAMS, GAP, arc_poses


class HandScene:
    def __init__(self, scene, arm):
        self.scene, self.arm = scene, arm

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def grasped(self, tcp):
        self.scene.grasped(tcp, hand=self.arm)

    def released(self, tcp):
        self.scene.released(tcp, hand=self.arm)


class Host(ArmHost):
    cams = CAMS
    aliases = {"over_shoulder": "head", "wrist_left": "left_wrist", "wrist_right": "right_wrist"}
    finger_stroke_m = GAP
    step_s = 1/15

    def __init__(self, backend, attach, log):
        opening = backend.proprio["width"] / GAP
        super().__init__(backend, dict(start=backend.proprio, level=1-2*opening,
                         facts=dict(instruction=backend.parent.instruction)), attach=attach, log=log)
        self.asked = angles_of(self.start_tcp[:3, :3])
        self.scene = HandScene(backend.parent.scene, backend.arm)

    def views(self, cams=None):
        return self.session.parent.views(cams)

    def _state(self):
        result = PiperStatus(**vars(super()._state()))
        result.controller = self.session.parent.ros.status[self.session.arm].copy()
        return result

    def _move(self, res, *args, **kwargs):
        result = super()._move(res, *args, **kwargs)
        result.notes.append(res["reach"]["why"])
        return PiperMove(controller=self.session.parent.ros.status[self.session.arm].copy(), **vars(result))

    def _gripper(self, opening):
        result = super()._gripper(opening)
        result.notes.append("Submitted asynchronously. Recheck width before inferring contact.")
        result.controller = self.session.parent.ros.status[self.session.arm].copy()
        if result.controller["error"]:
            result.notes.append(str(result.controller))
        return result

    def _home(self):
        result = super()._home()
        self.asked = angles_of(self.start_tcp[:3, :3])
        result.notes.append("move_j submitted. Offset is a snapshot, arrival unchecked.")
        result.controller = self.session.parent.ros.status[self.session.arm].copy()
        if result.controller["error"]:
            result.notes.append(str(result.controller))
        return result


class Backend:
    GOTO_TIMEOUT = 30.0
    START_GRACE = .25

    def __init__(self, parent, arm, state):
        self.parent, self.arm = parent, arm
        self.model = parent.station.models[arm]
        self.proprio = self.observe(state)
        self.home = self.proprio["tcp"].copy()
        self.home_q = state[arm][:6].copy()

    def observe(self, state):
        v = state[self.arm]
        return dict(tcp=self.model.tcp(v[:6]), width=float(v[6]))

    @property
    def step(self):
        return self.parent.step

    @property
    def step_limit(self):
        return self.parent.step_limit

    @property
    def over(self):
        return self.parent.over

    def over_reason(self):
        return "PiPER step budget exhausted"

    def call(self, op, **kw):
        session = self.parent
        if op == "wait":
            n = kw["n"]
            time.sleep(n / 15)
            session.step += n
            session.cameras.cache.clear()
            return dict(result=dict(steps=n))

        tcp = self.observe(session.state)["tcp"]
        dry = kw.pop("dry_run", False)
        speed = kw.pop("speed", None)
        opening = kw.pop("grip", None)
        if op == "home":
            topic, target, goal = "move_j", self.home_q, self.home
        elif op == "gripper":
            opening = kw["opening"]
            topic, target, goal = "gripper", opening * GAP, tcp
        elif op == "goto":
            topic, target, goal = "move_p", kw["pose"], kw["pose"]
        elif op == "arc":
            poses = arc_poses(tcp, **kw)
            goal = poses[-1]
            # An axial rotation has no circle through three distinct flange positions.
            tool_inv = np.linalg.inv(self.model.tool)
            xyz = np.array([(pose @ tool_inv)[:3, 3] for pose in poses])
            if np.allclose(xyz, xyz[0], atol=1e-10, rtol=0):
                topic, target = "move_p", goal
            else:
                topic, target = "move_c", poses
        else:
            raise ValueError(f"unknown Piper operation {op}")

        note = " Driver speed_percent applies; per-command speed ignored." if speed is not None else ""
        if dry:
            from .preview import preview
            targets = target[1:] if topic == "move_c" else [goal]
            reach = preview(self.model, session.state[self.arm][:6], targets)
            return dict(result=dict(end=goal, moved=False, steps=0, reach=reach))
        if not session.allow_motion:
            raise Refused("read-only PiPER session")
        session.cameras.cache.clear()
        if opening is not None and op != "gripper":
            self._submit("gripper", opening * GAP)
        self._submit(topic, target, wait_for_goal=op == "goto")
        if op != "goto":
            session.step += 1
        obs = self.observe(session.state)
        err = float(np.linalg.norm(obs["tcp"][:3, 3] - goal[:3, 3]))
        deg = turn_deg(obs["tcp"][:3, :3], goal[:3, :3])
        why = (f"move_p reached. Error {err*1000:.2f} mm / {deg:.2f} deg."
               if op == "goto" else f"{topic} submitted asynchronously. Arrival unchecked.") + note
        res = dict(end=goal, goal=goal, reach=dict(ok=True, why=why), moved=True,
                   reached=op == "goto", blocked=False, steps=1, err_m=err, err_deg=deg,
                   home_m=err, home_deg=deg)
        if op == "gripper":
            # The initial width sample cannot confirm a completed grasp.
            res.update(width=obs["width"], level=1 - 2 * obs["width"] / GAP, goal=1 - 2 * opening)
        return dict(result=res, proprio=obs)

    def _wait_goto(self, goal):
        """Confirm a new idle state and measured TCP, even for moves shorter than one poll."""
        ros = self.parent.ros
        started = time.monotonic()
        deadline = started + self.GOTO_TIMEOUT
        stable = 0
        detail = "no fresh feedback"
        while time.monotonic() < deadline:
            # The driver republishes cached samples. Require both source stamps
            # to advance beyond this poll, not just a new ROS callback.
            state = ros.read(arms=(self.arm,), after_ns=time.time_ns(),
                             timeout=min(1.5, max(0, deadline - time.monotonic())))
            self.parent.state.update(state)
            status = ros.status[self.arm]
            tcp = self.observe(state)["tcp"]
            err = np.linalg.norm(tcp[:3, 3] - goal[:3, 3])
            deg = turn_deg(tcp[:3, :3], goal[:3, :3])
            detail = f"error {err*1000:.2f} mm / {deg:.2f} deg, controller={status}"
            elapsed = time.monotonic() - started
            # A previous rejection can still be visible as the driver accepts a new goal.
            if status["error"] and elapsed >= self.START_GRACE:
                raise RuntimeError(f"{self.arm} move_p controller error after submission: {detail}")
            idle = status.get("motion_status") == "0" and not status["error"]
            stable = stable + 1 if idle and err <= .005 and deg <= np.degrees(.02) else 0
            if stable >= 2 and elapsed >= self.START_GRACE:
                return
            time.sleep(.05)
        raise RuntimeError(f"{self.arm} move_p timed out, arrival unconfirmed: {detail}")

    def _submit(self, topic, target, *, wait_for_goal=False):
        ros = self.parent.ros

        def report(phase):
            status = ros.status[self.arm]
            if status["error"]:
                # Diagnostics have no command ID. A sample may describe an earlier goal.
                self.parent.hosts[self.arm].log(dict(
                    kind="piper_diagnostic", arm=self.arm, topic=topic,
                    phase=phase, controller=status.copy()))

        report("before publish")
        ros.submit(self.arm, topic, target)
        if wait_for_goal:
            self.parent.step += 1
            try:
                self._wait_goto(target)
            except RuntimeError as exc:
                self.parent.hosts[self.arm].log(dict(kind="piper_goto_failed", arm=self.arm,
                                                      target=target, reason=str(exc)))
                raise
            finally:
                report("after publish")
        else:
            self.parent.state.update(ros.read(arms=(self.arm,)))
            report("after publish")


class PiperSession(Session):
    bench = "piper"
    proxy = "rua_harness.real.piper.proxy"
    step_limit = 2000
    step = 0

    def __init__(self, station, instruction, allow_motion=False):
        super().__init__({"task_name": "piper"})
        self.station, self._instruction, self.allow_motion = station, instruction, allow_motion
        self.ros = self.cameras = self.scene = None

    @property
    def instruction(self):
        return self._instruction

    def open(self, settings, rec, attach):
        self.ros = Ros(self.station, self.allow_motion)
        self.state = self.ros.read(5)
        self.cameras = Cameras(self.ros)
        self.scene = DepthScene(settings.sam3_url, cams=list(CAMS),
                                check_cam=camera_checker(CAMS, Host.aliases), log=rec.event)
        self.hosts = {a: Host(Backend(self, a, self.state), attach, rec.event) for a in ARMS}
        self.scene.bind(self.views, hands={a: host._tcp for a, host in self.hosts.items()})
        if self.allow_motion:
            self.ros.ensure_control_enabled()
        self.perception = True

    def views(self, cams=None):
        return self.cameras.views(cams, self.step)

    def dispatch(self, name, args, kwargs):
        try:
            if name == "look":
                self.cameras.cache.clear()
            if name in ("state", "home", "goto", "arc", "gripper"):
                arm, *rest = args
                if arm == "both" and name in ("home", "state"):
                    return {a: self.dispatch(name, (a,), kwargs) for a in ARMS}
                if arm not in ARMS:
                    raise Refused("specify left or right")
                self.state.update(self.ros.read(arms=(arm,)))
                host = self.hosts[arm]
                host.proprio = host.session.observe(self.state)
                return host.dispatch(name, tuple(rest), kwargs)
            if name == "task":
                return dict(instruction=self.instruction, read_only=not self.allow_motion,
                            arms=ARMS, cameras=CAMS, step=self.step, step_limit=self.step_limit)
            return self.hosts["left"].dispatch(name, args, kwargs)
        except Refused as exc:
            raise CallFailed("NotExecuted", str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise CallFailed("RobotError", str(exc)) from exc

    def card(self, settings):
        task = self.dispatch("task", (), {})
        return f"{task}\nInitial state: {self.dispatch('state', ('both',), {})}", task

    def nudge_text(self):
        return ("This is a physical robot without an automatic success judge. "
                "Inspect the current scene, continue if useful, and call finish "
                "with an accurate summary when the attempt is complete or blocked.")

    def timing_note(self):
        return "This is a physical scene that can change while you think."

    def frames(self):
        return {n: v.image for n, v in self.views().items()}

    def start_pictures(self):
        return list(self.frames().items())

    @property
    def over(self):
        return self.step >= self.step_limit

    @property
    def verdict(self):
        return dict(success=None, step=self.step, step_limit=self.step_limit)

    def conclude(self, timeout_s):
        return self.verdict

    def close(self):
        for obj in (self.scene, self.cameras, self.ros):
            if obj is not None:
                obj.close()
