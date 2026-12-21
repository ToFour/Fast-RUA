"""Offline integration of Proxy, dispatch, ArmHost, native messages and response bookkeeping."""
import unittest
from pathlib import Path
from types import SimpleNamespace
import os
import numpy as np

from rua_harness.real.piper.geometry import Station, ARMS
from rua_harness.real.piper.session import PiperSession, Backend, Host
from rua_harness.real.piper.proxy import Robot
from rua_harness.kernel.host import CallFailed


class FakeRos:
    def __init__(self, station):
        self.station = station
        self.values = {a: np.array([0, .3, -.3, 0, .3, 0, .06]) for a in ARMS}
        self.commands = []
        self.status = {a: dict(error=False, arm_status="0", err_status="0", motion_status="0") for a in ARMS}
        self.reads = []

    def read(self, arms=ARMS, *, after_ns=None, timeout=1.5):
        self.reads.append(arms)
        return {a: self.values[a].copy() for a in arms}

    def submit(self, arm, topic, target):
        self.commands.append((arm, topic, target))
        if topic == "gripper":
            self.values[arm][6] = target


class Contract(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ["PIPER_SITE"])
        station = Station(root, root / "active")
        s = PiperSession(station, "Offline API test", True)
        s.ros = FakeRos(station)
        s.state = s.ros.read()
        s.cameras = SimpleNamespace(cache={})
        s.scene = SimpleNamespace(grasped=lambda *a, **k:None, released=lambda *a, **k:None)
        s.hosts = {a:Host(Backend(s,a,s.state),lambda *a:None,lambda *a:None) for a in ARMS}
        self.s, self.r = s, Robot(s.dispatch)

    def test_both_arms_motion_and_grip(self):
        for a in ARMS:
            before=self.s.ros.read()
            out=self.r.goto(a,by=[0,0,.001])
            self.assertTrue(out.moved)
            self.assertTrue(out.reached)
            other=ARMS[1-ARMS.index(a)]
            np.testing.assert_equal(before[other],self.s.ros.read()[other])
            center=self.s.hosts[a]._tcp()[:3,3].copy()
            self.assertTrue(self.r.arc(a,center,.05).moved)
            self.assertAlmostEqual(self.r.gripper(a,"close").width_m,0)
            self.assertAlmostEqual(self.r.gripper(a,"open").width_m,.07)
        self.assertEqual(set(self.r.home("both")),set(ARMS))
        for a in ARMS:
            self.assertLess(self.r.state(a).home_mm,1)

    def test_dry_run_and_rejections(self):
        for a in ARMS:
            near = self.r.goto(a, by=[0,0,.001], dry_run=True)
            self.assertTrue(near.reached and near.ok)
            self.assertIn("min margin", near.why)
            far = self.r.goto(a, xyz=[9,9,9], grip="open", dry_run=True)
            self.assertFalse(far.moved or far.reached)
            self.assertIn("no solution found", far.why)
        self.assertEqual(self.s.step, 0)
        self.assertEqual(self.s.ros.commands,[])
        for call in (lambda:self.r.goto("other",by=[0,0,.001]),
                     lambda:self.r.gripper("left",2),
                     lambda:self.r.arc("left",[0,0,0],0),
                     lambda:self.r.wait(401)):
            with self.assertRaises(CallFailed):
                call()
        self.s.allow_motion=False
        for call in (lambda:self.r.goto("left",by=[0,0,.001]),
                     lambda:self.r.gripper("right","open"),
                     lambda:self.r.home("both")):
            with self.assertRaises(CallFailed):
                call()
        self.assertEqual(self.s.ros.commands,[])

    def test_preview_does_not_gate_submission(self):
        from unittest.mock import patch
        self.s.ros.status["right"].update(error=True, message="previous fault")
        goal = dict(xyz=[9, 9, 9], pitch=90, yaw=0, roll=0)
        preview = self.r.goto("right", **goal, dry_run=True)
        self.assertFalse(preview.reached)
        self.assertNotIn("previous fault", str(preview))
        self.assertEqual(self.s.ros.commands, [])
        with patch("rua_harness.real.piper.preview.preview", side_effect=AssertionError):
            with self.assertRaisesRegex(CallFailed, "previous fault"):
                self.r.goto("right", **goal)
        self.assertEqual(len(self.s.ros.commands), 1)
        arm, topic, pose = self.s.ros.commands[0]
        self.assertEqual((arm, topic), ("right", "move_p"))
        np.testing.assert_equal(pose[:3, 3], goal["xyz"])

    def test_arc_preview(self):
        tcp = self.s.hosts["left"]._tcp()
        out = self.r.arc("left", tcp[:3,3], .05, dry_run=True)
        self.assertIn("midpoint:", out.why)
        self.assertIn("end:", out.why)
        self.assertTrue(out.reached)
        self.assertEqual(self.s.ros.commands, [])

    def test_native_pose_roundtrip(self):
        from rua_harness.real.piper.controller import point_flange_target
        for arm in ARMS:
            model = self.s.station.models[arm]
            q = self.s.ros.values[arm][:6]
            target = model.tcp(q)
            native = point_flange_target(self.s.station, arm, target)
            np.testing.assert_allclose(model.base @ native @ model.tool, target, atol=1e-12)
            np.testing.assert_allclose(model.base @ native, model.chain(q)[-1], atol=1e-12)

    def test_direct_dispatch(self):
        ros = self.s.ros
        goal = self.s.hosts["left"]._tcp()[:3, 3]
        out = self.r.goto("left", xyz=goal, speed=.01, grip=.5)
        self.assertTrue(out.moved)
        self.assertIn("speed", str(out))
        self.assertEqual([c[1] for c in ros.commands], ["gripper", "move_p"])
        self.assertAlmostEqual(ros.commands[0][2], .035)
        np.testing.assert_allclose(ros.commands[1][2][:3, 3], goal)
        self.r.arc("left", [0, 0, 0], 90)
        _, topic, poses = ros.commands[-1]
        self.assertEqual(topic, "move_c")
        self.assertEqual(len(poses), 3)
        np.testing.assert_allclose(poses[2][:2, 3], [-poses[0][1, 3], poses[0][0, 3]])
        self.r.home("left")
        self.assertEqual(ros.commands[-1][1], "move_j")
        np.testing.assert_equal(ros.commands[-1][2], ros.values["left"][:6])
        self.assertTrue(all(a == ("left",) for a in ros.reads[1:]))

    def test_driver_error_is_per_arm_and_observable(self):
        ros = self.s.ros
        ros.status["right"].update(error=True, arm_status="4", message="limit")
        self.assertEqual(self.r.state("right").controller["arm_status"], "4")
        events = []
        self.s.hosts["right"].log = events.append
        self.assertTrue(self.r.gripper("right", "open").controller["error"])
        with self.assertRaisesRegex(CallFailed, "limit"):
            self.r.goto("right", by=[0, 0, .01], grip="open")
        self.r.arc("right", [0, 0, 0], 10)
        self.assertTrue(self.r.home("right").controller["error"])
        self.assertEqual([c[1] for c in ros.commands],
                         ["gripper", "gripper", "move_p", "move_c", "move_j"])
        phases = [e["phase"] for e in events if e["kind"] == "piper_diagnostic"]
        self.assertEqual(phases, ["before publish", "after publish"] * 5)
        self.r.goto("left", by=[0, 0, .001])
        self.assertEqual(ros.commands[-1][0], "left")
        ros.status["right"].update(error=False, arm_status="0", ctrl_mode="0")
        self.r.home("right")

    def test_rotation_only(self):
        tcp = self.s.hosts["left"]._tcp()
        center = (tcp @ np.linalg.inv(self.s.station.models["left"].tool))[:3, 3]
        preview = self.r.arc("left", center, 10, dry_run=True)
        self.assertTrue(preview.reached)
        self.assertNotIn("midpoint:", preview.why)
        self.assertFalse(preview.moved)
        self.r.arc("left", center, 10)
        self.assertEqual(self.s.ros.commands[-1][1], "move_p")

    def test_after_publish_error(self):
        ros = self.s.ros
        submit = ros.submit
        def fail(*args):
            submit(*args)
            ros.status["left"].update(error=True, err_status="16")
        ros.submit = fail
        with self.assertRaisesRegex(CallFailed, "err_status.*16"):
            self.r.goto("left", by=[0, 0, .001])
            self.r.gripper("left", "close")
        self.assertEqual(len(ros.commands), 1)
        self.assertEqual(self.r.state("left").controller["err_status"], "16")

    def test_ros_messages_without_node(self):
        from unittest.mock import Mock
        from rua_harness.real.piper.controller import Ros
        try:
            from builtin_interfaces.msg import Time
        except ImportError:
            self.skipTest("ROS messages unavailable")
        ros = Ros.__new__(Ros)
        ros.station = self.s.station
        ros.node = Mock()
        ros.node.get_clock().now().to_msg.return_value = Time()
        ros.publishers = {}
        for a in ARMS:
            for topic in ("move_p", "move_c", "move_j"):
                pub = Mock()
                pub.get_subscription_count.return_value = 2
                ros.publishers[a, topic] = pub
            tcp = self.s.hosts[a]._tcp()
            ros.submit(a, "move_p", tcp)
            ros.submit(a, "move_c", [tcp]*3)
            ros.submit(a, "gripper", .035)
            self.assertEqual(ros.publishers[a, "move_p"].publish.call_args.args[0].header.frame_id, a+"_base")
            self.assertEqual(len(ros.publishers[a, "move_c"].publish.call_args.args[0].poses), 3)
            joint = ros.publishers[a, "move_j"].publish
            self.assertEqual(joint.call_args.args[0].name, ["gripper"])
            ros.submit(a, "move_j", np.zeros(6))
            self.assertEqual(len(joint.call_args.args[0].name), 6)


    def test_control_gates(self):
        from unittest.mock import Mock
        from rua_harness.real.piper.controller import Ros
        try:
            from std_srvs.srv import SetBool
        except ImportError:
            self.skipTest("ROS services unavailable")
        ros = Ros.__new__(Ros)
        ros.executor = Mock()
        ros.control_gates = {arm: Mock() for arm in ARMS}
        for client in ros.control_gates.values():
            future = client.call_async.return_value
            future.cancelled.return_value = False
            future.result.return_value = SetBool.Response(success=True, message="opened")
        ros.ensure_control_enabled()
        for client in ros.control_gates.values():
            client.call_async.assert_called_once_with(SetBool.Request(data=True))
        future = ros.control_gates["right"].call_async.return_value
        future.done.side_effect = [False, True]
        ros.ensure_control_enabled()
        ros.control_gates["right"].remove_pending_request.assert_called_once_with(future)
        self.assertEqual(ros.control_gates["right"].call_async.call_count, 3)
        future.done.side_effect = None
        future.result.return_value = SetBool.Response(success=False, message="denied")
        with self.assertRaisesRegex(RuntimeError, "right control_enable failed"):
            ros.ensure_control_enabled()
        self.assertEqual(ros.control_gates["right"].call_async.call_count, 4)
        future.done.return_value = False
        with self.assertRaisesRegex(RuntimeError, "right control_enable not confirmed"):
            ros.ensure_control_enabled()
        self.assertEqual(ros.control_gates["right"].call_async.call_count, 7)
        ros.control_gates["left"].wait_for_service.return_value = False
        with self.assertRaisesRegex(RuntimeError, "left control_enable service unavailable"):
            ros.ensure_control_enabled()


    def test_goto_wait_and_kernel_survives_timeout(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from rua_harness.kernel.host import Kernel
        backend = self.s.hosts["left"].session
        backend.GOTO_TIMEOUT = .35
        read = self.s.ros.read
        samples = []
        def moving(*args, **kwargs):
            if kwargs.get("after_ns") is not None:
                samples.append(kwargs["after_ns"])
                self.s.ros.status["left"]["motion_status"] = "1" if len(samples) < 4 else "0"
            return read(*args, **kwargs)
        self.s.ros.read = moving
        self.assertTrue(self.r.goto("left", by=[0, 0, .001]).reached)
        self.assertGreaterEqual(len(samples), 4)
        self.s.ros.read = read
        with TemporaryDirectory() as d:
            kernel = Kernel(Path(d)/"workspace", self.s.dispatch, proxy=self.s.proxy)
            try:
                first = kernel.run("robot.goto('left', [9,9,9]); robot.gripper('left','close')")
                self.assertIn("timed out", first.error)
                self.assertFalse(first.stopped)
                self.assertFalse(any(c[1] == "gripper" for c in self.s.ros.commands))
                second = kernel.run("print(robot.state('left')); robot.goto('left', by=[0,0,.001])")
                self.assertFalse(second.error)
                self.assertFalse(second.restarted)
            finally:
                kernel.close()

    def test_goto_feedback_loss(self):
        from unittest.mock import patch
        original = self.s.ros.read
        def read(*args, **kwargs):
            if kwargs.get("after_ns") is not None:
                raise RuntimeError("ROS feedback unavailable")
            return original(*args, **kwargs)
        with patch.object(self.s.ros, "read", side_effect=read):
            with self.assertRaisesRegex(CallFailed, "feedback unavailable"):
                self.r.goto("left", by=[0,0,.001])
        self.assertEqual(self.s.ros.commands[-1][1], "move_p")

    def test_wait_and_task(self):
        self.r.wait(2)
        self.assertEqual(self.s.step,2)
        self.assertEqual(set(self.r.state()),set(ARMS))
        self.assertEqual(self.r.task["instruction"],"Offline API test")


if __name__ == "__main__":
    unittest.main()
