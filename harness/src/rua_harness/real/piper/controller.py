"""AgileX ROS 2 transport. Motion planning belongs to the robot."""
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import ARMS, rigid

NAMES = [f"joint{i}" for i in range(1, 7)] + ["gripper"]


def point_flange_target(station, arm, target):
    # The station's official drivers use zero tcp_offset.
    model = station.models[arm]
    return rigid(np.linalg.inv(model.base) @ rigid(target) @ np.linalg.inv(model.tool))


def unpack(msg):
    values = dict(zip(msg.name, msg.position, strict=True))
    if not set(NAMES).issubset(values):
        raise RuntimeError("missing PiPER joint/gripper feedback")
    return np.array([values[k] for k in NAMES])


def diagnostic(msg):
    status = msg.status[0]
    return dict(error=status.level == status.ERROR, message=status.message, **{kv.key: kv.value for kv in status.values})


class Ros:
    def __init__(self, station, allow_motion=False):
        import rclpy
        from rclpy.context import Context
        from sensor_msgs.msg import JointState
        from diagnostic_msgs.msg import DiagnosticArray
        from geometry_msgs.msg import PoseStamped, PoseArray
        from std_srvs.srv import SetBool

        self.station = station
        self.ctx = Context()
        rclpy.init(context=self.ctx)
        self.node = rclpy.create_node("fast_rua_piper", context=self.ctx, use_global_arguments=False)
        self.executor = rclpy.executors.SingleThreadedExecutor(context=self.ctx)
        self.executor.add_node(self.node)
        self.messages, self.publishers, self.status = {}, {}, {}
        self.control_gates = {}
        for arm in ARMS:
            ns = f"/piper/{arm}/"
            for topic, kind in (("joint_states", JointState), ("arm_status", DiagnosticArray)):
                self.node.create_subscription(kind, ns + "feedback/" + topic,
                    lambda m, k=(arm, topic): self.messages.update({k: m}), 1)
            if allow_motion:
                self.control_gates[arm] = self.node.create_client(SetBool, ns + "control_enable")
                for topic, kind in (("move_j", JointState), ("move_p", PoseStamped), ("move_c", PoseArray)):
                    self.publishers[arm, topic] = self.node.create_publisher(kind, ns + "control/" + topic, 1)

    def ensure_control_enabled(self):
        """Open both external gates once per authorized session, never on shutdown."""
        from std_srvs.srv import SetBool

        # The driver's control_enabled parameter reports its startup value only.
        # SetBool(True) is idempotent and the service response confirms the change.
        for arm, client in self.control_gates.items():
            # DDS discovery can report readiness before the first request is delivered.
            # Retry only the idempotent gate request, never a motion or a denial.
            for attempt in range(1, 4):
                if not client.wait_for_service(timeout_sec=3):
                    reason = "service unavailable"
                else:
                    future = client.call_async(SetBool.Request(data=True))
                    self.executor.spin_until_future_complete(future, timeout_sec=3)
                    if future.cancelled():
                        raise RuntimeError(f"{arm} control_enable cancelled")
                    if future.done():
                        reply = future.result()
                        if not reply.success:
                            raise RuntimeError(f"{arm} control_enable failed: {reply.message}")
                        print(f"[{arm} control_enable] {reply.message}", flush=True)
                        break
                    client.remove_pending_request(future)
                    reason = "not confirmed (response timeout)"
                print(f"[{arm} control_enable {attempt}/3] {reason}", flush=True)
            else:
                raise RuntimeError(f"{arm} control_enable {reason} after 3 attempts")

    def read(self, timeout=1.5, arms=ARMS, *, after_ns=None):
        # Collect a new pair per requested arm. A fault is valid feedback.
        keys = [(a, t) for a in arms for t in ("joint_states", "arm_status")]
        for key in keys:
            self.messages.pop(key, None)
        end = time.monotonic() + timeout
        def fresh(key):
            if key not in self.messages:
                return False
            if after_ns is None:
                return True
            stamp = self.messages[key].header.stamp
            return stamp.sec * 1_000_000_000 + stamp.nanosec > after_ns

        while not all(fresh(k) for k in keys):
            if time.monotonic() >= end:
                missing = [k for k in keys if not fresh(k)]
                raise RuntimeError(f"ROS feedback unavailable: {missing}")
            self.executor.spin_once(timeout_sec=.025)
        for a in arms:
            self.status[a] = diagnostic(self.messages[a, "arm_status"])
        return {a: unpack(self.messages[a, "joint_states"]) for a in arms}

    def _pose(self, arm, target):
        from geometry_msgs.msg import Pose

        flange = point_flange_target(self.station, arm, target)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, flange[:3, 3])
        quat = Rotation.from_matrix(flange[:3, :3]).as_quat()
        q = pose.orientation
        q.x, q.y, q.z, q.w = map(float, quat)
        return pose

    def submit(self, arm, topic, target):
        from geometry_msgs.msg import PoseStamped, PoseArray
        from sensor_msgs.msg import JointState
        from rclpy.duration import Duration

        if topic == "move_p":
            msg = PoseStamped(pose=self._pose(arm, target))
        elif topic == "move_c":
            msg = PoseArray(poses=[self._pose(arm, t) for t in target])
        else:
            msg = JointState()
            if topic == "gripper":
                topic = "move_j"
                msg.name, msg.position = ["gripper"], [float(target)]
            else:
                msg.name, msg.position = NAMES[:6], list(map(float, target))
        pub = self.publishers[arm, topic]
        # Volatile ROS topics lose the first message if discovery hasn't completed.
        deadline = time.monotonic() + 3
        while not pub.get_subscription_count():
            if time.monotonic() >= deadline:
                raise RuntimeError(f"No ROS subscriber for {pub.topic_name}")
            self.executor.spin_once(timeout_sec=.02)
        msg.header.frame_id = f"{arm}_base"
        msg.header.stamp = self.node.get_clock().now().to_msg()
        pub.publish(msg)
        if not pub.wait_for_all_acked(Duration(seconds=2)):
            raise RuntimeError(f"{arm} {topic} published, ROS delivery unknown")

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        self.ctx.try_shutdown()
