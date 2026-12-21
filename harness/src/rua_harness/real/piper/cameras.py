"""Aligned D435i observations. Refresh on look, after actions and on wait."""
import time
import os
import json
import struct
import urllib.request
import urllib.parse

import numpy as np

from ...vision.cameras import Camera
from ...vision.rgbd import DepthView
from .geometry import ARMS, CAMS


class Cameras:
    def __init__(self, ros):
        import pyrealsense2 as rs

        self.ros = ros
        self.pipes = {}
        self.cache = {}
        self.last = {}
        self.shared = os.getenv("PIPER_RGBD_URL", "").rstrip("/")
        if self.shared:
            return
        try:
            for name in CAMS:
                cfg = rs.config()
                cfg.enable_device(ros.station.serials[name])
                cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
                cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                pipe = rs.pipeline()
                profile = pipe.start(cfg)
                self.pipes[name] = pipe, rs.align(rs.stream.color)
                if profile.get_device().get_info(rs.camera_info.serial_number) != ros.station.serials[name]:
                    raise RuntimeError("camera identity mismatch")
            for pipe, _ in self.pipes.values():
                for _ in range(10):
                    pipe.wait_for_frames()
        except BaseException:
            self.close()
            raise

    def views(self, names=None, step=0):
        names = names or CAMS
        if self.shared:
            return self.shared_views(names, step)
        missing = [n for n in names if n not in self.cache]
        if missing:
            frames = {}
            for n in missing:
                pipe, align = self.pipes[n]
                # A D435i may repeat old depth during its startup clock reset.
                for _ in range(60):
                    pair = align.process(pipe.wait_for_frames(1000))
                    rgb, depth = pair.get_color_frame(), pair.get_depth_frame()
                    if not rgb or not depth:
                        continue
                    if (rgb.get_frame_number() > self.last.get(n, -1)
                            and abs(rgb.get_timestamp() - depth.get_timestamp()) <= 40
                            and abs(time.time() * 1000 - rgb.get_timestamp()) < 250):
                        break
                else:
                    raise RuntimeError(f"no fresh aligned RGB-D pair for {n}")
                self.last[n] = rgb.get_frame_number()
                frames[n] = rgb, depth
            after = self._wrist_state(missing)
            for n, (rgb, depth) in frames.items():
                intr = rgb.profile.as_video_stream_profile().intrinsics
                expected = self.ros.station.intrinsics[n]
                if not np.allclose([intr.fx, intr.fy, intr.ppx, intr.ppy],
                                   [expected[k] for k in ("fx", "fy", "ppx", "ppy")], atol=.1):
                    raise RuntimeError(f"camera calibration mismatch for {n}")
                k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
                pose = self.ros.station.head
                if n != "head":
                    a = n.split("_")[0]
                    model = self.ros.station.models[a]
                    pose = model.chain(after[a][:6])[-1] @ model.wrist
                cam = Camera.from_cv(n, k, pose, intr.width, intr.height)
                image = np.asanyarray(rgb.get_data()).copy()
                z = np.asanyarray(depth.get_data()).astype(np.float32) * depth.get_units()
                z *= self.ros.station.depth_scale_correction[n]
                self.cache[n] = DepthView(n, image, z, cam, np.zeros(z.shape, bool),
                                          step=step, frame_id=f"{n}:{self.last[n]}")
        return {n: self.cache[n] for n in names}

    def close(self):
        for pipe, _ in self.pipes.values():
            pipe.stop()
        self.pipes.clear()

    def _wrist_state(self, names):
        arms = [a for a in ARMS if a + "_wrist" in names]
        return self.ros.read(arms=arms) if arms else {}

    def shared_views(self, names, step):
        pending = {}
        for n in names:
            if n in self.cache:
                continue
            query = urllib.parse.urlencode(dict(serial=self.ros.station.serials[n], consumer="inference"))
            with urllib.request.urlopen(self.shared + "/frame?" + query, timeout=3) as response:
                blob = response.read(4000000)
            length = struct.unpack("!I", blob[:4])[0]
            meta = json.loads(blob[4:4+length])
            w, h = meta["width"], meta["height"]
            if (meta["serial"] != self.ros.station.serials[n]
                    or meta["aligned_to"] != "color" or meta["rgb_encoding"] != "rgb8"
                    or meta["depth_encoding"] != "16UC1"
                    or len(blob) != 4+length+5*w*h
                    or not 0 <= time.monotonic()-meta["captured_monotonic"] < .25
                    or abs(meta["color_timestamp_ms"]-meta["depth_timestamp_ms"]) > 40):
                raise RuntimeError("invalid shared RGB-D metadata")
            identity = (meta["session"], meta["sequence"])
            k = np.asarray(meta["K"])
            expected = self.ros.station.intrinsics[n]
            if not np.allclose([k[0,0],k[1,1],k[0,2],k[1,2]],
                               [expected[x] for x in ("fx","fy","ppx","ppy")], atol=.1):
                raise RuntimeError("shared camera intrinsics changed")
            image = np.frombuffer(blob, np.uint8, w*h*3,4+length).reshape(h,w,3).copy()
            depth = np.frombuffer(blob,"<u2",w*h,4+length+3*w*h).reshape(h,w).astype(np.float32)*meta["depth_units_m"]
            applied = float(meta.get("depth_scale_correction", 1.0))
            if not np.isfinite(applied) or applied <= 0:
                raise RuntimeError("invalid upstream depth correction")
            depth *= self.ros.station.depth_scale_correction[n] / applied
            pending[n] = image, depth, k, identity
        after = self._wrist_state(pending)
        for n,(image,depth,k,identity) in pending.items():
            pose = self.ros.station.head
            if n != "head":
                a = n.split("_")[0]
                model = self.ros.station.models[a]
                pose = model.chain(after[a][:6])[-1] @ model.wrist
            h,w = depth.shape
            cam = Camera.from_cv(n,k,pose,w,h)
            self.cache[n] = DepthView(n,image,depth,cam,np.zeros(depth.shape,bool),step=step,frame_id=str(identity))
        return {n:self.cache[n] for n in names}
