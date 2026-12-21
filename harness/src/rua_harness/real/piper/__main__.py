import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from .geometry import ARMS, Station
from .session import PiperSession
from .proxy import Robot


def show_reply(event):
    def block(title, text):
        print(title)
        print(text, end="" if text.endswith("\n") else "\n", flush=True)

    kind = event.get("kind")
    if kind == "reply":
        print(f"\n[RUA · 第 {event['turn']} 轮]", flush=True)
        if event.get("text"):
            print(event["text"], flush=True)
    elif kind == "piper_diagnostic":
        print(f"[控制器反馈 · {event['arm']} {event['topic']} {event['phase']}]",
              event["controller"], flush=True)
    elif kind == "cell_start":
        block(f"[Python #{event['cell']}]", event["code"])
    elif kind == "cell_result":
        if event.get("output"):
            block("[执行输出]", event["output"])
        if event.get("error"):
            block("[执行异常]", event["error"])
        if not event.get("output") and not event.get("error"):
            print("[本段无文本输出]", flush=True)
        calls = " → ".join(c["name"] for c in event["calls"])
        print(f"[耗时 {event['seconds']:.2f} 秒] {calls}", flush=True)
    elif kind == "finish":
        block(f"[RUA 回复 · {event['status']}]", event.get("summary") or "模型未提供总结。")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--site", type=Path, default=os.getenv("PIPER_SITE"))
    p.add_argument("--calibration", type=Path)
    p.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--config", type=Path)
    p.add_argument("--instruction", default="Inspect the tabletop")
    p.add_argument("--results", type=Path, default=Path("runs/piper"))
    p.add_argument("--allow-motion", action="store_true")
    args = p.parse_args()
    if not args.site or (args.check and args.allow_motion):
        p.error("provide --site or PIPER_SITE. --check is read-only")
    station = Station(args.site, args.calibration or args.site / "active")
    session = PiperSession(station, args.instruction, args.allow_motion)
    if args.config:
        from ...runtime.episode import Episode, Settings
        settings = Settings.from_config(json.loads(args.config.read_text()))
        settings.sam3_url = settings.sam3_url or args.sam3_url
        episode = Episode(session, settings, args.results)
        episode.rec.on_event = show_reply
        print(f"[{'允许真机运动' if args.allow_motion else '只读'}] {args.instruction}", flush=True)
        print(f"[任务记录] {episode.rec.dir}", flush=True)
        episode.run()
        for error in session.errors + episode.errors:
            print("[运行异常]", error, file=sys.stderr)
        if episode.finish is None:
            print(f"[任务结束] {episode.end}，模型未提交最终总结。", file=sys.stderr)
        if episode.end in ("error", "gateway_error"):
            raise SystemExit(1)
        return
    try:
        session.open(SimpleNamespace(sam3_url=args.sam3_url), SimpleNamespace(event=lambda e: None),
                     lambda k, im, caption: print(caption, im.shape))
        robot = Robot(session.dispatch)
        print(robot.task, robot.state())
        robot.look()
        for arm in ARMS:
            print(arm, robot.goto(arm, by=[0, 0, 0], dry_run=True))
        masks = robot.find("head", "red cube")
        print("SAM3", len(masks), "masks")
        if masks:
            print(robot.measure(masks[0], cams=["head"]))
        print("RGB-D", robot.image().shape, robot.depth().shape, robot.camera())
        print("projection", robot.to_world("head", (320, 240), z=0))
    finally:
        session.close()


if __name__ == "__main__":
    main()
