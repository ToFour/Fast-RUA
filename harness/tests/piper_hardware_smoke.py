"""Explicitly authorized small physical API test. Leaves control gate open."""
from types import SimpleNamespace
import json
import numpy as np
from std_srvs.srv import SetBool
from rua_harness.real.piper.geometry import Station, ARMS
from rua_harness.real.piper.session import PiperSession
from rua_harness.real.piper.proxy import Robot

s=PiperSession(Station("station","station/active"),"Authorized empty-hand 1 mm API test",True)
report={}
try:
 s.open(SimpleNamespace(sam3_url="http://127.0.0.1:18300"),SimpleNamespace(event=lambda e:None),lambda *a:None)
 r=Robot(s.dispatch)
 for arm in ARMS:
  client=s.ros.node.create_client(SetBool,f"/piper/{arm}/control_enable")
  assert client.wait_for_service(timeout_sec=2)
  req=SetBool.Request();req.data=True
  future=client.call_async(req)
  s.ros.executor.spin_until_future_complete(future,timeout_sec=3)
  assert future.done() and future.result().success, "control gate failed"
  report[arm+"_gate"]="open"
 for arm in ARMS:
  before=s.ros.read()
  start=s.station.models[arm].tcp(before[arm][:6])
  preview=r.goto(arm,by=[0,0,.001],speed=.01,dry_run=True)
  assert preview.dry_run and not preview.moved, str(preview)
  move=r.goto(arm,by=[0,0,.001],speed=.01)
  assert move.moved,str(move)
  r.wait(15)
  after=s.ros.read()
  end=s.station.models[arm].tcp(after[arm][:6])
  delta=end[:3,3]-start[:3,3]
  report[arm+"_goto"]=dict(result=str(move),measured_delta_m=delta.tolist(),
                              joint_delta_rad=(after[arm][:6]-before[arm][:6]).tolist())
  home=r.home(arm)
  r.wait(15)
  assert r.state(arm).home_mm<2,str(home)
  report[arm+"_home"]=str(home)
  for opening in ("close","open"):
   result=r.gripper(arm,opening)
   report[arm+"_"+opening]=str(result)
   r.wait(30)
   assert abs(r.state(arm).width_m-(0 if opening=="close" else .07))<.003,str(result)
  # Restore the measured initial gripper width.
  report[arm+"_restore_gripper"]=str(r.gripper(arm,float(before[arm][6]/.07)))
  r.wait(30)
 report["final"]=str(r.state())
finally:
 s.close()
 with open("hardware-smoke.json","w") as f:json.dump(report,f,indent=2)
 print(json.dumps(report,indent=2),flush=True)
