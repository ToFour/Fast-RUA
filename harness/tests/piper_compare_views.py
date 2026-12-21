from types import SimpleNamespace
import json,time
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.distance import cdist
from rua_harness.real.piper.geometry import Station,ARMS
from rua_harness.real.piper.session import PiperSession
from rua_harness.real.piper.proxy import Robot

GOALS={
"left":np.array([-.7555812114,0,-.0590491168,-.4155637764,.3058893702,-.1895368206]),
"right":np.array([.3823426755,.2083230291,0,.1436347384,.3261339349,.0149904302])}
s=PiperSession(Station("station","station/active"),"Compare yellow cube across wrist and head",True)
out={}
folder=Path("runs/wrist-height-comparison")
folder.mkdir(parents=True,exist_ok=True)

# Test fixture only. This script moves to fixed calibration viewpoints outside the API.
def envelope(model,q):
 chain=model.chain(q)
 flange=chain[-1]
 links=np.array([t[:3,3] for t in chain]+[(flange @ model.tool)[:3,3]])
 points=np.concatenate([links[:-1]+(links[1:]-links[:-1])*x for x in np.linspace(0,1,12)])
 camera=(flange @ model.wrist)[:3,3]
 corners=np.array([(flange @ [x,y,z,1])[:3] for x in (-.03,.03)
                   for y in (-.048,.048) for z in (.045,.165)])
 if points[:,2].min()<.065 or camera[2]<.07 or corners[:,2].min()<.008:
  raise RuntimeError("viewpoint table clearance")
 return np.vstack([points,camera,corners])

def follow(arm,path):
 now=s.ros.read()
 for q,delay in path:
  if s.ros.status[arm]["error"]:
   raise RuntimeError(s.ros.status[arm])
  s.ros.submit(arm,"move_j",q)
  time.sleep(delay)
  deadline=time.monotonic()+2
  while True:
   now=s.ros.read()
   if s.ros.status[arm]["error"] or time.monotonic()>deadline:
    raise RuntimeError(s.ros.status[arm])
   if np.max(abs(now[arm][:6]-q))<.006:
    break
 return now

def joint_path(arm,start,goal):
 other=ARMS[1-ARMS.index(arm)]
 fixed=envelope(s.station.models[other],start[other][:6])
 q=start[arm][:6]
 count=max(1,int(np.ceil(np.max(abs(goal-q))/.008)))
 path=[]
 for v in np.linspace(q,goal,count+1)[1:]:
  if cdist(envelope(s.station.models[arm],v),fixed).min()<.15:
   raise RuntimeError("arms too close")
  path.append((v,.12))
 return path

try:
 s.open(SimpleNamespace(sam3_url="http://127.0.0.1:18300"),SimpleNamespace(event=lambda e:None),lambda *a:None)
 r=Robot(s.dispatch)
 initial=s.ros.read()
 assert all(np.max(abs(initial[a][:6]))<.01 for a in ARMS),"unexpected start"
 for arm in ARMS:
  start=s.ros.read()
  path=joint_path(arm,start,GOALS[arm])
  print("MOVE",arm,"steps",len(path),flush=True)
  after=follow(arm,path)
  try:
   print("AT",arm,after[arm].tolist(),flush=True)
   r.wait(5);r.look("all")
   results={}
   for cam in ("head",arm+"_wrist"):
    cv2.imwrite(str(folder/(arm+"-"+cam+".jpg")),cv2.cvtColor(r.image(cam),cv2.COLOR_RGB2BGR))
    masks=r.find(cam,"yellow cube")
    print("FIND",arm,cam,len(masks),flush=True)
    results[cam]={"masks":len(masks)}
    if masks:
     thing=r.measure(masks[0],cams=[cam])
     results[cam]["measurement"]=str(thing)
     results[cam]["fields"]={k:v for k,v in vars(thing).items() if isinstance(v,(str,int,float,bool,tuple,list,type(None)))}
     print("MEASURE",arm,cam,str(thing),flush=True)
   out[arm]=results
  finally:
   if not s.ros.status[arm]["error"]:
    current=s.ros.read()
    back=joint_path(arm,current,initial[arm][:6])
    follow(arm,back)
    print("RETURNED",arm,flush=True)
finally:
 s.close()
 (folder/"measurements.json").write_text(json.dumps(out,indent=2,default=str))
