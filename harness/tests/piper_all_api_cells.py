# %%
print(robot.task)
assert set(robot.state()) == {"left", "right"}
for arm in ("left","right"):
    print(robot.state(arm))
robot.look("all", grid=True)
for cam in ("head","left_wrist","right_wrist"):
    image=robot.image(cam)
    depth=robot.depth(cam)
    assert image.shape == (480,640,3)
    assert depth.shape == (480,640)
    print(robot.camera(cam))
    p=robot.to_world(cam,(320,240),z=0)
    xy=robot.to_pixel(p.xyz,cam)
    assert np.linalg.norm(np.array(xy)-[320,240]) < .2
print("PASS task state look image depth camera to_world to_pixel")
# %%
masks=robot.find("head","yellow cube")
assert len(masks)>0
cube=robot.measure(masks[0],cams=["head"])
assert cube.found
print(cube)
assert len(robot.things)>0
print(robot.things)
print(robot.wait(1))
print("PASS find measure things wait")
# %%
for arm in ("left","right"):
    preview=robot.goto(arm,by=[0,0,.001],dry_run=True)
    assert preview.dry_run and not preview.moved, str(preview)
    result=robot.goto(arm,by=[0,0,.001])
    assert result.moved, str(result)
    robot.wait(15)
    print(arm,result)
    print(robot.home(arm))
    robot.wait(15)
    st=robot.state(arm)
    pitch,yaw,roll=st.angles
    p,y=math.radians(pitch),math.radians(yaw)
    approach=[math.cos(y)*math.cos(p), math.sin(y)*math.cos(p), -math.sin(p)]
    preview=robot.arc(arm,st.at,.05,axis=approach,dry_run=True)
    assert preview.dry_run and not preview.moved, str(preview)
    print(robot.arc(arm,st.at,.05,axis=approach))
    robot.wait(15)
    print(robot.home(arm))
    robot.wait(15)
    print(robot.gripper(arm,"close"))
    robot.wait(30)
    print(robot.gripper(arm,"open"))
    robot.wait(30)
    print(robot.gripper(arm,st.gripper))
    robot.wait(30)
print("PASS goto arc home gripper BOTH ARMS")
# %%
before=robot.state()
rejected=0
for arm in ("left","right"):
    try:
        robot.gripper(arm,2)
    except Exception as error:
        rejected+=1
        print(type(error).__name__,str(error))
assert rejected==2
robot.look("all")
print("ALL 16 API TYPES PASSED")
