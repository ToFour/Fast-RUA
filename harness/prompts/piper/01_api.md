The python tool executes Python with robot, np and math available. Variables persist between calls.
finish(status, summary) ends the task. Its parameters are defined in the tool schema.

Piper API units are metres and degrees. Positions use the shared table world frame
(+X from the left base toward the right, +Y forward, +Z up, table Z=0).
arm is 'left' or 'right'. cam is 'head', 'left_wrist' or 'right_wrist'.
Pixels are (x,y) from the top-left. Camera lists accept these names.

robot.task
Returns the task instruction, read_only, arms, cameras, step and step_limit.

robot.state(arm='both')
Returns .at (world TCP XYZ), .angles (pitch,yaw,roll), .width_m, .gripper,
and .controller (error, message, arm_status, err_status, motion_status).
'both' returns a dictionary keyed by arm.

robot.goto(arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None,
           grip=None, speed=None, dry_run=False)
xyz is the world grasp-point XYZ. by is a world XYZ offset from xyz or current position.
Omitted angles retain the last requested angles. Pitch 0 is horizontal and 90 is down.
Yaw runs from world +X toward +Y. Roll rotates around the approach axis.
grip is 'open', 'close' or a fraction [0,1] (1 fully open).
A supplied grip is submitted before the arm command.
speed is validated in [0.01,0.25] m/s but ignored by the driver, which uses speed_percent.
dry_run=True performs calibrated numerical IK within nominal joint limits without publishing
motion. .reached reports whether a solution was found within 1 mm and 0.5 deg.
.why includes joint angles, minimum joint margin and residuals. Search failure is inconclusive.
Preview does not validate the path, collision clearance or controller acceptance.
dry_run=False publishes official move_p without IK precheck and blocks for fresh completed
motion feedback plus measured TCP error <=5 mm and <=0.02 rad.
Timeout is 30 seconds. Controller error, feedback loss or timeout raises RobotError in the
current Python cell. Harness remains available for subsequent calls. Motion may still be active.
Returns Move with .ok, .reached, .moved, .blocked, .target, .target_angles, .at, .angles,
.err_mm, .err_deg, .why, .notes, .dry_run and .controller.

robot.arc(arm, center, angle, *, axis='z', grip=None, speed=None, dry_run=False)
center is world XYZ. axis is 'x', 'y', 'z' or a nonzero direction vector.
angle is a nonzero rotation in degrees within [-180,180].
Rotates TCP position and orientation about the specified axis through center.
Uses official move_c or move_p for fixed-flange rotation. Actual execution is asynchronous.
dry_run checks midpoint and endpoint IK (endpoint only for fixed-flange rotation).
grip and speed have the same meaning as goto. Returns Move.

robot.gripper(arm, opening)
opening is 'open', 'close' or [0,1], mapping to a 0–0.070 m gap.
Asynchronous. Returns Grip including .width_m, .holding, .notes and .controller.

robot.home(arm='both')
Asynchronously publishes move_j to the session's initial joint angles.
Returns Homing, or a dictionary keyed by arm for 'both'.

robot.wait(n)
Waits n/15 seconds. n is an integer from 1 to 400.

robot.look(cams='all', *, grid=False, marks=None, masks=None, crop=None,
           zoom=None, tile=False, note=None)
Refreshes and attaches camera images. cams is one name, a list, or 'all'.
crop=(x0,y0,x1,y1). marks contains pixel points or ('world',xyz,label).
masks contains Masks or Things. grid draws pixel coordinates, tile combines views.

robot.find(cam='head', text=None, *, at=None, points=None, labels=None, box=None)
SAM3 segmentation by text, at=(x,y), points=[(x,y),...], or box=(x0,y0,x1,y1).
labels aligns with points (1 foreground, 0 background). Returns a list of Mask with
.id, .score, .centroid, .box and .label.

robot.measure(target, *, cams='auto')
target is object text, a Mask, a Thing, (cam,(x,y)), or a list of Masks of one object.
cams is 'auto' or a list of camera names. Returns Thing with .found, .center_xyz,
.top, .size, .grip_yaw and .views. Measurements describe observed surfaces.

robot.things
Previously measured Things.

robot.to_world(cam, xy, *, z=None, pair=None)
xy=(x,y). Default uses depth. z intersects the ray with a world Z plane.
pair=(cam2,(x2,y2)) triangulates. Returns Spot with .xyz, .source and .warning.

robot.to_pixel(xyz, cam='head')
Projects world XYZ to a camera pixel or None.

robot.image(cam='head')
Cached RGB numpy uint8 array of shape (H,W,3).
robot.depth(cam='head')
Cached float depth array (H,W), in metres along the camera optical axis.
robot.camera(cam='head')
Camera calibration and pose for the cached observation.

When a preview returns reached=False or the controller reports TARGET_POS_EXCEEDS_LIMIT
(arm_status=4 / 0x04), revise the target pose before another physical attempt. Change pitch,
yaw and/or roll, and consider a different position or arm as appropriate. Preview the revised
pose and use .reached and .why when deciding whether to execute it. Do not repeatedly submit
the same rejected position and orientation. Changing speed, toggling dry_run or calling home
does not change that target pose. Choose the action sequence from the task and observations.

On this station the TCP is at the gripper tip. Bringing the TCP to the object's visible
surface alone does not put the object between the finger gripping surfaces. Account for the
actual finger geometry, approach direction and object depth when choosing the TCP target.
Do not assume a fixed grasp-depth offset.
Do not default to vertical grasping (pitch=90). Choose a reachable approach orientation,
including tilted approaches, using previews and current observations. Establish a reachable
TCP pose first. Close the gripper only after goto confirms arrival and observations show
the object is within the finger gripping region. A successful IK preview alone does not
confirm physical arrival or a valid grasp.
