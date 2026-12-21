"""Advisory IK for world-frame TCP targets. No ROS calls or motion planning."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# pyAgxArm/api/constants.py, standard Piper. Limits apply to reported joints.
LOW, HIGH = np.radians([[-150, 0, -170, -100, -70, -170],
                        [150, 180, 0, 100, 70, 170]])
POS_TOL = .001
ROT_TOL = np.radians(.5)


def solve(model, current, goal):
    def residual(q):
        tcp = model.tcp(q)
        delta = tcp[:3, 3] - goal[:3, 3]
        rotation = Rotation.from_matrix(tcp[:3, :3] @ goal[:3, :3].T)
        return np.r_[delta / POS_TOL, rotation.as_rotvec() / ROT_TOL]

    # Prefer the current branch. Try different wrist configurations on failure.
    seeds = [np.clip(current, LOW, HIGH), np.radians([0, 80, -85, 0, 40, 0]),
             np.radians([0, 80, -85, 0, -40, 0])]
    best = None
    for seed in seeds:
        fit = least_squares(residual, seed, bounds=(LOW, HIGH), max_nfev=60)
        pos = np.linalg.norm(fit.fun[:3])
        rot = np.linalg.norm(fit.fun[3:])
        score = max(pos, rot)
        if best is None or score < best[0]:
            best = score, fit.x, pos * POS_TOL, np.degrees(rot * ROT_TOL)
        if score <= 1:
            break

    score, q, err_m, err_deg = best
    margins = np.minimum(q - LOW, HIGH - q)
    j = int(np.argmin(margins))
    angles = [round(float(x), 2) for x in np.degrees(q)]
    ok = bool(score <= 1)
    label = "IK OK" if ok else "IK: no solution found within tolerance, best fit"
    why = (f"{label}: q_deg={angles}, min margin J{j+1}={np.degrees(margins[j]):.2f} deg, "
           f"error={err_m*1000:.2f} mm/{err_deg:.2f} deg")
    return dict(ok=ok, why=why, err_m=float(err_m), err_deg=float(err_deg),
                limit_margin=float(margins[j]), q=q)


def preview(model, current, targets):
    reports = []
    for goal in targets:
        report = solve(model, current, goal)
        current = report.pop("q")
        reports.append(report)
        if not report["ok"]:
            break
    if len(targets) > 1:
        report["why"] = " | ".join(f"{name}: {item['why']}" for name, item in
                                   zip(("midpoint", "end"), reports))
    return report
