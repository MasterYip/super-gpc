"""SGPC-R0: BONES-SEED G1 CSV archive -> SuperGPC prepared motion directory (qpos.npy, qvel.npy, clips.json, manifest.json)
for Unitree G1 29-DoF (MJLab unitree_g1 joint order = BONES-SEED CSV order; R3 port, T-0119), 50 Hz, same resampling/velocity rules as super_gpc motion_library.resample_shard.

Streams the tar.gz once. Per clip: cm->m, ZYX deg Euler -> WXYZ quat, deg->rad; all 29 joints kept in CSV order (checked against
the MJLab g1.xml joint order at run time); 120 -> 50 Hz (lerp / slerp); velocities: central differences (linear, joints), body-frame
quaternion-log differences (angular). Filter: drop clips with a one-frame joint jump >= 1.5 rad (Dollhouse cleaning rule)
or < 1 s. Subset: random source groups (take + its _M mirror together, fixed seed) until --hours.
Usage: bones_to_sgpc.py <g1.tar.gz> <local-changes dir> <out all-cache dir> <out subset dir> [--hours 50] [--seed 0]"""
import argparse, hashlib, io, json, random, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd

ACTION = ["left_hip_pitch_joint","left_hip_roll_joint","left_hip_yaw_joint","left_knee_joint","left_ankle_pitch_joint","left_ankle_roll_joint",
 "right_hip_pitch_joint","right_hip_roll_joint","right_hip_yaw_joint","right_knee_joint","right_ankle_pitch_joint","right_ankle_roll_joint",
 "waist_yaw_joint","waist_roll_joint","waist_pitch_joint","left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint",
 "left_elbow_joint","left_wrist_roll_joint","left_wrist_pitch_joint","left_wrist_yaw_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint",
 "right_shoulder_yaw_joint","right_elbow_joint","right_wrist_roll_joint","right_wrist_pitch_joint","right_wrist_yaw_joint"]
NJ = len(ACTION)
SRC_HZ, POL_HZ, SNAP = 120.0, 50.0, 1.5

def euler_zyx_deg_to_wxyz(e):
    r = np.deg2rad(e); cx, sx = np.cos(r[:, 0]/2), np.sin(r[:, 0]/2); cy, sy = np.cos(r[:, 1]/2), np.sin(r[:, 1]/2); cz, sz = np.cos(r[:, 2]/2), np.sin(r[:, 2]/2)
    q = np.stack([cz*cy*cx + sz*sy*sx, cz*cy*sx - sz*sy*cx, cz*sy*cx + sz*cy*sx, sz*cy*cx - cz*sy*sx], 1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)

def slerp(q0, q1, a):
    d = (q0*q1).sum(-1, keepdims=True); q1 = np.where(d < 0, -q1, q1); d = np.abs(d).clip(max=1.0)
    th = np.arccos(d); s = np.sin(th); small = s < 1e-6
    w0 = np.where(small, 1-a, np.sin((1-a)*th)/np.where(small, 1, s)); w1 = np.where(small, a, np.sin(a*th)/np.where(small, 1, s))
    q = w0*q0 + w1*q1; return q / np.linalg.norm(q, axis=-1, keepdims=True)

def qmul(a, b):
    aw, ax, ay, az = a.T; bw, bx, by, bz = b.T
    return np.stack([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw], 1)

def rotvec(q):
    q = np.where(q[:, :1] < 0, -q, q); v = q[:, 1:]; n = np.linalg.norm(v, axis=1, keepdims=True)
    ang = 2*np.arctan2(n, q[:, :1]); return np.where(n > 1e-9, v/np.maximum(n, 1e-12)*ang, 2*v)

def convert(df):
    a = df.to_numpy(np.float64)
    pos = a[:, 1:4] / 100.0; quat = euler_zyx_deg_to_wxyz(a[:, 4:7]); j29 = np.deg2rad(a[:, 7:36])
    cols = [c.removesuffix("_dof") for c in df.columns[7:36]]
    if np.abs(np.diff(j29, axis=0)).max(initial=0) >= SNAP: return None, "snap"
    idx = {c: i for i, c in enumerate(cols)}
    j27 = np.stack([j29[:, idx[name]] for name in ACTION], 1)  # 29 joints in action order
    n = len(a); dur = (n-1)/SRC_HZ
    if dur < 1.0: return None, "short"
    m = int(np.floor(dur*POL_HZ + 1e-9)) + 1; src = np.arange(m)*(SRC_HZ/POL_HZ)
    i0 = np.minimum(np.floor(src).astype(np.int64), n-2); w = (src - i0)[:, None]
    p = pos[i0]*(1-w) + pos[i0+1]*w; q = slerp(quat[i0], quat[i0+1], w); j = j27[i0]*(1-w) + j27[i0+1]*w
    return np.concatenate([p, q, j], 1).astype(np.float32), None

def velocities(qp):
    dt = 1/POL_HZ; p, q, j = qp[:, :3].astype(np.float64), qp[:, 3:7].astype(np.float64), qp[:, 7:].astype(np.float64)
    v = np.gradient(p, dt, axis=0); jd = np.gradient(j, dt, axis=0)
    conj = q[:-1]*np.array([1, -1, -1, -1]); rel = rotvec(qmul(conj, q[1:]))/dt
    w = np.empty_like(p); w[0], w[-1] = rel[0], rel[-1]; w[1:-1] = 0.5*(rel[1:] + rel[:-1])
    return np.concatenate([v, w, jd], 1).astype(np.float32)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1 << 24): h.update(c)
    return h.hexdigest()

def write(out, items, note):
    out.mkdir(parents=True, exist_ok=True); qp_all, qv_all, clips, off = [], [], [], 0
    for name, cat, qp in items:
        qv = velocities(qp); m = len(qp); grp = name.removesuffix("_M")
        clips.append(dict(name=name, group=grp, split="train", offset=off, frames=m, category=cat, mirror=name.endswith("_M"),
                          dataset="bones-seed-g1", shard="", sourceIndex=-1, outputIndex=len(clips), description=""))
        off += m; qp_all.append(qp); qv_all.append(qv)
    np.save(out/"qpos.npy", np.concatenate(qp_all)); np.save(out/"qvel.npy", np.concatenate(qv_all))
    (out/"clips.json").write_text(json.dumps(clips))
    hours = sum((c["frames"]-1)/POL_HZ for c in clips)/3600
    man = dict(dataset="bones-studio/seed g1 CSV (NAS archive) -> Unitree G1 29 (all joints)", revision="g1.tar.gz sha256 52580ea8bced72ea",
               datasets=[dict(key="bones-seed-g1", repository="bones-studio/seed", revision="nas-archive", hours=dict(train=hours))],
               sourceRate=SRC_HZ, policyRate=POL_HZ, jointOrder=ACTION, sourceJointOrder=ACTION,
               stateLayout=f"qpos: pelvis pos3, wxyz4, joints{NJ}; qvel: lin3 world, ang3 body, joints{NJ}",
               splitRule="all train (VAL_PERCENT 0)", clips=dict(train=len(clips)), hours=dict(train=hours),
               sourceGroups=dict(train=len({c["group"] for c in clips}), val=0), excludedClips=[], note=note,
               qposSha256=sha(out/"qpos.npy"), qvelSha256=sha(out/"qvel.npy"), clipsSha256=sha(out/"clips.json"))
    (out/"manifest.json").write_text(json.dumps(man, indent=2)); return hours, len(clips)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tar"); ap.add_argument("changes"); ap.add_argument("all_out"); ap.add_argument("sub_out")
    ap.add_argument("--subset-from", default="", help="prepared dir whose clip names define the subset (same clips as the G1-27 run)")
    ap.add_argument("--exclude-csv", default="", help="upstream docs/removed-shaking-motions.csv; clips listed there are dropped")
    ap.add_argument("--hours", type=float, default=50.0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); changes = {p.relative_to(a.changes).as_posix(): p for p in Path(a.changes).rglob("*.csv")}
    keep, stats, t0 = {}, dict(ok=0, snap=0, short=0, error=0), time.time()
    with tarfile.open(a.tar, "r|gz") as tf:
        for k, ti in enumerate(tf):
            if not ti.isfile() or not ti.name.endswith(".csv"): continue
            rel = ti.name.split("g1/", 1)[-1]; name = Path(ti.name).stem; cat = Path(ti.name).parent.name
            try:
                raw = Path(changes[rel]).read_bytes() if rel in changes else tf.extractfile(ti).read()
                qp, why = convert(pd.read_csv(io.BytesIO(raw)))
            except Exception as e:
                stats["error"] += 1; print("ERR", ti.name, repr(e)[:200], flush=True); continue
            if qp is None: stats[why] += 1; continue
            keep[name] = (cat, qp); stats["ok"] += 1
            n = sum(stats.values())
            if n % 5000 == 0: print(f"{n} files {time.time()-t0:.0f}s {stats}", flush=True)
            if a.limit and n >= a.limit: break
    print("PASS1", stats, f"{time.time()-t0:.0f}s", flush=True)
    names = sorted(keep); hrs = write(Path(a.all_out), [(n, keep[n][0], keep[n][1]) for n in names], f"all clips passing filters; stats {stats}")
    print("ALL", hrs, flush=True)
    groups = {}
    for n in names: groups.setdefault(n.removesuffix("_M"), []).append(n)
    if a.subset_from:
        want = {c["name"] for c in json.load(open(Path(a.subset_from) / "clips.json"))}
        drop = set()
        if a.exclude_csv:
            import csv as _csv
            rows = list(_csv.DictReader(open(a.exclude_csv)))
            col = next(k for k in rows[0] if "name" in k.lower() or "clip" in k.lower() or "motion" in k.lower())
            drop = {Path(r[col]).stem for r in rows}
        sel = sorted(n for n in want if n in keep and n not in drop)
        print("SUBSET_FROM", len(want), "kept", len(sel), "missing", len(want - set(keep)), "excluded", len(want & drop), flush=True)
    else:
        order = sorted(groups); random.Random(a.seed).shuffle(order); sel, h = [], 0.0
        for g in order:
            if h >= a.hours: break
            for n in groups[g]: sel.append(n); h += (len(keep[n][1])-1)/POL_HZ/3600
    sel.sort(); hrs = write(Path(a.sub_out), [(n, keep[n][0], keep[n][1]) for n in sel], (f"same clips as {a.subset_from} minus upstream removed-shaking list" if a.subset_from else f"random {a.hours} h subset of source groups, seed {a.seed}; mirrors kept with their take"))
    print("SUBSET", hrs, f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__": main()
