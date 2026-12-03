"""Measure the rotational symmetries of every object: the implementation of data/ANNOTATIONS.md.

A candidate rotation S about an axis (direction u through a point p) is accepted, as in BOP
Challenge 2020 (sec. 2.3, step 1), iff the Hausdorff distance between the model vertices and
their image under S is below eps = max(15 mm, 0.1 d). This is `--criterion bop`, the default; it
yields the HAUS_* tables of evaluation/evaluator.py, the revised annotation of the paper.
`--criterion mean` is an alternative rule (mean nearest-neighbour displacement <= 0.015 d) that
the paper does not use.

Three details decide the outcome and each one silently misjudges objects if dropped:

  axis      direction AND through-point are fitted, then refined on the error itself -- a mug's
            axis is degrees off model Z and its centroid is not on it, so testing about model Z
            calls a symmetric object asymmetric.
  n-fold    every rotation 2*pi*k/n for k = 1..n-1 must pass, not only the generator.
  closure   n is accepted only if every divisor of n passes too, since a cyclic group of order n
            contains one of order m for every m dividing n.

Continuous symmetry is declared when all of n = 2..6 pass: a body of revolution is flat in n,
a merely round object degrades as n grows.

    python evaluation/detect_symmetry.py --datasets ycbv lm toyl nocs            # measure and print
    python evaluation/detect_symmetry.py --datasets ycbv lm toyl nocs --emit     # print the HAUS_* tables
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import trimesh
from scipy.optimize import minimize

_BENCH = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.dirname(_BENCH)
sys.path[:0] = [_PROJ, _BENCH, os.path.join(_PROJ, 'data')]

TOL = 0.015
NFOLDS = (2, 3, 4, 5, 6)
MIN_AXIS_ANGLE = 60.0       # two fits closer than this are the same axis found twice

# Two acceptance rules, on the same fitted axes (see data/ANNOTATIONS.md section 9).
#   'mean'  err = mean nearest-neighbour displacement over surface samples, / d;  accept <= TOL
#   'bop'   BOP Challenge 2020 section 2.3 step 1: h = HAUSDORFF over model vertices;
#           accept < eps = max(15 mm, 0.1 d).  BOP's step 2 -- keeping only the transformations
#           "that cannot be resolved by the model texture (decided subjectively by the organizers
#           of the challenge)" -- has no numeric form and is not reproduced.
CRITERION = 'bop'
N_QUERY, N_TARGET = 3000, 60000
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

# dataset -> (mesh directory relative to the project, extension, how an object id is written)
SOURCES = {
    'ycbv': ('pose_data/ycbv/models_eval', 'ply', 'int'),
    'lm':   ('pose_data/lm/models_eval',   'ply', 'int'),
    'toyl': ('pose_data/toyl/models_bop',  'ply', 'int'),
    'nocs': ('pose_data/nocs/obj_models/real_test', 'obj', 'str'),
}
REPLACE = {'nocs'}          # corrected rather than extended (ANNOTATIONS.md section 4)


# ── geometry ────────────────────────────────────────────────────────────────

def load_mesh(ds, path):
    """The mesh as the METRIC sees it, in millimetres.

    BOP .ply models are already in mm. The NOCS .obj files are normalised to unit diagonal and
    the metric does not read them directly -- evaluator._load_nocs_model takes the sibling
    _vertices.txt and multiplies by 1000. Measuring the .obj as-is puts every distance a factor
    of ~1000 below the diameter it is normalised by, which silently reports every object,
    cameras included, as a perfect body of revolution.
    """
    m = trimesh.load(path, force='mesh', process=False)
    if ds == 'nocs':
        v = np.loadtxt(os.path.splitext(path)[0] + '_vertices.txt', dtype=np.float64) * 1000.0
        assert len(v) == len(m.vertices), f'{path}: vertices.txt and .obj disagree'
        m = trimesh.Trimesh(vertices=v, faces=m.faces, process=False)
    return m


def load_points(mesh, diameter):
    """Surface samples in the working frame: centroid at the origin, distances in diameters.

    Everything fitted here therefore lives in that frame, while models_info.json -- and so
    `misc.get_symmetry_transformations`, which reads `offset` to place a continuous axis -- is in
    MODEL MILLIMETRES. `to_model()` is the conversion, and nothing is emitted without it.
    """
    c = np.asarray(mesh.vertices).mean(0)
    q, _ = trimesh.sample.sample_surface(mesh, N_QUERY, seed=0)
    t, _ = trimesh.sample.sample_surface(mesh, N_TARGET, seed=1)
    q = (np.asarray(q, np.float64) - c) / diameter
    t = (np.asarray(t, np.float64) - c) / diameter
    return (torch.tensor(q, dtype=torch.float32, device=DEV),
            torch.tensor(t, dtype=torch.float32, device=DEV))


def to_model(p, mesh, diameter):
    """Working-frame point -> model millimetres, the frame models_info.json is written in."""
    return np.asarray(mesh.vertices).mean(0) + np.asarray(p, np.float64) * diameter


def rot(u, th):
    u = np.asarray(u, np.float64)
    u = u / (np.linalg.norm(u) + 1e-12)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def err(Q, T, R, p):
    Rp = torch.tensor(R, dtype=torch.float32, device=DEV)
    pp = torch.tensor(np.asarray(p, np.float64), dtype=torch.float32, device=DEV)
    X = (Q - pp) @ Rp.T + pp
    s = 0.0
    for i in range(0, X.shape[0], 1024):
        s += float(torch.cdist(X[i:i + 1024], T).min(1).values.sum())
    return s / X.shape[0]


def hausdorff(Vq, Vt, R, p):
    """BOP's h: the two-sided Hausdorff distance between a vertex set and its image under R."""
    Rp = torch.tensor(R, dtype=torch.float32, device=DEV)
    pp = torch.tensor(np.asarray(p, np.float64), dtype=torch.float32, device=DEV)
    X = (Vq - pp) @ Rp.T + pp
    out = 0.0
    for A, B in ((X, Vt), (Vt, X)):
        for i in range(0, A.shape[0], 512):
            out = max(out, float(torch.cdist(A[i:i + 512], B).min(1).values.max()))
    return out


def load_vertices(mesh, diameter, cap=20000):
    """Model vertices, centred and normalised by the diameter, for the Hausdorff criterion."""
    V = np.asarray(mesh.vertices, np.float64)
    V = torch.tensor((V - V.mean(0)) / diameter, dtype=torch.float32, device=DEV)
    if V.shape[0] > cap:                      # the pass is O(n^2); BOP uses every vertex
        g = torch.Generator(device=DEV).manual_seed(0)
        V = V[torch.randperm(V.shape[0], generator=g, device=DEV)[:cap]]
    return V


def _unpack(x):
    """(theta, phi, a, b) -> unit axis, through-point in the plane normal to it."""
    th, ph, a, b = x
    u = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    e1 = np.cross(u, [0, 0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(u, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return u, a * e1 + b * np.cross(u, e1)


def close_group(generators, max_order=48, tol=1e-6):
    """Every rotation the generators produce, identity first.

    Two perpendicular half-turns generate a third, so a group has elements nobody fitted; those
    are the ones that break first on a shape that is not really symmetric, which is why the
    acceptance below scores the closure and not just the generators.
    """
    gens = []
    for n, a in generators:
        a = np.asarray(a, np.float64)
        a = a / np.linalg.norm(a)
        for k in range(1, n):
            gens.append(rot(a, 2 * np.pi * k / n))
    elems, frontier = [np.eye(3)], list(gens)
    while frontier and len(elems) < max_order:
        R = frontier.pop()
        if any(np.abs(R - E).max() < tol for E in elems):
            continue
        elems.append(R)
        frontier.extend(R @ g for g in gens)
    return elems


def _orthonormalise(us):
    """Nearest orthonormal frame to three fitted directions (polar factor of the stack)."""
    U, _, Vt = np.linalg.svd(np.stack(us))
    return U @ Vt


def _concurrent_point(us, ps):
    """Least-squares point closest to all the axis lines.

    A group needs its axes CONCURRENT as well as perpendicular, and independent fits do not give
    that: each returns the point of its own axis nearest the origin, so for an orthonormal triple
    through a centre c the three come back at c - u_i (u_i . c) and their mean is 2c/3, not c.
    """
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for u, p in zip(us, ps):
        P = np.eye(3) - np.outer(u, u)
        A += P
        b += P @ p
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _seeds(mesh):
    dirs = [np.asarray(v, np.float64) for v in mesh.principal_inertia_vectors]
    dirs += [np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])]
    out = []
    for d in dirs:
        d = d / np.linalg.norm(d)
        out.append(np.array([np.arccos(np.clip(d[2], -1, 1)), np.arctan2(d[1], d[0]), 0.0, 0.0]))
    return out


def fit(Q, T, angles, seeds):
    """Axis and through-point minimising the WORST err over `angles`."""
    def obj(x):
        u, p = _unpack(x)
        return max(err(Q, T, rot(u, th), p) for th in angles)
    best = (np.inf, None)
    for s in seeds:
        r = minimize(obj, s, method='Nelder-Mead',
                     options=dict(maxfev=150, xatol=1e-3, fatol=1e-5))
        if r.fun < best[0]:
            best = (float(r.fun), r.x)
    return best


def analyse(ds, path, diameter):
    mesh = load_mesh(ds, path)
    Q, T = load_points(mesh, diameter)
    seeds = _seeds(mesh)
    e2, x2 = fit(Q, T, [np.pi], seeds)                                     # best 2-fold
    # Fitting against all 20 rotations of n = 2..6 costs 20 nearest-neighbour passes per
    # optimiser step. The generators of three different orders pin the axis just as well, and
    # the full set is verified below on the axis that comes out, so nothing is ever accepted
    # without having been checked at every rotation.
    _, xc = fit(Q, T, [np.pi, 2 * np.pi / 3, 2 * np.pi / 5], seeds)
    u2, p2 = _unpack(x2)
    uc, pc = _unpack(xc)
    if uc[np.argmax(np.abs(uc))] < 0:            # sign of an axis is arbitrary; fix it
        uc = -uc
    if u2[np.argmax(np.abs(u2))] < 0:
        u2 = -u2

    # The axes above are fitted on the mean statistic either way: BOP publishes how a candidate
    # is TESTED, not how one is proposed, so holding the axes fixed is what makes the two
    # criteria comparable -- they then differ in the statistic and the threshold, nothing else.
    if CRITERION == 'bop':
        V = load_vertices(mesh, diameter)
        tol = max(15.0, 0.1 * diameter) / diameter
        score = lambda R, p: hausdorff(V, V, R, p)
    else:
        tol = TOL
        score = lambda R, p: err(Q, T, R, p)

    per = {n: max(score(rot(uc, 2 * np.pi * k / n), pc) for k in range(1, n)) for n in NFOLDS}
    # The 2-fold has a fit of its own and it does not always win; whichever does becomes THE
    # 2-fold, axis and through-point together, so that what is emitted is what was accepted.
    e2_own = score(rot(u2, np.pi), p2)
    if e2_own < per[2]:
        per[2] = e2_own
    else:
        u2, p2 = uc, pc
    ec = max(per.values())
    out = dict(err2=per[2], errc=ec, axis2=u2, point2=p2, axisc=uc, pointc=pc, tol=tol,
               continuous=ec <= tol, orders=[], per_order=per, mesh=mesh, diameter=diameter,
               score=score)
    if out['continuous']:
        return out
    for n in NFOLDS:                             # closure over divisors
        if all(per[m] <= tol for m in NFOLDS if n % m == 0):
            out['orders'].append(n)
    if out['orders']:
        _secondary_axes(mesh, Q, T, seeds, score, tol, out)
    return out


def _secondary_axes(mesh, Q, T, seeds, score, tol, out):
    """Promote the principal cyclic subgroup to the full group.

    A prism is not cyclic: a brick with three distinct edge lengths is D2 (order 4) and a
    square-section prism is D4 (order 8).  Candidate secondary axes are 2-folds fitted from the
    principal inertia directions -- fitted on the mean statistic either way, because BOP
    publishes how a candidate is TESTED, not how one is proposed -- then made concurrent with the
    principal axis and accepted under whichever criterion is in force.

    Two fits closer than MIN_AXIS_ANGLE are one axis found twice, not two.
    """
    n = max(out['orders'])
    u1 = out['axis2'] if n == 2 else out['axisc']
    p1 = out['point2'] if n == 2 else out['pointc']
    cand = []
    for v in mesh.principal_inertia_vectors:
        v = np.array(v, np.float64)
        v = v / np.linalg.norm(v)
        seed = np.array([np.arccos(np.clip(v[2], -1, 1)), np.arctan2(v[1], v[0]), 0.0, 0.0])
        _, x = fit(Q, T, [np.pi], [seed])
        u, p = _unpack(x)
        ang = lambda a, b: np.degrees(np.arccos(min(1.0, abs(float(a @ b)))))
        if ang(u, u1) < MIN_AXIS_ANGLE or any(ang(u, w) < MIN_AXIS_ANGLE for w, _ in cand):
            continue
        cand.append((u, p))
    out['secondary'] = []
    if len(cand) < 2:
        out['point'] = p1
        out['axis'] = u1
        return
    frame = _orthonormalise([u1] + [u for u, _ in cand[:2]])
    centre = _concurrent_point(list(frame), [p1] + [p for _, p in cand[:2]])
    out['point'] = centre
    out['axis'] = frame[0]
    # Moving to a common frame and a common centre changes the principal axis too, so re-score
    # it there: a promotion that breaks the symmetry it started from is not a promotion.
    principal = max(score(rot(frame[0], 2 * np.pi * k / n), centre) for k in range(1, n))
    if principal > tol:
        out['point'], out['axis'] = p1, u1
        return
    # Add a secondary axis only if the group it produces holds up ELEMENT BY ELEMENT. Scoring
    # the generators alone promoted TOYL 9 (a crocodile, admitted at all only because eps grows
    # to 30 mm on a 304 mm object) to D2, whose implied third half-turn then measured 33.9 mm.
    for u in frame[1:]:
        if score(rot(u, np.pi), centre) > tol:
            continue
        trial = [(n, out['axis'])] + [(2, w) for w, _ in out['secondary']] + [(2, u)]
        worst = max(score(R, centre) for R in close_group(trial)[1:])
        if worst <= tol:
            out['secondary'].append((u, float(worst)))


# ── reporting ───────────────────────────────────────────────────────────────

def declared(info):
    if info.get('symmetries_continuous'):
        return 'continuous'
    if info.get('symmetries_discrete'):
        return f"discrete x{len(info['symmetries_discrete'])}"
    return '-'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=list(SOURCES))
    ap.add_argument('--calibrate', action='store_true',
                    help="print the statistic next to each object's DECLARED status and stop")
    ap.add_argument('--emit', action='store_true',
                    help='print the tables in the form evaluator.py holds them (HAUS_* with --criterion bop)')
    ap.add_argument('--max-order', type=int, default=6,
                    help='highest n tested; 6 is the rule, the census of ANNOTATIONS.md section 9 uses 8 '
                         '(no verdict in it depends on n = 7 or 8, only the reported maxima)')
    ap.add_argument('--criterion', choices=('bop', 'mean'), default='bop',
                    help="'bop' (default; BOP 2020 sec 2.3 step 1: Hausdorff over vertices < "
                         "max(15 mm, 0.1 d); the revised annotation of the paper) or 'mean' (err <= 0.015)")
    a = ap.parse_args()
    global CRITERION, NFOLDS
    CRITERION = a.criterion
    NFOLDS = tuple(range(2, a.max_order + 1))

    cont, disc, removed = [], [], []
    for ds in a.datasets:
        sub, ext, kind = SOURCES[ds]
        d = os.path.join(_PROJ, sub)
        mi = json.load(open(os.path.join(d, 'models_info.json')))
        rule = ('err <= 0.015' if CRITERION == 'mean'
                else 'Hausdorff < max(15 mm, 0.1 d)  [BOP 2020 sec 2.3 step 1]')
        print(f'\n=== {ds}   ({rule}, {"replace" if ds in REPLACE else "union"}) ===')
        print(f'{"object":>28}{"declared":>14}{"err 2-fold":>12}{"err cont":>10}   measured')
        for f in sorted(os.listdir(d)):
            if not f.endswith('.' + ext):
                continue
            oid = str(int(os.path.splitext(f)[0][4:])) if kind == 'int' else os.path.splitext(f)[0]
            if oid not in mi:
                continue
            info = mi[oid]
            r = analyse(ds, os.path.join(d, f), float(info['diameter']))
            m = ('continuous' if r['continuous'] else
                 (f"{group_name(r)} order {group_order(r)}" if r['orders'] else '-'))
            print(f'{oid[:26]:>28}{declared(info):>14}{r["err2"]:12.4f}{r["errc"]:10.4f}   {m}')
            if r['continuous']:
                cont.append((ds, oid, r))
            elif 2 in r['orders']:
                disc.append((ds, oid, r))
            elif ds in REPLACE and declared(info) != '-':
                removed.append((ds, oid, r))

    if a.calibrate:
        return
    if a.emit:
        rd = lambda v: [round(float(x), 4) for x in v]
        tag = 'HAUS' if CRITERION == 'bop' else 'MEASURED'
        # `score` works in the fit frame (distances in diameters); BOP's eps is quoted in
        # millimetres, so scale back for the comment and say which it is.
        fmt = ((lambda r, v: f'h {v * r["diameter"]:.1f} mm < eps {r["tol"] * r["diameter"]:.1f}')
               if CRITERION == 'bop' else (lambda r, v: f'err {v:.4f}'))
        bad = []

        def check(r, axis, point_mm, orders):
            """Re-score the entry AS EMITTED: model-millimetre point, back through the fit frame.

            A unit slip between the two frames is silent -- the table still loads and the metric
            still runs, it just minimises over rotations that do not map the model onto itself --
            so nothing is printed that has not survived this.
            """
            p = (np.asarray(point_mm) - np.asarray(r['mesh'].vertices).mean(0)) / r['diameter']
            worst = max(r['score'](rot(axis, 2 * np.pi * k / n), p)
                        for n in orders for k in range(1, n))
            return worst, worst <= r['tol']

        print(f'\n{tag}_CONTINUOUS = {{')
        for ds, oid, r in cont:
            pt = to_model(r['pointc'], r['mesh'], r['diameter'])
            w, ok = check(r, r['axisc'], pt, NFOLDS)
            if not ok:
                bad.append((ds, oid, w, r['tol']))
            print(f"    ('{ds}', '{oid}'): ({rd(r['axisc'])}, {rd(pt)}),   # {fmt(r, w)}")
        print('}\n\n' + tag + '_DISCRETE = {')
        for ds, oid, r in disc:
            pt = to_model(r.get('point', r['point2']), r['mesh'], r['diameter'])
            n = max(r['orders'])
            gens = [(n, r.get('axis', r['axis2']))] + [(2, u) for u, _ in r.get('secondary', [])]
            w, ok = check(r, gens[0][1], pt, [n])
            for _, u in gens[1:]:
                w2, ok2 = check(r, u, pt, [2])
                w, ok = max(w, w2), ok and ok2
            if not ok:
                bad.append((ds, oid, w, r['tol']))
            body = ', '.join(f'({k}, {rd(u)})' for k, u in gens)
            print(f"    ('{ds}', '{oid}'): ({rd(pt)}, [{body}]),"
                  f"   # {group_name(r)}, order {group_order(r)}, {fmt(r, w)}")
        print('}\n\n' + tag + '_REMOVED = {')
        for ds, oid, r in removed:
            print(f"    ('{ds}', '{oid}'),   # {fmt(r, min(r['err2'], r['errc']))}")
        print('}')
        if bad:
            print('\n*** NOT SELF-CONSISTENT -- do not paste this table ***')
            for ds, oid, w, t in bad:
                print(f'    {ds}/{oid}: re-scored {w:.4f} against tolerance {t:.4f}')
            sys.exit(1)
        print(f'\n# every entry re-scored from the model mesh in millimetres and within tolerance')


def group_name(r):
    """C_n, or D_n as soon as ONE perpendicular half-turn is accepted.

    Two perpendicular half-turns already generate the third, so a single verified secondary axis
    is enough to make the group dihedral -- requiring two would name D2 as C2 and hand the metric
    half the rotations the object has.
    """
    n = max(r['orders'])
    if r.get('secondary'):
        return 'D2 (Klein)' if n == 2 else f'D{n}'
    return f'C{n}'


def group_order(r):
    n = max(r['orders'])
    return 2 * n if r.get('secondary') else n


if __name__ == '__main__':
    main()
