"""Aggregate the outputs of scripts/run_paper.sh into the numbers of the paper.

    python scripts/aggregate.py <out_dir> [<out_dir> ...] [--metric AR]

Reads <out_dir>/s<seed>/<dataset>/<selector>/summary.csv (one row per query), prints the mean of
the metric per dataset (x100), the mean over the six benchmarks, and the standard deviation of
that mean over the seeds. The paper reports the average of three seeds.

Full-split frame counts, to check that a run is complete:
    ycbv 4107, ycbineoat 746, ho3d 2008, lm 3000, nocs (REAL275) 2000, toyl (Toyota-Light) 2000.
"""
import argparse
import csv
import glob
import os

import warnings

import numpy as np

warnings.simplefilter("ignore", RuntimeWarning)   # a dataset that was not run prints as '-'

DATASETS = ['ycbv', 'ycbineoat', 'ho3d', 'lm', 'nocs', 'toyl']
N_FULL = dict(ycbv=4107, ycbineoat=746, ho3d=2008, lm=3000, nocs=2000, toyl=2000)


def read(path, metric):
    with open(path, newline='') as f:
        return [float(r[metric]) for r in csv.DictReader(f) if r.get(metric) not in (None, '')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', nargs='+')
    p.add_argument('--metric', default='AR', help='column of summary.csv, e.g. AR, "ADD(S)-0.1d", MSSD')
    p.add_argument('--selector', default='sdf_colorfield')
    a = p.parse_args()
    print(f"{'run':28s}" + ''.join(f'{d:>10s}' for d in DATASETS) + f"{'mean':>9s}{'sd':>6s}  seeds  frames")
    for out in a.out:
        seeds = sorted(glob.glob(os.path.join(out, 's*')))
        per_seed, n_frames = [], 0
        for sd in seeds:
            row = []
            for ds in DATASETS:
                f = os.path.join(sd, ds, a.selector, 'summary.csv')
                v = read(f, a.metric) if os.path.isfile(f) else []
                n_frames += len(v)
                row.append(100 * np.mean(v) if v else np.nan)
            per_seed.append(row)
        if not per_seed:
            print(f'{out:28s}  (no s*/ runs found)')
            continue
        P = np.array(per_seed)
        ds_mean = np.nanmean(P, 0)
        seed_mean = np.nanmean(P, 1)
        full = len(seeds) * sum(N_FULL.values())
        print(f'{os.path.basename(out.rstrip("/")):28s}' + ''.join(f'{x:10.2f}' if np.isfinite(x) else f"{'-':>10s}" for x in ds_mean)
              + f'{np.nanmean(ds_mean):9.2f}{np.std(seed_mean):6.2f}  {len(seeds):5d}  {n_frames}/{full}')


if __name__ == '__main__':
    main()
