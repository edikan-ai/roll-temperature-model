"""Checks roll_model.py two ways.

1. Stevens: model against the published thermocouple record (data/stevens_points.csv),
   with both solution methods at two resolutions.
2. Campaign: the series solution against the finite-volume solution on the
   SYNTHETIC campaign. This is a self-consistency check of the two methods. It
   says nothing about a real mill, because the campaign is made up.

Run:  python3 check.py          (the same checks run under pytest, see tests/)
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import json, time, numpy as np
from pathlib import Path
import roll_model as rm

P = Path(__file__).resolve().parent

# Model settings used for the campaign check (the defaults of the app).
K, ALPHA, H_BETWEEN, H_AFTER, T_AMB, CTE, WATER_SHARE = 32., 8.92e-6, 20., 8., 30., 1.25e-5, 0.3

# Mean error (model minus measurement, K) at the four Stevens thermocouples,
# recorded with the fitted coefficients and the finite-volume method, 200 cells.
STEVENS_RECORDED = (+3.1, -7.9, -1.0, +9.9)
STEVENS_CASES = [('finite volume, 200 cells', 'fv', 200), ('finite volume, 800 cells', 'fv', 800),
                 ('series, 600 terms', 'series', 600), ('series, 2000 terms', 'series', 2000)]

# Stated tolerances for the campaign check (series against finite volume).
# Changing the resolution of either method moves its answer by about 0.03 K,
# so the two are required to agree to within 0.05 K.
TOL_EXPANSION_MM = 0.0005     # diameter expansion at the grinder
TOL_TEMPERATURE_K = 0.05      # mean temperature at removal and at the grinder


def load_campaign():
    """SYNTHETIC DATA, FOR DEMONSTRATION ONLY.
    synthetic_campaign.json is made up by make_synthetic_data.py. The real
    campaign behind the associated paper is proprietary and is not in this
    repository. The one exception is 'fitted_h': three heat transfer
    coefficients fitted to the published Stevens record."""
    return json.loads((P / 'data/synthetic_campaign.json').read_text())


def stevens_bias(method, n, h=None):
    """Mean error (model minus measurement, K) at the four Stevens thermocouples."""
    h = load_campaign()['fitted_h'] if h is None else h
    a = np.loadtxt(P / 'data/stevens_points.csv', delimiter=',', skiprows=1)
    t, y, di = a[:, 0], a[:, 1], a[:, 2].astype(int)
    dep = np.array([0, .14, .27, .75, 2.75]) * .0254
    st, starts, _ = rm.stevens_stages(h[0], h[1], h[2], data_times=t)
    solve = rm.fv_stages if method == 'fv' else rm.series_stages
    tt, Y = rm.join(solve(.25, 31.08712, 9.04e-6, st, 20., dep, n), starts)
    return [float((np.array([np.interp(q, tt, Y[:, j]) for q in t[di == j]]) - y[di == j]).mean()) for j in range(4)]


def campaign_series(c, n_terms=256, n_terms_contact=2048):
    """The campaign by the series solution (class Campaign), for ONE surface
    position, so that it is the same problem as campaign_fv below."""
    h = c['fitted_h']
    return rm.Campaign(c['R'], K, ALPHA, h[0], h[1], h[2], H_BETWEEN, H_AFTER, T_AMB, CTE,
                       n_terms, n_terms_contact).run(c, WATER_SHARE, n_sectors=1)


def campaign_fv(c, n_cells=400):
    """The same campaign by finite volume: every contact, water and air stage of
    every revolution, written out one after another for one surface position
    that starts half-way round the roll (as Campaign does with one sector).
    Nothing is taken from the series code except the list of events."""
    h, R = c['fitted_h'], c['R']
    stages, phase = [], 0.5
    for i, (tr, tc, dur, Ts) in enumerate(zip(c['t_rev'], c['t_contact'], c['duration'], c['T_strip'])):
        edges = [0, tc, tc + WATER_SHARE * (tr - tc), tr]
        kinds = [(h[0], Ts), (h[1], T_AMB), (h[2], T_AMB)]
        pos, left = phase * tr, dur                      # position in the revolution (s), time left in the coil
        while left > 1e-12:
            j = max(q for q in range(3) if pos >= edges[q] - 1e-12)
            dt = min(edges[j + 1] - pos, left)
            if dt > 1e-12:
                stages.append((kinds[j][0], kinds[j][1], dt, [dt]))
            left -= dt
            pos = 0.0 if j == 2 and abs(pos + dt - tr) < 1e-12 else pos + dt
        phase = (phase + dur / tr) % 1
        if i < len(c['gaps']):
            stages.append((H_BETWEEN, T_AMB, c['gaps'][i], [c['gaps'][i]]))
            phase = (phase + c['gaps'][i] / tr) % 1
    stages.append((H_AFTER, T_AMB, c['tail'], [c['tail']]))          # in the stand after the last coil
    stages.append((H_AFTER, T_AMB, c['delay'], [c['delay']]))        # waiting for the grinder
    # Read the profile at the ring centres, then take the area-weighted mean.
    faces = R - R * np.linspace(1, 0, n_cells + 1) ** 2
    r = np.r_[0, (faces[1:] + faces[:-1]) / 2, R]
    out = rm.fv_stages(R, K, ALPHA, stages, T_AMB, R - r, n_cells)

    def mean(T):
        f = T * r
        return float(((f[1:] + f[:-1]) / 2 * np.diff(r)).sum() * 2 / R ** 2)

    removal, grinder = out[-2][1][-1], out[-1][1][-1]
    return dict(mean_at_removal_C=mean(removal), surface_at_removal_C=float(removal[-1]),
                mean_at_grinder_C=mean(grinder), expansion_mm=float(rm.expansion_mm(mean(grinder), T_AMB, R, CTE)),
                stages=len(stages))


def campaign_agreement(c=None):
    """Runs both methods on the synthetic campaign. Returns (series, finite volume, differences)."""
    c = load_campaign() if c is None else c
    s, f = campaign_series(c), campaign_fv(c)
    return s, f, {q: s[q] - f[q] for q in ('expansion_mm', 'mean_at_grinder_C', 'mean_at_removal_C')}


if __name__ == '__main__':
    c = load_campaign()
    print('STEVENS (published record)')
    for name, method, n in STEVENS_CASES:
        t0 = time.perf_counter(); bias = stevens_bias(method, n, c['fitted_h'])
        print(f"  {name}: mean error {', '.join(f'{b:+.1f}' for b in bias)} K "
              f"(recorded {', '.join(f'{b:+.1f}' for b in STEVENS_RECORDED)}), {time.perf_counter()-t0:.1f} s")
    print('CAMPAIGN (synthetic data: series against finite volume, one surface position)')
    t0 = time.perf_counter(); s, f, d = campaign_agreement(c)
    print(f"  series:        expansion {s['expansion_mm']:.4f} mm, mean at grinder {s['mean_at_grinder_C']:.2f} C, "
          f"mean at removal {s['mean_at_removal_C']:.2f} C")
    print(f"  finite volume: expansion {f['expansion_mm']:.4f} mm, mean at grinder {f['mean_at_grinder_C']:.2f} C, "
          f"mean at removal {f['mean_at_removal_C']:.2f} C, {f['stages']} stages")
    ok = (abs(d['expansion_mm']) < TOL_EXPANSION_MM and abs(d['mean_at_grinder_C']) < TOL_TEMPERATURE_K
          and abs(d['mean_at_removal_C']) < TOL_TEMPERATURE_K)
    print(f"  difference: {d['expansion_mm']:+.4f} mm, {d['mean_at_grinder_C']:+.3f} K at the grinder, "
          f"{d['mean_at_removal_C']:+.3f} K at removal (tolerance {TOL_EXPANSION_MM} mm, {TOL_TEMPERATURE_K} K): "
          f"{'AGREE' if ok else 'DISAGREE'}, {time.perf_counter()-t0:.1f} s")
    raise SystemExit(0 if ok else 1)
