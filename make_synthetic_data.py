"""Writes the SYNTHETIC demonstration data in data/.

Every number produced here is made up. None of it comes from a real mill.
The original campaign and wear data behind the associated paper are proprietary
and are not in this repository. The files exist only so the app and the tests
run. Do not draw any conclusion about a real mill from them.

Run from this folder:  python3 make_synthetic_data.py
The seed is fixed, so the files in data/ can be regenerated exactly.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
rng = np.random.default_rng(2026)

# The one part that is not synthetic: the three heat transfer coefficients
# (contact, water, air; W/m2 K) fitted to the published Stevens record
# (data/stevens_points.csv). They are kept so the Stevens checks are unchanged.
STEVENS_FITTED_H = [14785.426879946239, 13571.625601404729, 1018.4614017509953]


def campaign(n_coils=60):
    """One made-up campaign with the keys Campaign.run() expects."""
    gaps = rng.uniform(60, 240, n_coils - 1)
    gaps[rng.choice(n_coils - 1, 5, replace=False)] = rng.uniform(600, 1200, 5)   # a few long stops
    return dict(
        name=f'Synthetic campaign, {n_coils} coils (demonstration only, not mill data)',
        R=0.32,                                                     # roll radius, m
        t_rev=rng.uniform(0.75, 1.25, n_coils).round(4).tolist(),   # time per revolution, s
        t_contact=rng.uniform(0.010, 0.020, n_coils).round(5).tolist(),  # contact time per revolution, s
        duration=rng.integers(80, 131, n_coils).astype(float).tolist(),  # time each coil is in the stand, s
        T_strip=rng.uniform(900, 960, n_coils).round(1).tolist(),   # strip temperature, C
        gaps=gaps.round(0).tolist(),                                # waits between coils, s
        tail=180.0,                                                 # time in the stand after the last coil, s
        delay=5400.0,                                               # time from removal to the grinder, s
        fitted_h=STEVENS_FITTED_H)


def wear(n_campaigns=50):
    """Made-up wear campaigns and their coils.

    The wear is generated from Archard's law (beta = gamma = 1) plus noise, so
    the grid search in the app has a known answer to find:
        wear = 0.05 + 1e-8 * sum(P * G * N) + noise
    The thermal expansion column is a made-up smooth function of the number of
    coils and the wait for the grinder. It is NOT an output of roll_model.py.
    """
    typical = {'F3': dict(P=400, G=8.0, N=150, F=2.0e7),            # per-stand centres, all invented
               'F4': dict(P=500, G=5.0, N=250, F=1.6e7),
               'F5': dict(P=600, G=3.0, N=400, F=1.2e7)}
    rows, coil = [], {q: [] for q in ('cid', 'P', 'G', 'N', 'F', 'tonnage')}
    for cid in range(n_campaigns):
        stand = ['F3', 'F4', 'F5'][cid % 3]
        n = int(rng.integers(15, 101))
        c = typical[stand]
        Pc = np.clip(rng.normal(c['P'], 60, n), 150, None)          # mean contact pressure, MPa
        Gc = np.clip(rng.normal(c['G'], 0.15 * c['G'], n), 0.5, None)    # reduction x contact length, mm
        Nc = np.clip(rng.normal(c['N'], 0.2 * c['N'], n), 30, None)      # revolutions per coil
        Fc = np.clip(rng.normal(c['F'], 0.15 * c['F'], n), 3e6, None)    # rolling force, N
        delay_h = float(rng.uniform(0.5, 4.0))
        true_wear = 0.05 + 1e-8 * float((Pc * Gc * Nc).sum()) + float(rng.normal(0, 0.04))
        warm = 1 - np.exp(-n / 35)
        expansion = 0.28 * warm * np.exp(-delay_h / 5)
        rows.append(dict(cid=cid, stand=stand, n_coils=n, radius_m=round(float(rng.uniform(0.30, 0.34)), 4),
                         delay_h=round(delay_h, 2), measured_loss_mm=round(true_wear - expansion, 3),
                         expansion_mm=round(float(expansion), 4),
                         surface_removal_C=round(30 + 30 * warm + float(rng.normal(0, 2)), 1), coils_used=n))
        for q, v in (('cid', np.full(n, cid)), ('P', Pc), ('G', Gc), ('N', Nc), ('F', Fc), ('tonnage', rng.uniform(20, 26, n))):
            coil[q].append(v)
    coil = {q: np.concatenate(v) for q, v in coil.items()}
    coil['cid'] = coil['cid'].astype(np.int32)
    return pd.DataFrame(rows), coil


if __name__ == '__main__':
    (P / 'data/synthetic_campaign.json').write_text(json.dumps(campaign(), indent=1) + '\n')
    camp, coil = wear()
    camp.to_csv(P / 'data/synthetic_wear_campaigns.csv', index=False)
    np.savez_compressed(P / 'data/synthetic_wear_coils.npz', **coil)
    print('wrote synthetic_campaign.json,', len(camp), 'synthetic wear campaigns,', len(coil['cid']), 'synthetic coils')
