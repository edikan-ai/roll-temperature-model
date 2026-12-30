"""
wear_model.py  --  the wear model and the measurement arithmetic, in one readable file.

THE MEASUREMENT
    The grinder measures the roll diameter before and after each grinding.
        measured loss  = diameter after the previous grinding  -  diameter before this grinding
    The first is taken on a cool roll, the second on a roll still warm from
    the mill. A warm roll is larger, so
        wear  =  measured loss  +  thermal expansion at the time of measurement
    The thermal expansion comes from the temperature model (roll_model.py).

THE WEAR MODEL (Oike form)
    For every coil c rolled in a campaign:
        P_c = F / (w * l)        mean contact pressure, MPa       F force (N), w strip width (mm)
        l   = sqrt(R * draft)    contact length, mm               draft = thickness in - thickness out
        G_c = r * l              reduction x contact length, mm   r = draft / thickness in
        N_c = L / (pi * D)       number of roll revolutions       L strip length, D roll diameter
    Wear of the campaign:
        W = c0 + a * sum_c ( P_c^beta * G_c^gamma * N_c )

    beta, gamma : exponents. beta = gamma = 1 is Archard's law (wear = pressure x sliding distance).
    a           : scale, found by a straight-line fit once beta and gamma are fixed.
    c0          : intercept (loss that does not depend on rolling), optional.

HOW beta AND gamma ARE FOUND
    The sum over coils sits inside the model, so taking logs does not make it
    linear. Instead: pick beta and gamma on a grid, compute the sum for every
    campaign, fit the straight line, record R2. Keep the pair with the highest R2.
"""
import numpy as np
import pandas as pd
from pathlib import Path

P = Path(__file__).resolve().parent


def load():
    """SYNTHETIC DATA, FOR DEMONSTRATION ONLY.
    Both files are made up by make_synthetic_data.py. The real campaigns and
    coils are proprietary and are not in this repository."""
    z = np.load(P / 'data/synthetic_wear_coils.npz')
    camp = pd.read_csv(P / 'data/synthetic_wear_campaigns.csv')
    coils = dict(cid=z['cid'], lnP=np.log(z['P']), lnG=np.log(z['G']), N=z['N'], F=z['F'], tonnage=z['tonnage'],
                 P=z['P'], G=z['G'])
    return coils, camp


def oike_sum(coils, n_campaigns, beta, gamma):
    """sum over the coils of each campaign of P^beta * G^gamma * N."""
    return np.bincount(coils['cid'], np.exp(beta * coils['lnP'] + gamma * coils['lnG']) * coils['N'], minlength=n_campaigns)


def line_fit(x, y, intercept=True):
    """Least-squares straight line y = c0 + a x. Returns a, c0, R2, residual standard deviation."""
    if intercept:
        a, c0 = np.polyfit(x, y, 1)
    else:
        a, c0 = float(x @ y / (x @ x)), 0.0
    res = y - (c0 + a * x)
    r2 = 1 - res @ res / ((y - y.mean()) @ (y - y.mean()))
    return float(a), float(c0), float(r2), float(res.std())


def grid_search(coils, y, mask, betas, gammas, intercept=True):
    """R2 for every (beta, gamma) pair. Returns the R2 table and the best pair."""
    n = len(y)
    R2 = np.zeros((len(betas), len(gammas)))
    for i, b in enumerate(betas):
        for j, g in enumerate(gammas):
            S = oike_sum(coils, n, b, g)
            R2[i, j] = line_fit(S[mask], y[mask], intercept)[2]
    i, j = np.unravel_index(R2.argmax(), R2.shape)
    return R2, float(betas[i]), float(gammas[j])


def simple_predictors(coils, n_campaigns):
    """The simpler things wear could be proportional to, for comparison."""
    return {
        'Number of coils': np.bincount(coils['cid'], minlength=n_campaigns).astype(float),
        'Tonnage rolled': np.bincount(coils['cid'], coils['tonnage'], minlength=n_campaigns),
        'Revolutions (sum of N)': np.bincount(coils['cid'], coils['N'], minlength=n_campaigns),
        'Force x revolutions': np.bincount(coils['cid'], coils['F'] * coils['N'], minlength=n_campaigns),
    }
