"""
roll_model.py  --  the roll temperature model in one readable file.

Every physical number is a named argument. check.py checks the model against
the published Stevens record and checks the two solution methods against
each other.

THE PROBLEM
    A solid cylinder (the work roll) of radius R. Temperature depends on the
    radius r and on time t only:

        dT/dt = alpha * (1/r) d/dr ( r dT/dr )                (heat conduction)

    At the surface, heat leaves or enters by convection:

        -k dT/dr = h * (T_surface - T_env)        at r = R    (boundary condition)

    k      conductivity of the roll, W/m K   (how easily heat moves through it)
    alpha  diffusivity, m2/s = k / (density * specific heat)  (how fast a
           temperature change travels inward)
    h      heat transfer coefficient, W/m2 K (how strongly the surroundings pull
           the surface toward their own temperature T_env)

    One point on the surface meets, in every revolution, three surroundings
    one after another. Each is a STAGE with its own h and T_env:

        contact  with the hot strip     h_contact, T_env = strip temperature
        water    from the cooling sprays h_water,   T_env = water temperature
        air      for the rest of the turn h_air,    T_env = air temperature

    Within one stage h is constant, and the equation has an exact solution.
    The job of the "solver" is to apply that solution stage after stage,
    each stage starting from the temperature profile the previous one left.

TWO WAYS TO SOLVE ONE STAGE
    1. Series (class Basis, function series_stages, class Campaign)
    2. Finite volume (function fv_stages)
    Both take the same list of stages and return the same kind of answer.
"""
import numpy as np
from scipy.special import j0, j1, jn_zeros
from scipy.optimize import brentq
from scipy.linalg import eigh_tridiagonal


# ----------------------------------------------------------------------------
# 1. SERIES SOLUTION
# ----------------------------------------------------------------------------
class Basis:
    """Everything that belongs to ONE value of h (one kind of stage).

    Inside a stage, write theta = T - T_env. The exact solution is a sum of
    fixed shapes, each fading at its own rate:

        theta(r, t) = sum_n  b_n * J0(lam_n * r / R) * exp(-rate_n * t)

    J0 is the Bessel function (the cylinder's version of a cosine).
    lam_n are the roots of      lam * J1(lam) = Bi * J0(lam),   Bi = h R / k.
    That root equation IS the boundary condition: only shapes whose slope at
    the surface matches the convection law are allowed.
    rate_n = alpha * (lam_n / R)^2 : sharp shapes (large lam) fade fast.

    The numbers b_n are the "coefficients". They are the state of the roll:
    knowing all b_n is the same as knowing the whole temperature profile.
    """

    def __init__(self, h, R, k, alpha, n_terms):
        self.h, self.R, self.k, self.alpha, self.n = h, R, k, alpha, n_terms
        biot = h * R / k
        # One root lies between each pair of consecutive zeros of J0.
        z = np.r_[0, jn_zeros(0, n_terms)]
        self.lam = np.array([brentq(lambda x: x * j1(x) - biot * j0(x), a + 1e-11, b - 1e-11)
                             for a, b in zip(z[:-1], z[1:])])
        # Size of each shape (integral of r * J0^2 over the radius).
        self.norm = R * R / 2 * (j0(self.lam) ** 2 + j1(self.lam) ** 2)
        # Coefficients of a uniform temperature of 1 degree.
        self.unit = (R * R * j1(self.lam) / self.lam) / self.norm
        # Decay rate of each shape, 1/s.
        self.rate = alpha * (self.lam / R) ** 2
        # Weights that turn coefficients into the area-mean temperature.
        self.mean_weights = 2 * j1(self.lam) / self.lam

    def shapes_at(self, depth):
        """Matrix that turns coefficients into temperatures at given depths
        below the surface (depth 0 = surface)."""
        return j0(np.outer(1 - np.atleast_1d(depth) / self.R, self.lam))

    def to(self, other):
        """Matrix that re-expresses a profile, written in this stage's shapes,
        in the shapes of another stage (other h). This is the hand-over of the
        whole temperature profile from one stage to the next: the reason the
        next stage starts from a non-uniform temperature."""
        if self.h == other.h and self.n == other.n:
            return np.eye(self.n)
        a = self.lam[:, None]
        b = other.lam[None, :]
        overlap = self.R ** 2 * (a * j1(a) * j0(b) - b * j0(a) * j1(b)) / (a * a - b * b)
        return overlap.T / other.norm[:, None]


def series_stages(R, k, alpha, stages, T_initial, depths, n_terms=400, cache=None, uniform_restart=False):
    """Run a list of stages with the series solution.

    stages : list of (h, T_env, duration_s, times_s) ; times are measured from
             the start of that stage and say where the answer is wanted.
    Returns a list of (times, temperatures[len(times), len(depths)]).

    uniform_restart=True is the WRONG textbook shortcut, kept only to show what
    it costs: every stage restarts from a uniform temperature equal to the
    roll's mean, throwing away the shape of the profile.
    """
    cache = {} if cache is None else cache

    def basis(h):
        key = (h, R, k, alpha, n_terms)
        if key not in cache:
            cache[key] = Basis(h, R, k, alpha, n_terms)
        return cache[key]

    out, b, prev, prev_env = [], None, None, None
    for h, env, duration, times in stages:
        B = basis(h)
        if b is None:                       # first stage: uniform start
            b = (T_initial - env) * B.unit
        elif uniform_restart:               # textbook shortcut: forget the profile, keep only its mean
            b = (prev_env + prev.mean_weights @ b - env) * B.unit
        else:                               # NON-UNIFORM INITIAL CONDITION: hand the whole profile over
            b = prev.to(B) @ b + (prev_env - env) * B.unit
        times = np.asarray(times, float)
        T = env + (np.exp(-np.outer(times, B.rate)) * b) @ B.shapes_at(depths).T
        out.append((times, T))
        b = b * np.exp(-B.rate * duration)  # state at the end of the stage
        prev, prev_env = B, env
    return out


# ----------------------------------------------------------------------------
# 2. FINITE-VOLUME SOLUTION
# ----------------------------------------------------------------------------
def fv_stages(R, k, alpha, stages, T_initial, depths, n_cells=200):
    """Run the same list of stages with a finite-volume method.

    The roll is cut into n_cells rings. The rings are thin near the surface
    and thick near the centre (faces at r_i = R - R (1 - i/n)^2), because the
    fast changes happen in the outer few millimetres.

    For each ring:   (heat capacity) * dT/dt = heat in - heat out
        heat capacity of ring i        = (k / alpha) * (ring area)
        heat flow between two rings    = k * (face radius) / (distance between ring centres) * (T difference)
        heat flow at the surface       = R / ( 1/h + half-cell / k ) * (T_env - T_last)

    That is a set of n_cells ordinary equations, T' = A T + s. Within a stage
    A is constant, so it is solved exactly in time through the eigenvalues of
    A (no time step).
    """
    faces = R - R * np.linspace(1, 0, n_cells + 1) ** 2
    centres = (faces[1:] + faces[:-1]) / 2
    capacity = k / alpha * np.diff(faces * faces) / 2
    root_cap = np.sqrt(capacity)
    link = k * faces[1:-1] / np.diff(centres)
    half_cell = R - centres[-1]
    depths = np.atleast_1d(depths)
    cache, T, out = {}, np.full(n_cells, float(T_initial)), []
    for h, env, duration, times in stages:
        if h not in cache:
            surface_link = R / (1 / h + half_cell / k)
            diag = np.zeros(n_cells)
            diag[:-1] -= link
            diag[1:] -= link
            diag[-1] -= surface_link
            cache[h] = eigh_tridiagonal(diag / capacity, link / np.sqrt(capacity[:-1] * capacity[1:]))
        eigval, Q = cache[h]
        times = np.asarray(times, float)
        coef = Q.T @ (root_cap * (T - env))
        cells = env + ((np.exp(np.outer(times, eigval)) * coef) @ Q.T) / root_cap
        end = env + ((np.exp(duration * eigval) * coef) @ Q.T) / root_cap
        # Surface temperature from the flux balance in the last half cell.
        surface = (k / half_cell * cells[:, -1] + h * env) / (k / half_cell + h)
        vals = np.array([np.interp(R - depths, np.r_[0, centres, R], np.r_[cells[i, 0], cells[i], surface[i]])
                         for i in range(len(times))])
        out.append((times, vals))
        T = end
    return out


# ----------------------------------------------------------------------------
# 3. HELPERS THAT BUILD STAGE LISTS
# ----------------------------------------------------------------------------
def revolution_stages(n_rev, t_rev, t_contact, water_share, h_contact, h_water, h_air,
                      T_strip, T_amb, points=60):
    """Stage list for n_rev identical revolutions in the mill.
    Water covers water_share of the turn outside contact, starting where the
    surface leaves the strip. Returns (stages, start_times, labels)."""
    t_water = water_share * (t_rev - t_contact)
    t_air = t_rev - t_contact - t_water
    def grid(d):                      # more points early in the stage
        return d * np.linspace(0, 1, points) ** 2
    stages, starts, labels, t = [], [], [], 0.0
    for _ in range(n_rev):
        for name, h, env, d in [('contact', h_contact, T_strip, t_contact),
                                ('water', h_water, T_amb, t_water),
                                ('air', h_air, T_amb, t_air)]:
            if d > 1e-12:
                stages.append((h, env, d, grid(d)))
                starts.append(t)
                labels.append(name)
                t += d
    return stages, starts, labels


def stevens_stages(h_contact, h_water, h_air, contact=0.17, water_on=0.34, water_off=1.44,
                   period=4.6875, T_slab=1230.0, T_amb=20.0, heated_revs=6, t_end=30.0,
                   data_times=None, points=100):
    """Stage list for the Stevens record: six revolutions with the slab in the
    stand, then the roll keeps turning with no slab until t_end."""
    data_times = np.array([]) if data_times is None else np.asarray(data_times)
    water_on = max(water_on, contact)
    stages, starts, labels = [], [], []
    for c in range(heated_revs + 1):
        hot = c < heated_revs
        for name, lo, hi, h, env in [('contact' if hot else 'air', 0, contact, h_contact if hot else h_air, T_slab if hot else T_amb),
                                     ('air', contact, water_on, h_air, T_amb),
                                     ('water', water_on, water_off, h_water, T_amb),
                                     ('air', water_off, period, h_air, T_amb)]:
            a = c * period + lo
            b = min(c * period + hi, t_end)
            if b <= a:
                continue
            ev = np.unique(np.r_[0, data_times[(data_times >= a) & (data_times <= b)] - a,
                                 np.linspace(0, b - a, points), b - a])
            stages.append((h, env, b - a, ev))
            starts.append(a)
            labels.append(name)
    return stages, starts, labels


def join(curves, starts):
    """Glue the per-stage answers into one time line."""
    t = np.concatenate([s + c[0] for s, c in zip(starts, curves)])
    T = np.vstack([c[1] for c in curves])
    return t, T


# ----------------------------------------------------------------------------
# 4. A WHOLE MILL CAMPAIGN
# ----------------------------------------------------------------------------
class Campaign:
    """One roll through one campaign: every revolution of every coil, the
    waits between coils, removal, and the wait for the grinder.

    A campaign of 100 coils has roughly 10,000 revolutions, so three stages
    each. Two things keep that fast:

    (a) ONE-REVOLUTION MAP. Contact, water and air together turn the
        coefficients at the start of a revolution, b, into those at the end:
                b_next = M b + g
        M and g are the same for every revolution of a coil (same speed, same
        strip temperature), so they are built once per coil.

    (b) REPEATED SQUARING. Applying the map twice is again a map of the same
        form (M*M, M g + g). Doubling again and again reaches 2, 4, 8, ...
        revolutions, so 200 revolutions cost about 8 matrix products, not 200.
        Nothing is approximated; it is the same arithmetic in a shorter order.

    SECTORS. The roll surface is divided into n_sectors positions around the
    circumference. Each carries its own profile, because when a coil ends some
    positions have just left the strip and others have just been cooled. The
    reported numbers are averages over the sectors.
    """

    def __init__(self, R, k, alpha, h_contact, h_water, h_air_stand, h_between_coils, h_after_removal,
                 T_amb=30.0, expansion_coeff=1.25e-5, n_terms=256, n_terms_contact=2048):
        self.R, self.k, self.alpha, self.T_amb, self.cte, self.N = R, k, alpha, T_amb, expansion_coeff, n_terms
        self.heat = Basis(h_contact, R, k, alpha, n_terms_contact)   # contact needs more terms: 10 ms events
        self.water = Basis(h_water, R, k, alpha, n_terms)
        self.air = Basis(h_air_stand, R, k, alpha, n_terms)
        self.gap = Basis(h_between_coils, R, k, alpha, n_terms)
        self.after = Basis(h_after_removal, R, k, alpha, n_terms)
        # The state is always stored in the water shapes. These matrices go there and back.
        self.w2h, self.h2w = self.water.to(self.heat), self.heat.to(self.water)
        self.w2a, self.a2w = self.water.to(self.air), self.air.to(self.water)
        self.w2g, self.g2w = self.water.to(self.gap), self.gap.to(self.water)
        self.w2after = self.water.to(self.after)

    # --- one stage applied to many sectors at once (columns of b) ---
    def _stage(self, b, kind, dt, delta):
        if kind == 'contact':
            return self.h2w @ ((self.w2h @ b - delta * self.heat.unit[:, None]) * np.exp(-self.heat.rate[:, None] * dt)) \
                   + delta * self.water.unit[:, None]
        if kind == 'water':
            return b * np.exp(-self.water.rate[:, None] * dt)
        return self.a2w @ ((self.w2a @ b) * np.exp(-self.air.rate[:, None] * dt))

    # --- the map for one full stage, as (M, g) ---
    def _map(self, kind, dt, delta):
        if kind == 'contact':
            d = np.exp(-self.heat.rate * dt)
            return self.h2w @ (d[:, None] * self.w2h), delta * (self.water.unit - self.h2w @ (d * self.heat.unit))
        if kind == 'water':
            return np.diag(np.exp(-self.water.rate * dt)), np.zeros(self.N)
        return self.a2w @ (np.exp(-self.air.rate * dt)[:, None] * self.w2a), np.zeros(self.N)

    def _coil(self, B, phase, t_rev, t_contact, duration, delta, water_share):
        """Advance all sectors through one coil. phase = where each sector is
        in its revolution (0 = entering the strip)."""
        edges = [0, t_contact, t_contact + water_share * (t_rev - t_contact), t_rev]
        kinds = ['contact', 'water', 'air']

        def partial(b, start, length):          # part of a revolution, per sector
            for lo, hi, kind in zip(edges[:-1], edges[1:], kinds):
                dt = np.maximum(0, np.minimum(start + length, hi) - np.maximum(start, lo))
                m = dt > 1e-12
                if np.any(m):
                    b[:, m] = self._stage(b[:, m], kind, dt[m], delta)
            return b

        B = B.copy()
        first = np.where(phase > 1e-12, np.minimum(duration, (1 - phase) * t_rev), 0)
        B = partial(B, phase * t_rev, first)                 # finish the revolution in progress
        left = duration - first
        n_full = np.floor((left + 1e-10) / t_rev).astype(int)
        rest = np.maximum(0, left - n_full * t_rev)
        M, g = np.eye(self.N), np.zeros(self.N)              # one-revolution map
        for lo, hi, kind in zip(edges[:-1], edges[1:], kinds):
            if hi - lo > 1e-12:
                m, v = self._map(kind, hi - lo, delta)
                g = m @ g + v
                M = m @ M
        while np.any(n_full):                                # repeated squaring
            odd = n_full % 2 == 1
            B[:, odd] = M @ B[:, odd] + g[:, None]
            n_full //= 2
            if np.any(n_full):
                g = M @ g + g
                M = M @ M
        B = partial(B, np.zeros(len(phase)), rest)           # the unfinished last revolution
        return B, (phase + duration / t_rev) % 1

    def run(self, campaign, water_share=0.3, n_sectors=128, sprays_on_between_coils=False, post_points=80):
        """campaign: dict with lists t_rev, t_contact, duration, T_strip (one per coil),
        gaps (between coils), and numbers tail (s in the stand after the last coil)
        and delay (s from removal to the grinder)."""
        S = n_sectors
        B = np.zeros((self.N, S))
        phase = (np.arange(S) + .5) / S
        surf_w, mean_w = j0(self.water.lam), self.water.mean_weights
        clock, hist = 0.0, []
        n_coils = len(campaign['duration'])
        revolutions = 0.0
        for i in range(n_coils):
            tr, tc, dur, Ts = (campaign[q][i] for q in ('t_rev', 't_contact', 'duration', 'T_strip'))
            B, phase = self._coil(B, phase, tr, tc, dur, Ts - self.T_amb, water_share)
            clock += dur
            revolutions += dur / tr
            hist.append((clock, self.T_amb + float((mean_w @ B).mean()), self.T_amb + float((surf_w @ B).mean()), 'end of coil'))
            if i < len(campaign['gaps']):
                dt = campaign['gaps'][i]
                if sprays_on_between_coils:
                    saved = self.heat, self.w2h, self.h2w
                    self.heat, self.w2h, self.h2w = self.air, self.w2a, self.a2w     # no strip: contact arc sees air
                    B, phase = self._coil(B, phase, tr, tc, dt, 0.0, water_share)
                    self.heat, self.w2h, self.h2w = saved
                else:
                    B = self.g2w @ ((self.w2g @ B) * np.exp(-self.gap.rate * dt)[:, None])
                    phase = (phase + dt / tr) % 1
                clock += dt
                hist.append((clock, self.T_amb + float((mean_w @ B).mean()), self.T_amb + float((surf_w @ B).mean()), 'end of wait'))
        # after the last coil: tail in the stand, then the wait for the grinder
        a = self.w2after @ B
        surf_a, mean_a = j0(self.after.lam), self.after.mean_weights
        t_post = np.unique(np.r_[np.linspace(0, campaign['tail'], 10), campaign['tail'] + np.linspace(0, campaign['delay'], post_points)])
        post = []
        for t in t_post:
            at = a * np.exp(-self.after.rate * t)[:, None]
            post.append((clock + t, self.T_amb + float((mean_a @ at).mean()), self.T_amb + float((surf_a @ at).mean())))
        at_removal = a * np.exp(-self.after.rate * campaign['tail'])[:, None]
        at_grinder = a * np.exp(-self.after.rate * (campaign['tail'] + campaign['delay']))[:, None]
        surface_removal = self.T_amb + surf_a @ at_removal
        mean_rise = float((mean_a @ at_grinder).mean())
        return dict(
            expansion_mm=mean_rise * 2 * self.R * self.cte * 1000,        # dD = expansion coeff * D * (mean T - ambient)
            mean_at_grinder_C=self.T_amb + mean_rise,
            surface_at_removal_C=float(surface_removal.mean()),
            surface_at_removal_min_C=float(surface_removal.min()),
            surface_at_removal_max_C=float(surface_removal.max()),
            mean_at_removal_C=self.T_amb + float((mean_a @ at_removal).mean()),
            revolutions=revolutions, stages=3 * revolutions, n_coils=n_coils,
            time_removal_s=clock + campaign['tail'], time_grinder_s=clock + campaign['tail'] + campaign['delay'],
            history=hist, post=post)


# ----------------------------------------------------------------------------
# 5. SMALL FORMULAS USED AROUND THE MODEL
# ----------------------------------------------------------------------------
def diffusion_length(alpha, t):
    """How far a temperature change travels in time t: about sqrt(alpha t)."""
    return np.sqrt(alpha * t)

def biot(h, R, k):
    """Bi = h R / k. Surface resistance against internal resistance."""
    return h * R / k

def peclet(surface_speed, length, alpha):
    """Pe = V L / alpha. Large Pe: heat carried round by rotation swamps heat
    conducted along the circumference, so a radius-only model is enough."""
    return surface_speed * length / alpha

def expansion_mm(mean_T, T_ref, R, cte=1.25e-5):
    """Diameter growth of a free cylinder: cte * D * (mean T - T_ref)."""
    return cte * 2 * R * (mean_T - T_ref) * 1000
