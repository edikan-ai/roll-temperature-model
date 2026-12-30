"""One-page demo of the roll temperature model.
Start it with:   python3 -m streamlit run app.py      (from this folder)
The campaign and wear data it loads are SYNTHETIC (see README.md).
Each run is appended to runs_log.csv, a local file that is not tracked by git."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')   # without this the campaign takes 40 s instead of 2 s
os.environ.setdefault('OMP_NUM_THREADS', '4')
import json, time, csv, datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st
import roll_model as rm
import wear_model as wm
try:                                   # Streamlit loads numpy before this file runs, so set the thread count here too
    from threadpoolctl import threadpool_limits
    threadpool_limits(4)
except Exception:
    pass

P = Path(__file__).resolve().parent
# SYNTHETIC DATA, FOR DEMONSTRATION ONLY. synthetic_campaign.json is made up by make_synthetic_data.py.
# The real campaign behind the associated paper is proprietary and is not in this repository.
# The one exception is 'fitted_h': three coefficients fitted to the published Stevens record.
REF = json.loads((P / 'data/synthetic_campaign.json').read_text())
MED = {q: float(np.median(REF[q])) for q in ('t_rev', 't_contact', 'duration', 'T_strip', 'gaps')}
H0 = REF['fitted_h']
PTS = np.loadtxt(P / 'data/stevens_points.csv', delimiter=',', skiprows=1)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
st.set_page_config(page_title='Roll temperature model', layout='wide')


def log(part, settings, results):
    row = dict(time=datetime.datetime.now().isoformat(timespec='seconds'), part=part,
               settings=json.dumps(settings), results=json.dumps(results))
    f = P / 'runs_log.csv'
    new = not f.exists()
    with open(f, 'a', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)


@st.cache_resource
def basis_cache():
    return {}


def solve(method, R, k, alpha, stages, T0, depths, n_terms, n_cells):
    if method == 'Series':
        return rm.series_stages(R, k, alpha, stages, T0, depths, n_terms, basis_cache())
    return rm.fv_stages(R, k, alpha, stages, T0, depths, n_cells)


st.title('Roll temperature model')
st.caption('What the solver does, why it is needed, and what every input and output means. '
           'Reference values are the defaults everywhere. Changing a number reruns that part. '
           'Campaign and wear data are synthetic, for demonstration only.')

tab_how, tab_rev, tab_stv, tab_mill, tab_wear, tab_brief = st.tabs(
    ['1. How it works', '2. One revolution', '3. Stevens test', '4. Mill campaign', '5. Wear and measurement',
     'Stevens: what he did'])

# =============================================================================
with tab_how:
    st.header('Why a solver is needed at all')
    st.markdown(r"""
The grinder measures the roll diameter while the roll is still warm. A warm roll is bigger, so the
measured wear is too small by the amount the roll has expanded. To correct for it we need one number
per campaign: **the average temperature of the whole roll at the moment it is measured.**

Nobody measures that. It has to be calculated from what the roll went through: thousands of
revolutions, each with a few milliseconds against strip at about 900 C, then water, then air; waits
between coils; then one to two hours cooling on the way to the grinder.

For **one** of those events, with a fixed surrounding, the heat conduction equation has an exact
formula. There is no single formula for the whole sequence, because the surroundings keep switching
and each event starts from the uneven temperature the last one left behind. **The solver is the
bookkeeping that applies the one-event formula again and again, tens of thousands of times for one
campaign, and passes the temperature profile from each event to the next.**

That is all it is. It does not learn anything and has no statistics in it.
""")

    st.header('The physics, in four lines')
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('**Heat conduction inside the roll**')
        st.latex(r'\frac{\partial T}{\partial t}=\alpha\,\frac{1}{r}\frac{\partial}{\partial r}\!\left(r\frac{\partial T}{\partial r}\right)')
        st.markdown('**Convection at the surface**')
        st.latex(r'-k\,\frac{\partial T}{\partial r}\Big|_{r=R}=h\,\big(T_{\rm surface}-T_{\rm env}\big)')
    with c2:
        st.markdown('**Start**')
        st.latex(r'T(r,0)=T_{\rm ambient}\ \ \text{for the first event; afterwards the profile left by the previous event}')
        st.markdown('**What we want out**')
        st.latex(r'\Delta D=\beta\,D\,\big(\bar T-T_{\rm ambient}\big)')
    st.markdown(r"""
Temperature depends on radius $r$ and time $t$ only. That is the one-dimensional assumption. It holds
because the surface moves far faster than heat can conduct sideways (Peclet number in the thousands),
and because the strip is wide compared with the depth heat reaches.
""")

    st.header('Every input, and what it says about the model')
    st.markdown(r"""
| Symbol | Name | Default | What it does | Where it comes from |
|---|---|---|---|---|
| $R$ | roll radius | @R@ m (synthetic campaign) | sets the size; expansion is proportional to diameter | roll record (synthetic here) |
| $k$ | conductivity | 32 W/m K | how easily heat moves inward. Lower $k$: hotter surface, less heat stored per contact | assumed |
| $\alpha$ | diffusivity | 8.92e-6 m²/s | how fast a temperature change travels: depth reached in time $t$ is about $\sqrt{\alpha t}$ | goes with $k$, density and specific heat |
| $h_{\rm contact}$ | strip to roll | 14,785 W/m² K | heat into the roll during contact | fitted to Stevens |
| $h_{\rm water}$ | sprays | 13,572 | heat out under the water | fitted to Stevens |
| $h_{\rm air}$ (in stand) | rest of the revolution | 1,018 | heat out for the part of the turn with no direct spray. Too large for still air: it stands for wet surface and splash | fitted to Stevens |
| water share | part of the turn under water | 0.30 | how the non-contact time is split between water and air | assumed |
| $h$ between coils | waiting, no strip | 20 | cooling while the stand is empty | assumed |
| $h$ after removal | on the way to the grinder | 8 | cooling in still air | assumed |
| $T_{\rm strip}$ | strip temperature | about @TS@ C, per coil | what drives the heating | per-coil record (synthetic here) |
| $T_{\rm ambient}$ | water, air and starting temperature | 30 C | everything is measured as a rise above this | assumed |
| $t_{\rm rev}$ | time per revolution | about @TR@ s, per coil | how often the surface is heated | roll speed, per coil |
| $t_{\rm contact}$ | time against the strip | about @TC@ ms, per coil | how long the heating lasts each turn | arc of contact divided by surface speed |
| coil duration, waits | | @DU@ s, @GA@ s (medians, synthetic campaign) | how many revolutions, how long to cool | coil time stamps |
| time to grinder | | @DE@ h (synthetic campaign) | how much of the heat has left before measuring | removal and grind time stamps |
| $\beta$ | thermal expansion | 1.25e-5 per K | turns mean temperature into diameter growth | Stevens Appendix 1 lists 12.5e-6 for roll iron |
""".replace('@R@', f"{REF['R']:.3f}").replace('@TS@', f"{MED['T_strip']:.0f}").replace('@TR@', f"{MED['t_rev']:.2f}")
                .replace('@TC@', f"{MED['t_contact']*1000:.0f}").replace('@DU@', f"{MED['duration']:.0f}")
                .replace('@GA@', f"{MED['gaps']:.0f}").replace('@DE@', f"{REF['delay']/3600:.1f}"))

    st.header('How one event is solved: the series')
    st.markdown(r"""
Write $\theta = T - T_{\rm env}$. For a fixed $h$ the exact solution is a sum of fixed shapes, each
fading at its own speed:
""")
    st.latex(r'\theta(r,t)=\sum_{n=1}^{N} b_n\,J_0\!\left(\lambda_n\frac{r}{R}\right)e^{-\alpha\lambda_n^2 t/R^2},'
             r'\qquad \lambda_n J_1(\lambda_n)=\mathrm{Bi}\,J_0(\lambda_n),\quad \mathrm{Bi}=\frac{hR}{k}')
    st.markdown(r"""
- $J_0$ is the Bessel function: for a cylinder it plays the part a cosine plays for a flat plate.
- The $\lambda_n$ are picked so each shape obeys the surface condition. A different $h$ gives a different set of $\lambda_n$.
- The $b_n$ are the **coefficients**. They are the state of the roll. A few hundred numbers hold the whole temperature profile.
- Wiggly shapes (large $n$) fade in microseconds; smooth shapes (small $n$) take hours. That is why the surface forgets a contact within one turn while the mean temperature builds up over the whole campaign.

Try it: the shapes and their fading times for any $h$.
""")
    cc = st.columns(4)
    hh = cc[0].number_input('h (W/m² K)', 1.0, 200000.0, float(round(H0[1])), key='how_h')
    kk = cc[1].number_input('k (W/m K)', 5.0, 80.0, 32.0, key='how_k')
    RR = cc[2].number_input('R (m)', 0.1, 0.6, round(REF['R'], 2), key='how_R')
    nshow = cc[3].slider('shapes to draw', 2, 8, 4)
    B = rm.Basis(hh, RR, kk, 8.92e-6 * kk / 32, 400)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), layout='constrained')
    r = np.linspace(0, 1, 400)
    for n in range(nshow):
        ax[0].plot(r, rm.j0(B.lam[n] * r), label=f'n = {n+1}, fades in {1/B.rate[n]:,.0f} s' if 1/B.rate[n] > 1 else f'n = {n+1}, fades in {1/B.rate[n]:.2g} s')
    ax[0].set(xlabel='Radius, r / R', ylabel='Shape, J0'); ax[0].legend(fontsize=8); ax[0].axhline(0, color='k', lw=.5)
    ax[1].loglog(np.arange(1, 401), 1 / B.rate)
    ax[1].set(xlabel='Term number, n', ylabel='Fading time (s)'); ax[1].grid(alpha=.3, which='both')
    st.pyplot(fig); plt.close(fig)
    st.caption(f'Biot number h R / k = {rm.biot(hh, RR, kk):,.1f}. Large Biot: the surface is pulled almost to the surrounding temperature. '
               f'The slowest shape fades in {1/B.rate[0]/3600:.1f} h; term 400 in {1/B.rate[-1]*1000:.2f} ms.')

    st.header('Boundary conditions and the non-uniform initial condition')
    st.markdown(r"""
Where each one lives in the code.

**Boundary conditions.** There are two, and both are built into the shapes themselves:

| Where | Condition | How the solver satisfies it |
|---|---|---|
| Centre, $r=0$ | symmetry: $\partial T/\partial r = 0$ | $J_0$ is flat at the centre, so every shape obeys it. The other Bessel function, $Y_0$, is infinite there and is left out |
| Surface, $r=R$ | convection: $-k\,\partial T/\partial r = h\,(T-T_{\rm env})$ | put one shape into this equation and it becomes $\lambda_n J_1(\lambda_n)=\mathrm{Bi}\,J_0(\lambda_n)$. Only the $\lambda_n$ that solve it are used |

In the code this is the root-finding line in `Basis.__init__`. A different $h$ (contact, water, air) means a different boundary condition, so a different set of $\lambda_n$ and a different `Basis`. There are five in a campaign: contact, water, air in the stand, between coils, after removal.

**Initial condition.** Each stage needs the temperature profile it starts from, $\theta(r,0)=f(r)$. The coefficients follow from it:
""")
    st.latex(r'b_n=\frac{1}{N_n}\int_0^R r\,f(r)\,J_0\!\left(\lambda_n\frac{r}{R}\right)dr,\qquad N_n=\frac{R^2}{2}\left[J_0^2(\lambda_n)+J_1^2(\lambda_n)\right]')
    st.markdown(r"""
- **Textbook case: $f$ is uniform.** The integral has a closed form, $b_n = \theta_0\,\dfrac{2\,\mathrm{Bi}}{(\lambda_n^2+\mathrm{Bi}^2)\,J_0(\lambda_n)}$. In the code this is `Basis.unit`. It is used once, for the very first stage of a campaign.
- **Every other stage: $f$ is whatever the previous stage left.** That profile is itself a sum of the previous stage's shapes, $f(r)=\sum_m b^{\rm old}_m J_0(\mu_m r/R)$, plus the change in surroundings. Putting it into the integral gives a product of two Bessel functions with different $\lambda$, which also has a closed form:
""")
    st.latex(r'\int_0^R r\,J_0\!\left(\mu_m\frac{r}{R}\right)J_0\!\left(\lambda_n\frac{r}{R}\right)dr=R^2\,\frac{\mu_m J_1(\mu_m)J_0(\lambda_n)-\lambda_n J_0(\mu_m)J_1(\lambda_n)}{\mu_m^2-\lambda_n^2}')
    st.markdown(r"""
So the new coefficients are a matrix times the old ones: $b^{\rm new}=C\,b^{\rm old}+(T^{\rm old}_{\rm env}-T^{\rm new}_{\rm env})\,u$. In the code $C$ is `Basis.to` and the line marked `NON-UNIFORM INITIAL CONDITION` in `series_stages` applies it. No numerical integration is done anywhere; the integral is exact.

**Why it matters.** After a contact the outer third of a millimetre is hot and everything below is cold. If the next stage started from a uniform temperature, that heat would be spread through the whole roll at once and the surface history would be lost. Tab 2 has a switch, "restart every stage from a uniform temperature", that shows this shortcut next to the correct result.

**Finite volume** needs none of this: the ring temperatures simply carry over from one stage to the next, and the boundary condition is the heat-flow term on the outermost ring. That is why it makes an independent check.
""")

    st.header('How events are chained')
    st.markdown(r"""
**1. Hand-over.** When the surroundings switch (say contact to water), the profile is still the same
physical temperature, but it must be rewritten in the shapes that belong to the new $h$. That is a
matrix multiplication: $b^{\rm new} = C\,b^{\rm old} + (T_{\rm env}^{\rm old}-T_{\rm env}^{\rm new})\,u$.
This step is the reason every event starts from a **non-uniform** temperature, which textbook
solutions do not cover.

**2. One-revolution map.** Contact, water and air together turn the coefficients at the start of a
revolution into those at the end: $b_{\rm next} = M\,b + g$. Within one coil the speed and strip
temperature are fixed, so $M$ and $g$ are built once per coil.

**3. Repeated squaring.** Two revolutions are again a map of the same form, $(M^2,\ Mg+g)$. Doubling
gives 2, 4, 8, 16, ... revolutions, so a coil of 200 revolutions costs about eight matrix products.
Nothing is approximated. It is why a whole campaign runs in seconds.

**4. Sectors.** The surface is split into 128 positions around the roll. Each has its own profile,
because when a coil ends some positions have just left the strip and others have just been cooled.
Results are averaged over them.

**5. Read the answer.** The mean temperature is a weighted sum of the coefficients,
$\bar\theta=\sum_n b_n\,2J_1(\lambda_n)/\lambda_n$, and the surface temperature is $\sum_n b_n J_0(\lambda_n)$.
""")

    st.header('The second method: finite volume')
    st.markdown(r"""
Cut the roll into rings (thin near the surface, thick near the centre) and write for each ring:
*heat stored = heat in − heat out*. That gives one ordinary equation per ring, solved with a standard
routine. It shares nothing with the series except the physics, so when both give the same
temperature, the series code is **verified**.

| | Series | Finite volume |
|---|---|---|
| What is approximated | number of terms $N$ | number of rings |
| Best at | long times, whole campaigns (repeated squaring) | the first instants of a contact |
| Weak at | the first millisecond after a switch (needs thousands of terms) | 1,000 revolutions: 87 s against 1.5 s |
| Used here for | whole campaigns | the Stevens fit, and as the independent check |

Note: the default h values were fitted with the finite-volume code. Part 3 lets you run it either way and see they agree.
""")

    st.header('Which piece of code does what')
    st.markdown("""
| In `roll_model.py` | Job |
|---|---|
| `Basis` | the shapes, fading rates and hand-over matrix for one value of h |
| `series_stages` | the series solution for any list of stages |
| `fv_stages` | the finite-volume solution for the same list of stages |
| `Campaign` | one whole campaign: one-revolution map, repeated squaring, sectors, waits between coils, removal, grinder |
| `data/synthetic_campaign.json` | a made-up campaign: per-coil speed, contact time, strip temperature, waits |

`check.py` checks the model two ways: against the Stevens record (mean errors +3.1, −7.9, −1.0, +9.9 K), and series against finite volume on the synthetic campaign.
""")

    st.header('Verification, calibration, validation')
    st.markdown("""
- **Verification**: is the equation solved correctly? Series against finite volume (Part 2 and 3, "Both").
- **Calibration**: choosing the three h values so the model matches the Stevens record (Part 3).
- **Validation**: does the model, with those values fixed, match something it was not fitted to? Not included here: the campaign data in this repository is synthetic.
""")

# =============================================================================
with tab_rev:
    st.header('One point on the surface through a few revolutions')
    st.markdown('Mill conditions. Defaults are the median coil of the synthetic campaign. '
                'The roll starts at a uniform temperature, so this is the very start of a campaign.')
    a, b, c, d = st.columns(4)
    R = a.number_input('Roll radius R (m)', 0.1, 0.6, round(REF['R'], 4), format='%.4f')
    k = a.number_input('Conductivity k (W/m K)', 5.0, 80.0, 32.0)
    tie = a.checkbox('Diffusivity follows k', True, key='rev_tie')
    alpha = 8.92e-6 * k / 32 if tie else a.number_input('Diffusivity (m²/s)', 1e-6, 3e-5, 8.92e-6, format='%.3e')
    t_rev = b.number_input('Time per revolution (s)', 0.2, 5.0, round(MED['t_rev'], 3), format='%.3f')
    t_con = b.number_input('Contact time (ms)', 1.0, 400.0, round(MED['t_contact'] * 1000, 1)) / 1000
    share = b.slider('Share of the turn under water', 0.05, 1.0, 0.30)
    T_strip = b.number_input('Strip temperature (C)', 300.0, 1300.0, round(MED['T_strip'], 0))
    hc = c.number_input('h contact (W/m² K)', 100.0, 200000.0, float(round(H0[0])))
    hw = c.number_input('h water', 10.0, 200000.0, float(round(H0[1])))
    ha = c.number_input('h air in the stand', 1.0, 20000.0, float(round(H0[2])))
    T_amb = c.number_input('Water, air and start temperature (C)', 0.0, 80.0, 30.0)
    n_rev = d.slider('Revolutions', 1, 10, 3)
    method = d.radio('Method', ['Series', 'Finite volume', 'Both'], horizontal=True, key='rev_m')
    n_terms = d.select_slider('Series terms', [200, 500, 1000, 2000, 4000], 2000)
    n_cells = d.select_slider('Finite-volume rings', [50, 100, 200, 400, 800], 400)
    show_wrong = d.checkbox('Also show: restart every stage from a uniform temperature (wrong)', False)

    prof_depth = np.linspace(0, 5e-3, 80)
    depths = np.r_[0, 0.5e-3, 2e-3, prof_depth]
    stages, starts, labels = rm.revolution_stages(n_rev, t_rev, t_con, share, hc, hw, ha, T_strip, T_amb)
    methods = ['Series', 'Finite volume'] if method == 'Both' else [method]
    res = {}
    for m in methods:
        t0 = time.perf_counter()
        cur = solve(m, R, k, alpha, stages, T_amb, depths, n_terms, n_cells)
        res[m] = (rm.join(cur, starts), cur, time.perf_counter() - t0)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), layout='constrained', width_ratios=[1.6, 1])
    for s, lab, stg in zip(starts, labels, stages):
        ax[0].axvspan(s, s + stg[2], color={'contact': '#f4b6b6', 'water': '#bcdcf5', 'air': '#f1f1f1'}[lab], lw=0)
    for m, ls in zip(methods, ['-', '--']):
        (tt, Y), cur, _ = res[m]
        for j, (nm, col) in enumerate([('Surface', 'k'), ('0.5 mm', '#c0392b'), ('2 mm', '#1864a6')]):
            ax[0].plot(tt, Y[:, j], ls, color=col, lw=1.3, label=f'{nm} ({m})' if len(methods) > 1 else nm)
    if show_wrong:
        tw_, Yw_ = rm.join(rm.series_stages(R, k, alpha, stages, T_amb, depths, n_terms, basis_cache(), uniform_restart=True), starts)
        ax[0].plot(tw_, Yw_[:, 0], '-.', color='#8e44ad', lw=1.3, label='Surface, uniform restart (wrong)')
        ax[0].plot(tw_, Yw_[:, 2], '-.', color='#d39be8', lw=1.3, label='2 mm, uniform restart (wrong)')
    ax[0].set(xlabel='Time, t (s)', ylabel='Temperature, T (C)'); ax[0].legend(fontsize=8); ax[0].minorticks_on()
    (tt, Y), cur, _ = res[methods[0]]
    last = len(stages) - 3 if len(stages) >= 3 else 0
    for i, (ls, name) in zip(range(last, len(stages)), [('-', 'end of contact'), ('--', 'end of water'), (':', 'end of revolution')]):
        ax[1].plot(prof_depth * 1000, cur[i][1][-1, 3:], ls, color='k', label=f'{name}')
    ax[1].set(xlabel='Depth beneath roll surface (mm)', ylabel='Temperature, T (C)', yscale='log'); ax[1].legend(fontsize=8); ax[1].minorticks_on()
    st.pyplot(fig); plt.close(fig)
    st.caption('Left: red band contact, blue band water, grey band air. Right: temperature through the outer 5 mm at three moments of the last revolution shown (log scale). '
               'The surface is already cold while the metal a millimetre down is still warm: each stage starts from a profile that is not uniform.')

    peak = Y[:, 0].max()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Peak surface temperature', f'{peak:.0f} C')
    m2.metric('Depth heated during contact', f'{rm.diffusion_length(alpha, t_con)*1000:.2f} mm', help='sqrt(alpha x contact time)')
    m3.metric('Depth reached in one revolution', f'{rm.diffusion_length(alpha, t_rev)*1000:.1f} mm', help='sqrt(alpha x time per revolution)')
    V = 2 * np.pi * R / t_rev
    m4.metric('Peclet number (contact arc)', f'{rm.peclet(V, V*t_con, alpha):,.0f}', help='surface speed x contact length / diffusivity. Thousands: sideways conduction is negligible.')
    if show_wrong:
        st.warning(f'With the uniform restart the surface peaks at {Yw_[:, 0].max():.0f} C on every revolution and falls straight back to the mean; '
                   f'the correct peak is {peak:.0f} C and the surface stays warm between contacts because the layer underneath is still hot. '
                   f'At 2 mm the shortcut gives {Yw_[-1, 2]:.1f} C at the end, the correct value is {Y[-1, 2]:.1f} C. '
                   'The shortcut keeps the total heat right but puts it in the wrong place, so the surface, which is where the heat enters and leaves, sees the wrong temperature.')
    if method == 'Both':
        ts, Ys = res['Series'][0]; tf, Yf = res['Finite volume'][0]
        diff = np.abs(Ys[:, :3] - Yf[:, :3])
        st.info(f"Verification: largest difference between the two methods {diff.max():.2f} K at the surface samples, "
                f"{diff[:, 1:].max():.3f} K at 0.5 and 2 mm. Series {res['Series'][2]*1000:.0f} ms, finite volume {res['Finite volume'][2]*1000:.0f} ms. "
                'The largest difference sits in the first instants after a switch, where the series needs the most terms.')
    st.markdown("""
**What to try, and what it shows**
- Halve k (diffusivity follows): the peak rises, because heat cannot get away from the surface as fast.
- Raise h water: the surface minimum drops, the 2 mm line barely moves. Sprays work on the skin.
- Set revolutions to 10: the 2 mm line climbs every turn. That slow climb is what becomes the roll's mean temperature.
- Method "Both" with 200 terms: the series is visibly wrong right after contact. Raise the terms and it closes.
""")

# =============================================================================
with tab_stv:
    st.header('The Stevens 30-second record: calibration')
    st.markdown('Circles are Stevens\'s thermocouple readings (digitized from his Fig. 4). Lines are the model. '
                'The three default h values were chosen to match this record. See the tab "Stevens: what he did" for the experiment itself.')
    a, b, c, d = st.columns(4)
    s_hc = a.number_input('h contact (W/m² K)', 100.0, 200000.0, float(round(H0[0])), key='s1')
    s_hw = a.number_input('h water', 10.0, 200000.0, float(round(H0[1])), key='s2')
    s_ha = a.number_input('h air', 1.0, 50000.0, float(round(H0[2])), key='s3')
    s_k = b.number_input('Conductivity k (W/m K)', 5.0, 80.0, 31.09, key='s4', help='Stevens Appendix 2 lists 0.0743 cal/cm/C/s = 31.1')
    s_tie = b.checkbox('Diffusivity follows k', False, key='s5', help='When on, changing k changes the diffusivity in the same proportion')
    s_alpha = 9.04e-6 * s_k / 31.08712 if s_tie else b.number_input('Diffusivity (m²/s)', 1e-6, 3e-5, 9.04e-6, format='%.3e', key='s6')
    s_R = b.number_input('Roll radius (m), assumed', 0.1, 0.6, 0.25, key='s7')
    s_con = c.number_input('Contact time (s)', 0.02, 0.6, 0.17, key='s8', help='Not stated by Stevens for this record. His Table II lists 0.398 s as typical for this stand.')
    s_on = c.number_input('Water starts (s into the turn)', 0.0, 4.0, 0.34, key='s9')
    s_off = c.number_input('Water stops (s into the turn)', 0.2, 4.6, 1.44, key='s10')
    s_slab = c.number_input('Slab temperature (C)', 800.0, 1300.0, 1230.0, key='s11')
    s_d19 = d.number_input('Depth of the 19 mm thermocouple (mm)', 10.0, 35.0, 19.05, key='s12')
    s_method = d.radio('Method', ['Finite volume', 'Series', 'Both'], horizontal=True, key='s13')
    s_terms = d.select_slider('Series terms', [300, 600, 1000, 2000, 3000], 2000, key='s14')
    s_cells = d.select_slider('Finite-volume rings', [100, 200, 400, 800], 200, key='s15')

    t, y, di, turn = PTS[:, 0], PTS[:, 1], PTS[:, 2].astype(int), PTS[:, 3].astype(int)
    dep = np.array([0, .14 * .0254, .27 * .0254, s_d19 / 1000])
    names = ['Surface', '3.6 mm (0.14 in)', '6.9 mm (0.27 in)', '19 mm (0.75 in)']
    stages, starts, labels = rm.stevens_stages(s_hc, s_hw, s_ha, s_con, s_on, s_off, T_slab=s_slab, data_times=t)
    methods = ['Finite volume', 'Series'] if s_method == 'Both' else [s_method]
    res = {}
    for m in methods:
        t0 = time.perf_counter()
        res[m] = (*rm.join(solve(m, s_R, s_k, s_alpha, stages, 20.0, dep, s_terms, s_cells), starts), time.perf_counter() - t0)
    ref_st, ref_starts, _ = rm.stevens_stages(H0[0], H0[1], H0[2], data_times=t)
    rt, rY = rm.join(rm.fv_stages(.25, 31.08712, 9.04e-6, ref_st, 20., np.array([0, .14 * .0254, .27 * .0254, .01905]), 200), ref_starts)

    fig, axs = plt.subplots(2, 2, figsize=(13, 6.5), layout='constrained')
    rows = []
    for j, ax in enumerate(axs.flat):
        mk = di == j
        ax.plot(rt, rY[:, j], color='#27865b', lw=1, ls=':', label='Fitted values')
        for m, (ls, col) in zip(methods, [('-', '#c0392b'), ('--', '#1864a6')]):
            tt, Y, _ = res[m]
            ax.plot(tt, Y[:, j], ls, color=col, lw=1.4, label=f'This run ({m})')
        ax.scatter(t[mk], y[mk], facecolors='none', edgecolors='k', s=16, zorder=3, label='Stevens, measured')
        tt, Y, _ = res[methods[0]]
        e = np.interp(t[mk], tt, Y[:, j]) - y[mk]
        rows.append((names[j], int(mk.sum()), e.mean(), np.abs(e).mean(), np.abs(e).max(), (e ** 2).sum()))
        ax.set(title=names[j], xlim=(0, 30), xlabel='Time, t (s)', ylabel='Temperature, T (C)'); ax.minorticks_on()
        if j == 0:
            ax.legend(fontsize=8, ncol=2)
    st.pyplot(fig); plt.close(fig)

    st.markdown('**Goodness of fit** (model minus measurement, first method shown)')
    st.table({'Trace': [r[0] for r in rows], 'Points': [r[1] for r in rows],
              'Mean error (K)': [f'{r[2]:+.1f}' for r in rows], 'Average miss (K)': [f'{r[3]:.1f}' for r in rows],
              'Largest miss (K)': [f'{r[4]:.0f}' for r in rows], 'Sum of squares (K²)': [f'{r[5]:,.0f}' for r in rows]})
    st.caption('Mean error can be small while the average miss is large (surface: the misses have both signs). '
               'With the fitted values the mean errors are +3.1, -7.9, -1.0, +9.9 K.')
    if s_method == 'Both':
        d_ = np.abs(res['Series'][1] - np.array([np.interp(res['Series'][0], res['Finite volume'][0], res['Finite volume'][1][:, j]) for j in range(4)]).T)
        st.info(f"Verification: series and finite volume differ by at most {d_[:, 1:].max():.2f} K at the three depths and {d_[:, 0].max():.1f} K at the surface "
                f"(the surface difference is in the first instants of contact; more terms close it). "
                f"Series {res['Series'][2]:.2f} s, finite volume {res['Finite volume'][2]:.2f} s.")
    log('stevens', dict(h=[s_hc, s_hw, s_ha], k=s_k, alpha=s_alpha, R=s_R, contact=s_con, on=s_on, off=s_off, slab=s_slab, depth19=s_d19, method=s_method),
        {r[0]: dict(mean=round(float(r[2]), 2), avg_miss=round(float(r[3]), 2)) for r in rows})
    st.markdown("""
**What to try, and what it shows**
- **k = 15 with "diffusivity follows k" on**: the 19 mm trace comes into line. Now turn the tick off (k = 15, diffusivity unchanged) and see how much of the gain was the diffusivity, not k.
- **19 mm depth to 25 mm**: the same trace also comes into line without touching k. The data cannot tell a low diffusivity from a deeper thermocouple.
- **Contact time to 0.25 s**: more heat per revolution; h contact must come down to compensate. The contact time and h contact cannot be separated by this record.
- **h air to 20**: the surface between sprays runs hotter than measured. That is why the fitted "air" value is 1,000, not 20: the roll face was wet.
""")

# =============================================================================
with tab_mill:
    st.header('One mill campaign: expansion at the grinder')
    st.markdown(f"Synthetic campaign: {len(REF['duration'])} coils, removal, then {REF['delay']/3600:.2f} h to the grinder. "
                'The campaign is made up for demonstration; the results below are not results for any real mill.')
    a, b, c, d = st.columns(4)
    mk_ = a.number_input('Conductivity k (W/m K)', 5.0, 80.0, 32.0, key='m1')
    m_tie = a.checkbox('Diffusivity follows k', True, key='m2')
    m_alpha = 8.92e-6 * mk_ / 32 if m_tie else a.number_input('Diffusivity (m²/s)', 1e-6, 3e-5, 8.92e-6, format='%.3e', key='m3')
    m_cte = a.number_input('Thermal expansion (1e-6 per K)', 5.0, 20.0, 12.5, key='m4') * 1e-6
    m_amb = a.number_input('Ambient temperature (C)', 0.0, 60.0, 30.0, key='m5')
    m_hc = b.number_input('h contact (W/m² K)', 100.0, 200000.0, float(round(H0[0], 1)), key='m6')
    m_hw = b.number_input('h water', 10.0, 200000.0, float(round(H0[1], 1)), key='m7')
    m_ha = b.number_input('h air in the stand (during rolling)', 1.0, 20000.0, float(round(H0[2], 1)), key='m8')
    m_share = b.slider('Share of the turn under water', 0.05, 1.0, 0.30, key='m9')
    m_gap = c.number_input('h between coils', 1.0, 20000.0, 20.0, key='m10')
    m_after = c.number_input('h after removal', 1.0, 200.0, 8.0, key='m11')
    m_spray = c.checkbox('Sprays stay on between coils', False, key='m12')
    m_n = d.slider('Coils rolled (cut the campaign short)', 5, len(REF['duration']), len(REF['duration']), key='m13')
    m_delay = d.number_input('Time from removal to grinder (h)', 0.0, 24.0, round(REF['delay'] / 3600, 2), key='m14')
    m_res = d.radio('Resolution', ['Quick (128 terms, 32 sectors)', 'Full (256 terms, 128 sectors)'], index=1, key='m15')

    @st.cache_data(show_spinner='Running the campaign...')
    def run_campaign(k, alpha, cte, amb, hc, hw, ha, share, gap, after, spray, n, delay_h, quick):
        camp = {q: REF[q][:n] for q in ('t_rev', 't_contact', 'duration', 'T_strip')}
        camp.update(gaps=REF['gaps'][:n - 1], tail=REF['tail'], delay=delay_h * 3600)
        N, Nh, S = (128, 1024, 32) if quick else (256, 2048, 128)
        t0 = time.perf_counter()
        r = rm.Campaign(REF['R'], k, alpha, hc, hw, ha, gap, after, amb, cte, N, Nh).run(camp, share, S, spray)
        r['seconds'] = time.perf_counter() - t0
        return r

    r = run_campaign(mk_, m_alpha, m_cte, m_amb, m_hc, m_hw, m_ha, m_share, m_gap, m_after, m_spray, m_n, m_delay, m_res.startswith('Quick'))
    q1, q2, q3, q4 = st.columns(4)
    q1.metric('Expansion at the grinder', f"{r['expansion_mm']:.3f} mm")
    q2.metric('Surface at removal', f"{r['surface_at_removal_C']:.1f} C")
    q3.metric('Mean temperature at the grinder', f"{r['mean_at_grinder_C']:.1f} C")
    q4.metric('Revolutions / solution stages', f"{r['revolutions']:,.0f} / {r['stages']:,.0f}", f"{r['seconds']:.1f} s to run", delta_color='off')

    hist = np.array([(x[0], x[1], x[2]) for x in r['history']]); post = np.array(r['post'])
    coil_end = np.array([x[3] == 'end of coil' for x in r['history']])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), layout='constrained')
    ax[0].plot(np.r_[0, hist[:, 0], post[:, 0]] / 3600, np.r_[m_amb, hist[:, 1], post[:, 1]], 'k-', lw=1.4, label='Whole-roll mean')
    ax[0].plot(hist[coil_end, 0] / 3600, hist[coil_end, 2], '.', color='#c0392b', ms=4, label='Surface at the end of each coil')
    ax[0].plot(hist[~coil_end, 0] / 3600, hist[~coil_end, 2], '.', color='#1864a6', ms=4, label='Surface at the end of each wait')
    ax[0].plot(post[:, 0] / 3600, post[:, 2], '--', color='gray', lw=1.2, label='Surface after the last coil')
    for x, lab in [(r['time_removal_s'], 'roll removal'), (r['time_grinder_s'], 'grinder')]:
        ax[0].axvline(x / 3600, color='k', ls=':', lw=.8); ax[0].text(x / 3600, ax[0].get_ylim()[1], ' ' + lab, rotation=90, va='top', fontsize=8)
    ax[0].set(xlabel='Time since first contact (h)', ylabel='Temperature, T (C)'); ax[0].legend(fontsize=8, loc='lower center'); ax[0].minorticks_on()
    ax[1].plot((post[:, 0] - r['time_removal_s']) / 3600, (post[:, 1] - m_amb) * 2 * REF['R'] * m_cte * 1000, 'k-')
    ax[1].set(xlabel='Time since roll removal (h)', ylabel='Diameter expansion (mm)', xlim=(0, None), ylim=(0, None)); ax[1].minorticks_on(); ax[1].grid(alpha=.3)
    st.pyplot(fig); plt.close(fig)
    st.caption('Left: the mean climbs coil by coil; the surface (averaged round the roll) swings between coil ends and waits. '
               'Right: how the expansion falls while the roll waits for the grinder. The value at the right-hand end is the correction.')
    st.markdown(f"Surface at removal ranges from {r['surface_at_removal_min_C']:.1f} to {r['surface_at_removal_max_C']:.1f} C round the roll. "
                f"Mean temperature at removal {r['mean_at_removal_C']:.1f} C.")
    log('campaign', dict(k=mk_, alpha=m_alpha, cte=m_cte, amb=m_amb, h=[m_hc, m_hw, m_ha], share=m_share, h_between=m_gap, h_after=m_after,
                         sprays_between=m_spray, coils=m_n, delay_h=m_delay, resolution=m_res),
        dict(expansion_mm=round(r['expansion_mm'], 4), surface_removal_C=round(r['surface_at_removal_C'], 2), mean_grinder_C=round(r['mean_at_grinder_C'], 2)))
    st.markdown("""
**What to try, and what it shows**
- **Coils rolled, fewer**: a short campaign leaves a cooler roll and a smaller correction.
- **h after removal 8 to 10** and **h between coils 20 to 100**: see how much the expansion moves.
- **k = 20**: the surface runs hotter but less heat gets in per contact.
- **Time to grinder 0.5 h against 3 h**: the correction depends strongly on how long the roll waited.
- **Sprays stay on between coils**: the lower bound on the expansion.
""")

# =============================================================================
with tab_wear:
    coils, camp = wm.load()           # SYNTHETIC wear data, for demonstration only (see wear_model.load)
    nC = len(camp)
    st.header('From the grinder reading to wear')
    st.markdown(r"""
The grinder gives two diameters per campaign: after the previous grinding (roll cool) and before this grinding (roll still warm).

**measured loss = diameter after previous grinding − diameter before this grinding**

**wear = measured loss + thermal expansion at the time of measurement**

The expansion comes from the temperature model (tab 4), run for every campaign.
""")
    st.warning('The campaigns and coils on this tab are synthetic. The wear was generated from Archard\'s law '
               '(β = γ = 1) plus noise, and the expansion column is a made-up function, not an output of the temperature model. '
               'The tab shows how the method works; its numbers say nothing about a real mill.')
    a_, b_ = st.columns([1, 2.2])
    stands = a_.multiselect('Stands', ['F3', 'F4', 'F5'], ['F3', 'F4', 'F5'])
    lo, hi = a_.slider('Keep campaigns with measured loss between (mm)', -4.0, 1.5, (-0.10, 1.00), 0.05,
                       help='The widest setting keeps everything. Large negative or very large losses are measurement or record errors.')
    use_corr = a_.radio('Quantity to model', ['Wear (measured loss + expansion)', 'Measured loss only'])
    sel = (camp.stand.isin(stands) & (camp.measured_loss_mm > lo) & (camp.measured_loss_mm < hi) & (camp.coils_used > 0)).values
    meas = camp.measured_loss_mm.values
    expn = camp.expansion_mm.values
    wear = meas + expn
    y = wear if use_corr.startswith('Wear') else meas
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), layout='constrained')
    bins = np.linspace(-0.3, 1.2, 61)
    ax[0].hist(meas[sel], bins, histtype='step', color='k', ls='--', label='Measured loss')
    ax[0].hist(wear[sel], bins, histtype='step', color='#c0392b', label='Wear (after correction)')
    ax[0].axvline(0, color='gray', lw=.6); ax[0].set(xlabel='Diameter change (mm)', ylabel='Number of campaigns'); ax[0].legend(fontsize=8); ax[0].minorticks_on()
    ax[1].scatter(camp.delay_h[sel], expn[sel], s=3, color='k', alpha=.3)
    ax[1].set(xlabel='Time from removal to grinder (h)', ylabel='Thermal expansion (mm)', xlim=(0, 8), ylim=(0, None)); ax[1].minorticks_on()
    b_.pyplot(fig); plt.close(fig)
    q = st.columns(5)
    q[0].metric('Campaigns kept', f'{sel.sum():,} of {nC:,}')
    q[1].metric('Median measured loss', f'{np.median(meas[sel]):.3f} mm')
    q[2].metric('Median expansion', f'{np.median(expn[sel]):.3f} mm')
    q[3].metric('Median wear', f'{np.median(wear[sel]):.3f} mm')
    q[4].metric('Negative values', f'{(meas[sel] < 0).sum()} → {(wear[sel] < 0).sum()}', help='A negative loss means the roll measured larger after rolling than before. Wear cannot be negative; expansion explains most of these.')
    st.caption('A separate quantity, not shown here: the grinder then removes further material (grinding stock). '
               'Diameter differences taken from one post-grind reading to the next include it; the measured loss above does not.')

    st.header('The wear model')
    st.latex(r'W = c_0 + a\sum_{c\,\in\,\text{campaign}} P_c^{\,\beta}\;G_c^{\,\gamma}\;N_c ,\qquad '
             r'P_c=\frac{F}{w\,\ell},\quad \ell=\sqrt{R\,\Delta h},\quad G_c=\frac{\Delta h}{h_{\rm in}}\,\ell,\quad N_c=\frac{L}{\pi D}')
    st.markdown(r"""
| Term | Plain meaning | From the coil record | Typical value (synthetic) |
|---|---|---|---|
| $P$ | mean pressure between roll and strip (MPa) | force, strip width, thickness in and out, roll diameter | """ + f"{np.median(coils['P']):.0f}" + r""" |
| $\ell$ | length of the contact arc (mm) | roll radius and thickness reduction | |
| $G$ | fractional reduction × contact length (mm): a measure of how far the strip slides on the roll per contact | thickness in and out | """ + f"{np.median(coils['G']):.1f}" + r""" |
| $N$ | roll revolutions for the coil = number of contacts each surface point makes | strip length, roll diameter | """ + f"{np.median(coils['N']):.0f}" + r""" |
| $\beta$, $\gamma$ | how strongly wear responds to pressure and to sliding. $\beta=\gamma=1$ is Archard's law | chosen by grid search | |
| $a$, $c_0$ | scale and intercept | straight-line fit | |
""")
    c1, c2, c3 = st.columns([1, 1, 2])
    beta = c1.slider('β (pressure exponent)', -1.0, 2.0, 1.0, 0.02)
    gamma = c1.slider('γ (sliding exponent)', -1.0, 2.0, 1.0, 0.02)
    icpt = c1.checkbox('Allow an intercept c0', True)
    S = wm.oike_sum(coils, nC, beta, gamma)
    a, c0, r2, sd = wm.line_fit(S[sel], y[sel], icpt)
    c2.metric('R²', f'{r2:.3f}', help='Share of the campaign-to-campaign variation the model explains')
    c2.metric('Scale a', f'{a:.3g}')
    c2.metric('Intercept c0', f'{c0:.3f} mm')
    c2.metric('Typical miss', f'{sd:.3f} mm', help='Standard deviation of (data − model)')
    fig, ax = plt.subplots(figsize=(6, 3.6), layout='constrained')
    pred = c0 + a * S[sel]
    ax.scatter(pred, y[sel], s=3, color='k', alpha=.25)
    lim = [min(0, y[sel].min()), np.percentile(y[sel], 99.8)]
    ax.plot(lim, lim, 'r--', lw=1)
    ax.set(xlabel='Model (mm)', ylabel=('Wear' if use_corr.startswith('Wear') else 'Measured loss') + ' (mm)', ylim=lim); ax.minorticks_on()
    c3.pyplot(fig); plt.close(fig)

    st.subheader('Grid search and comparison with simpler ideas')

    @st.cache_data(show_spinner='Searching the grid...')
    def grid(sel_key, corr, icpt_):
        betas = np.round(np.arange(-1.0, 2.01, 0.1), 2); gammas = np.round(np.arange(-1.0, 2.01, 0.1), 2)
        R2, b, g = wm.grid_search(coils, y, sel, betas, gammas, icpt_)
        return betas, gammas, R2, b, g

    betas, gammas, R2, bb, gb = grid((tuple(stands), lo, hi), use_corr, icpt)
    g1, g2 = st.columns([1.3, 1])
    fig, ax = plt.subplots(figsize=(5.5, 3.8), layout='constrained')
    im = ax.pcolormesh(gammas, betas, R2, shading='nearest', cmap='viridis')
    ax.plot(gb, bb, 'r*', ms=12, label=f'best: β = {bb:g}, γ = {gb:g}')
    ax.plot(gamma, beta, 'wo', mec='k', label='your sliders')
    ax.plot(1, 1, 'ws', mec='k', label='Archard (1, 1)')
    ax.set(xlabel='γ (sliding exponent)', ylabel='β (pressure exponent)'); ax.legend(fontsize=7, loc='lower right'); fig.colorbar(im, label='R²')
    g1.pyplot(fig); plt.close(fig)
    rows = [('Oike, best on grid', f'β = {bb:g}, γ = {gb:g}', R2.max()), ('Oike, your sliders', f'β = {beta:g}, γ = {gamma:g}', r2),
            ('Archard', 'β = γ = 1', wm.line_fit(wm.oike_sum(coils, nC, 1, 1)[sel], y[sel], icpt)[2])]
    for nm, x in wm.simple_predictors(coils, nC).items():
        rows.append((nm, '', wm.line_fit(x[sel], y[sel], icpt)[2]))
    g2.table({'Wear proportional to': [r[0] for r in rows], 'Setting': [r[1] for r in rows], 'R²': [f'{r[2]:.3f}' for r in rows]})
    log('wear', dict(stands=stands, lo=lo, hi=hi, target=use_corr, beta=beta, gamma=gamma, intercept=icpt),
        dict(n=int(sel.sum()), R2=round(r2, 4), best_beta=bb, best_gamma=gb, best_R2=round(float(R2.max()), 4)))
    st.markdown("""
**What to keep in mind**
- **The data is synthetic.** It was generated with β = γ = 1, so the grid search should land near (1, 1). How close it gets with 50 campaigns shows how weakly this kind of data pins the exponents down.
- **The correction raises R², but part of that is built in.** Expansion grows with the number of coils, and so does every predictor here. Adding it to the measured loss must raise the correlation. Compare "Measured loss only" with "Wear" and look at how much "Number of coils" alone improves: that part is not evidence for the wear model.
- **Filtering changes the answer.** Change the loss range and R² moves. State the filter with every R².
""")

# =============================================================================
with tab_brief:
    st.markdown((P / 'Stevens_Brief.md').read_text())
