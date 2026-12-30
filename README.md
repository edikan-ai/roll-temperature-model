# Roll temperature model

A heat transfer model of a work roll in a hot strip mill, with a small Streamlit page that runs it and explains it. Author: Edikan Udofia.

The model answers one question. A work roll is measured at the grinder while it is still warm from the mill, and a warm roll is larger than a cool one. To turn the grinder reading into wear, the thermal expansion of the roll at the moment of measurement has to be known, and for that the mean temperature of the whole roll has to be calculated from what the roll went through.

The associated paper is in preparation. This repository holds the code only.

## The data here is synthetic

**The campaign and wear data in this repository are synthetic and are for demonstration only.** The model was developed with production data from an industrial partner. That data is proprietary and is not included. In its place, `make_synthetic_data.py` writes made-up files with the same layout so that the app and the tests run:

| File | What it is |
|---|---|
| `data/synthetic_campaign.json` | one made-up campaign of 60 coils: time per revolution, contact time, strip temperature, waits |
| `data/synthetic_wear_campaigns.csv` | 50 made-up campaigns for the wear page |
| `data/synthetic_wear_coils.npz` | the made-up coils of those campaigns |

Results computed from these files are not results for any real mill. The wear in the synthetic wear file is generated from Archard's law plus noise, and its thermal expansion column is a made-up function, not an output of the temperature model.

Two things are not synthetic. `data/stevens_points.csv` holds thermocouple readings digitized from a published figure (Stevens, Ivens and Harper, 1971). The three heat transfer coefficients stored under `fitted_h` in the campaign file were fitted to that published record.

## The physics

The roll is a solid cylinder of radius R. Temperature depends on the radius r and on time t only:

    dT/dt = alpha * (1/r) d/dr ( r dT/dr )              heat conduction
    -k dT/dr = h * (T_surface - T_env)      at r = R    convection at the surface

In every revolution a point on the surface meets three surroundings one after another: the hot strip, the cooling water and air. Each is a stage with its own heat transfer coefficient h and its own surrounding temperature. Within one stage the equation has an exact solution, and each stage starts from the temperature profile the previous one left. The diameter growth follows from the mean temperature of the roll: dD = (expansion coefficient) * D * (mean T - ambient).

The code solves a stage in two independent ways:

- **Series solution.** A sum of Bessel-function shapes, each decaying at its own rate. The profile is handed from one stage to the next exactly, and many revolutions are combined by repeated squaring, so a whole campaign runs in seconds.
- **Finite volume.** The roll is cut into rings and a heat balance is written for each. It shares nothing with the series except the physics, so it serves as a check.

## Files

| File | What it is |
|---|---|
| `roll_model.py` | the temperature model: series, finite volume, whole campaign |
| `wear_model.py` | the wear model (Oike form) and its grid search |
| `app.py` | the Streamlit page |
| `check.py` | the checks, as a script |
| `tests/` | the same checks as pytest tests |
| `make_synthetic_data.py` | writes the synthetic data files |
| `Stevens_Brief.md` | notes on the Stevens experiment and on what the model assumes about it |
| `start.command` | macOS: double-click to start the app |

## Install

Tested with Python 3.11.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run the app

    python3 -m streamlit run app.py

It opens in the browser at http://localhost:8501. Each run is appended to `runs_log.csv`, a local file that git ignores.

## Run the checks

    python3 -m pytest

or, to see the numbers printed:

    python3 check.py

There are two kinds of check.

**Stevens.** The model is run for the 30 second record of Stevens, Ivens and Harper and compared with their thermocouple readings at the surface and at three depths. With the fitted coefficients, the mean error (model minus measurement) is +3.1 K at the surface, -7.9 K at 3.6 mm, -1.0 K at 6.9 mm and +9.9 K at 19 mm. The tests confirm that both methods reproduce these values. A small mean error at the surface hides large misses of both signs, because the surface temperature jumps by several hundred kelvin within a fraction of a second. `Stevens_Brief.md` lists what the paper states and what the model has to assume, including the roll radius and the contact time.

**Campaign.** The series and the finite-volume solutions are run on the synthetic campaign for one surface position, and must agree within 0.05 K in mean roll temperature and 0.0005 mm in diameter expansion. This shows that the two methods solve the same equations the same way. It is not a comparison with a measured campaign.

## Reference

Stevens, Ivens and Harper, "Increasing work-roll life by improved roll-cooling practice", Journal of the Iron and Steel Institute, January 1971, pp. 1 to 11.

## License

MIT. See `LICENSE`.
