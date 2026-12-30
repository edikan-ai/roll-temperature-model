"""The synthetic data files load and have the shape the code expects."""
import numpy as np
import check
import wear_model as wm


def test_campaign_lists_have_one_entry_per_coil():
    c = check.load_campaign()
    n = len(c['duration'])
    assert len(c['t_rev']) == len(c['t_contact']) == len(c['T_strip']) == n
    assert len(c['gaps']) == n - 1
    assert 'synthetic' in c['name'].lower()


def test_wear_data_loads_and_fits():
    coils, camp = wm.load()
    assert set(coils['cid']) == set(camp.cid)
    total = wm.oike_sum(coils, len(camp), 1.0, 1.0)
    wear = (camp.measured_loss_mm + camp.expansion_mm).values
    a, c0, r2, sd = wm.line_fit(total, wear)
    assert np.isfinite([a, c0, r2, sd]).all() and 0 <= r2 <= 1
