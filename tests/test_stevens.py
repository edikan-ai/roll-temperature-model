"""Stevens checks: the model against the published thermocouple record."""
import pytest
import check

# How far each case may sit from the recorded mean errors (K). The recorded
# values are from the finite-volume method. The series needs many terms at the
# surface during contact, so it is given more room there.
CASES = [('fv', 200, 0.1), ('fv', 800, 0.1), ('series', 2000, 0.2), ('series', 600, 0.6)]


@pytest.mark.parametrize('method, n, tolerance', CASES)
def test_mean_error_matches_recorded(method, n, tolerance):
    bias = check.stevens_bias(method, n)
    for got, recorded in zip(bias, check.STEVENS_RECORDED):
        assert abs(got - recorded) <= tolerance


def test_series_and_finite_volume_agree_below_the_surface():
    fv, series = check.stevens_bias('fv', 800), check.stevens_bias('series', 2000)
    for a, b in zip(fv[1:], series[1:]):
        assert abs(a - b) < 0.05
