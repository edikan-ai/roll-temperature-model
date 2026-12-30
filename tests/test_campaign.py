"""Campaign check on SYNTHETIC data: the series and finite-volume solutions
must give the same answer. This tests the two methods against each other. It
is not a comparison with any measured or published campaign result."""
import pytest
import check


@pytest.fixture(scope='module')
def result():
    return check.campaign_agreement()


def test_expansion_agrees(result):
    assert abs(result[2]['expansion_mm']) < check.TOL_EXPANSION_MM


def test_mean_temperature_at_grinder_agrees(result):
    assert abs(result[2]['mean_at_grinder_C']) < check.TOL_TEMPERATURE_K


def test_mean_temperature_at_removal_agrees(result):
    assert abs(result[2]['mean_at_removal_C']) < check.TOL_TEMPERATURE_K


def test_roll_is_warmer_than_ambient_and_cools_before_grinding(result):
    series = result[0]
    assert check.T_AMB < series['mean_at_grinder_C'] < series['mean_at_removal_C']
