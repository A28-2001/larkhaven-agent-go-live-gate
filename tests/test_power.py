"""The power table in PREREG.md comes from gate.power. These checks keep it honest."""

import pytest

from gate import power


def test_the_published_run_is_read_as_its_354_of_456_database_passes():
    c = power.correlation(power.published_trials())
    assert (c["successes"], c["conversations"]) == (354, 456)
    assert 0 < c["rho"] < 1 and 0.5 < c["agreement"] < 1


def test_a_higher_floor_needs_a_higher_observed_score():
    shares = [power.needed_share(a, 8) for a in power.FLOORS]
    assert shares == sorted(shares) and shares[0] > power.FLOORS[0]


def test_the_table_value_for_a_gpt41_class_agent_at_a_60_percent_floor():
    c = power.correlation(power.published_trials())
    assert power.chance_of_passing(c["p"], c["rho"], 0.60, 2) == pytest.approx(0.797, abs=0.002)
