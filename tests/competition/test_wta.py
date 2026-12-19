"""Testing WinnerTakesAll."""

from veq.competitions.wta import WinnerTakesAll


def test_wta_inference() -> None:
    """Testing WTA returns itself"""
    competition = WinnerTakesAll()

    assert isinstance(competition.inference_rule(), WinnerTakesAll)
