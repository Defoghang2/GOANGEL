import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.join(HERE, "..")]

import config
import footballdata

NEW = {24: "Greece", 29: "CAF", 30: "AFCON", 31: "Friendly", 39: "FA Cup", 40: "Carabao", 41: "Copa del Rey",
       42: "Coppa Italia", 43: "DFB", 44: "Coupe de France", 64: "Nations", 83: "Conference",
       104: "A-League", 115: "Women", 120: "Women's Champions"}


def test_new_leagues_are_tracked_with_valid_groups_and_tiers():
    assert len(config.TOP_30_LEAGUES) == 45
    assert config._COMPETITION_DEFINITION_ERRORS == []
    for lid in NEW:
        code = str(lid)
        assert lid in config.TOP_30_LEAGUES
        assert code in config.COMPETITIONS
        assert config.COMPETITIONS_TIER_INDEX[code] in (1, 2, 3)
        assert config.CODE_TO_GROUP[code] != "OTHER", lid


def test_groups_cover_every_league_once():
    codes = [c for group in config.COMPETITION_GROUPS.values() for c in group]
    assert len(codes) == len(set(codes)) == 45
    assert set(config.COMPETITION_GROUP_ORDER) >= set(config.COMPETITION_GROUPS)


def test_greek_league_gets_bookmaker_odds_and_cups_are_flagged_unavailable():
    assert footballdata.MMZ_CODES["24"] == "G1"
    assert all(str(lid) in footballdata.UNAVAILABLE for lid in NEW if lid != 24)
    assert not set(footballdata.MMZ_CODES) & set(footballdata.UNAVAILABLE)
