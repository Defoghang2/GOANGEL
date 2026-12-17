import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.join(HERE, "..")]

import config
import footballdata

NEW = {24: "Greece", 29: "CAF", 31: "Friendly", 39: "FA Cup", 40: "Carabao", 41: "Copa del Rey",
       44: "Coupe de France", 64: "Nations", 83: "Conference"}
REMOVED = (30, 42, 43, 104, 115, 120)


def test_new_leagues_are_tracked_with_valid_groups_and_tiers():
    assert len(config.TOP_30_LEAGUES) == 39
    assert config._COMPETITION_DEFINITION_ERRORS == []
    for lid in NEW:
        code = str(lid)
        assert lid in config.TOP_30_LEAGUES
        assert code in config.COMPETITIONS
        assert config.COMPETITIONS_TIER_INDEX[code] in (1, 2, 3)
        assert config.CODE_TO_GROUP[code] != "OTHER", lid


def test_groups_cover_every_league_once():
    codes = [c for group in config.COMPETITION_GROUPS.values() for c in group]
    assert len(codes) == len(set(codes)) == 39
    assert set(config.COMPETITION_GROUP_ORDER) >= set(config.COMPETITION_GROUPS)


def test_greek_league_gets_bookmaker_odds_and_cups_are_flagged_unavailable():
    assert footballdata.MMZ_CODES["24"] == "G1"
    assert all(str(lid) in footballdata.UNAVAILABLE for lid in NEW if lid != 24)
    assert not set(footballdata.MMZ_CODES) & set(footballdata.UNAVAILABLE)


def test_removed_competitions_are_gone_everywhere():
    for lid in REMOVED:
        assert lid not in config.TOP_30_LEAGUES
        assert str(lid) not in config.COMPETITIONS
        assert str(lid) not in config.CODE_TO_GROUP
