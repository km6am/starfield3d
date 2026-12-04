import pytest

requests = pytest.importorskip("requests")


def test_fetch_user_agent_is_set_and_restored():
    from starfield3d.dust import _user_agent
    before = requests.utils.default_user_agent()
    with _user_agent():
        ua = requests.Session().headers["User-Agent"]
        assert ua.startswith("starfield3d/") and not ua.startswith("python-requests")
    assert requests.utils.default_user_agent() == before
