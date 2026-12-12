from argus.orchestrator import merge_active


def test_new_picks_enter_immediately_in_router_order():
    m = {}
    assert merge_active([], m, ["a", "b"], drop_after=2, cap=3) == ["a", "b"]


def test_missing_model_lingers_then_drops():
    m = {}
    cur = merge_active([], m, ["a", "b"], 2, 3)
    cur = merge_active(cur, m, ["a"], 2, 3)
    assert cur == ["a", "b"]  # b missed once -> still active
    cur = merge_active(cur, m, ["a"], 2, 3)
    assert cur == ["a"] and "b" not in m  # missed twice -> dropped


def test_reappearing_model_resets_its_miss_counter():
    m = {}
    cur = merge_active([], m, ["a", "b"], 2, 3)
    cur = merge_active(cur, m, ["a"], 2, 3)
    cur = merge_active(cur, m, ["a", "b"], 2, 3)
    cur = merge_active(cur, m, ["a"], 2, 3)
    assert "b" in cur


def test_fresh_picks_outrank_lingering_when_cap_is_hit():
    m = {}
    cur = merge_active([], m, ["a", "b", "c"], 3, 3)
    cur = merge_active(cur, m, ["x", "y"], 3, 3)
    assert cur == ["x", "y", "a"]


def test_none_decision_clears_after_grace():
    m = {}
    cur = merge_active([], m, ["a"], 2, 3)
    cur = merge_active(cur, m, [], 2, 3)
    assert cur == ["a"]
    assert merge_active(cur, m, [], 2, 3) == []
