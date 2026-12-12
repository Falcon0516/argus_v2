import json

from argus.router import parse_decision


def test_clean_json(registry):
    d = parse_decision(
        '{"description": "Junction.", "model_name": ["Smart-Traffic-Violation-Detection", "alpr-webcam"]}',
        registry,
    )
    assert d.ok and d.models == ("Smart-Traffic-Violation-Detection", "alpr-webcam")


def test_code_fences_and_chatter(registry):
    raw = 'Sure!\n```json\n{"description": "x", "model_name": ["accident-detection"]}\n```\nDone.'
    assert parse_decision(raw, registry).models == ("accident-detection",)


def test_none_means_nothing_relevant(registry):
    d = parse_decision('{"description": "dark", "model_name": ["none"]}', registry)
    assert d.ok and d.is_none


def test_invented_names_are_dropped_but_valid_ones_survive(registry):
    d = parse_decision(
        '{"description": "x", "model_name": ["gun-finder-9000", "realtime-weapon-detection"]}',
        registry,
    )
    assert d.models == ("realtime-weapon-detection",) and d.invalid == ("gun-finder-9000",)


def test_only_invented_names_is_an_error_not_none(registry):
    d = parse_decision('{"description": "x", "model_name": ["nope"]}', registry)
    assert not d.ok and not d.is_none


def test_case_and_separator_slips_are_forgiven(registry):
    d = parse_decision(
        '{"description": "x", "model_name": ["ALPR_webcam", "crowd-density-estimator"]}', registry
    )
    assert d.models == ("alpr-webcam", "Crowd_Density_Estimator")


def test_cap_dedupe_and_order(registry):
    names = [
        "alpr-webcam",
        "alpr-webcam",
        "accident-detection",
        "fire-and-smoke-detection",
        "vandal-vision",
    ]
    d = parse_decision(
        json.dumps({"description": "x", "model_name": names}), registry, max_models=3
    )
    assert d.models == ("alpr-webcam", "accident-detection", "fire-and-smoke-detection")


def test_string_instead_of_list(registry):
    assert parse_decision(
        '{"description": "x", "model_name": "vandal-vision"}', registry
    ).models == ("vandal-vision",)


def test_garbage_does_not_raise(registry):
    for raw in [
        "",
        "I cannot help with that",
        "{not json",
        '{"description": "x"}',
        '{"model_name": 5}',
        "[]",
    ]:
        assert not parse_decision(raw, registry).ok


def test_braces_inside_description(registry):
    raw = '{"description": "sign says {STOP}", "model_name": ["alpr-webcam"]}'
    assert parse_decision(raw, registry).models == ("alpr-webcam",)
