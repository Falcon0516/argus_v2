from argus.prompts import build_system_prompt


def test_registry_has_18_models(registry):
    assert len(registry.names()) == 18


def test_prompt_lists_every_model_exactly(registry):
    p = build_system_prompt(registry, 3)
    for s in registry.specs():
        assert f"- {s.name}: {s.router_hint}" in p
    assert "Select at most 3 models" in p
    assert '"model_name": ["none"]' in p  # rule 4 example survived .format() escaping
