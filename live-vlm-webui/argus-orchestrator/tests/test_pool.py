from argus.pool import AgentPool


def pool(registry, tmp_path, n=2):
    return AgentPool(registry, tmp_path, max_loaded=n, force_kind="mock")


def test_lazy_spawn_and_warm_reuse(registry, tmp_path):
    p = pool(registry, tmp_path)
    assert p.loaded() == []
    a = p.acquire("alpr-webcam", "c1")
    b = p.acquire("alpr-webcam", "c2")  # stateless -> shared instance
    assert a is b and p.spawn_count == 1


def test_stateful_models_are_per_camera(registry, tmp_path):
    p = pool(registry, tmp_path, 3)
    a = p.acquire("accident-detection", "c1")
    b = p.acquire("accident-detection", "c2")
    assert a is not b and p.spawn_count == 2


def test_lru_eviction_of_unpinned(registry, tmp_path):
    p = pool(registry, tmp_path)
    p.acquire("alpr-webcam", "c1")
    p.release("alpr-webcam", "c1")
    p.acquire("vandal-vision", "c1")
    p.release("vandal-vision", "c1")
    p.acquire("fire-and-smoke-detection", "c1")
    assert set(p.loaded()) == {"vandal-vision", "fire-and-smoke-detection"}  # alpr (oldest) evicted
    assert p.evict_count == 1


def test_pinned_agents_are_never_evicted_and_request_is_denied(registry, tmp_path):
    p = pool(registry, tmp_path)
    p.acquire("alpr-webcam", "c1")
    p.acquire("vandal-vision", "c1")
    assert p.acquire("fire-and-smoke-detection", "c1") is None
    assert set(p.loaded()) == {"alpr-webcam", "vandal-vision"}


def test_failed_load_is_backed_off(registry, tmp_path):
    p = AgentPool(registry, tmp_path, max_loaded=2, force_kind=None)  # real kind, weights missing
    assert p.acquire("realtime-weapon-detection", "c1") is None
    assert p.loaded() == []
    assert p.acquire("realtime-weapon-detection", "c1") is None  # short-circuited by backoff
    assert "realtime-weapon-detection" in p._failed_until


def test_idle_reaping(registry, tmp_path):
    p = AgentPool(registry, tmp_path, max_loaded=2, idle_ttl_s=0.0, force_kind="mock")
    p.acquire("alpr-webcam", "c1")
    p.release("alpr-webcam", "c1")
    assert p.reap_idle() == ["alpr-webcam"] and p.loaded() == []


def test_shutdown_unloads_everything(registry, tmp_path):
    p = pool(registry, tmp_path)
    a = p.acquire("alpr-webcam", "c1")
    p.shutdown()
    assert not a.loaded and p.loaded() == []
