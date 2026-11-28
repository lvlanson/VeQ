import veq


def test_rust_core_is_importable() -> None:
    assert veq.hello() == "Hello from veq-core!"
