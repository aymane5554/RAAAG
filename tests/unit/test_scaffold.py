from importlib import import_module


def test_package_is_importable() -> None:
    assert import_module("raaag").__package__ == "raaag"
