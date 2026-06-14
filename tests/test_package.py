from __future__ import annotations


def test_package_import() -> None:
    import spec_decode

    assert spec_decode.__name__ == "spec_decode"
    assert spec_decode.__version__ == "0.1.0"

