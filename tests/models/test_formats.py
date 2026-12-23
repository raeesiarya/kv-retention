from kv_retention.models.formats import FORMATS


def test_formats_have_names():
    """Write the names of the formats in lower case."""
    assert all(name == name.lower() for name in FORMATS)
