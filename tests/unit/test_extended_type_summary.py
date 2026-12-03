"""Short type summaries shown on output boxes."""

from flowco.dataflow.extended_type import (
    ExtendedType,
    FloatType,
    OptionalType,
    ext_type_to_summary,
)


def test_optional_summary(monkeypatch):
    warnings = []
    monkeypatch.setattr("flowco.dataflow.extended_type.warn", warnings.append)
    t = ExtendedType(
        the_type=OptionalType(
            wrapped_type=FloatType(description="a value"), description="maybe a value"
        ),
        description="d",
    )
    assert ext_type_to_summary(t) == "Optional[float]"
    assert warnings == []
