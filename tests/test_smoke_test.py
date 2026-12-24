"""scripts/smoke_test.py must not pass an answer that misses the fact."""
from scripts import smoke_test


def test_the_random_tag_is_not_mistaken_for_the_answer():
    name = "smoke-a31b00c2"

    assert not smoke_test.gives_the_temperature(f"I do not know the {name} loop.", name)
    assert not smoke_test.gives_the_temperature("No data for A31B00C2.", name)
    assert smoke_test.gives_the_temperature(f"The {name} loop holds 31 degrees Celsius.", name)
