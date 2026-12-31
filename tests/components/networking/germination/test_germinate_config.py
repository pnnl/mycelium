"""Test contract: ProjectConfig.germinate returns Germinate's settings with defaults and rejects every malformed value.

How: write a real project.yaml per case, construct ProjectConfig from it, and read the germinate property.
Out of scope: worker scheduling, activation and delivery.
"""

from __future__ import annotations

import pytest
import yaml

from opal.project_config import ProjectConfig

pytestmark = pytest.mark.gate


def _config(tmp_path, document: dict) -> ProjectConfig:
    (tmp_path / "project.yaml").write_text(yaml.safe_dump(document))
    return ProjectConfig(str(tmp_path))


def test_absent_section_preserves_disabled_defaults(tmp_path):
    """Absent and empty sections disable Germinate and retain the historical seven-day configuration value."""
    assert _config(tmp_path, {}).germinate == {"enabled": False, "second_look_days": 7}
    assert _config(tmp_path, {"germinate": None}).germinate == {"enabled": False, "second_look_days": 7}


def test_enabled_with_pollinate_enabled_returns_the_stated_values(tmp_path):
    """Germinate enabled beside an enabled Pollinate block loads, and an explicit second_look_days is kept."""
    config = _config(tmp_path, {"pollinate": {"enabled": True},
                                "germinate": {"enabled": True, "second_look_days": 3}})

    assert config.germinate == {"enabled": True, "second_look_days": 3}


@pytest.mark.parametrize("section, message", [
    (["enabled"], "germinate must be a mapping"),
    (False, "germinate must be a mapping"),
    (0, "germinate must be a mapping"),
    ("", "germinate must be a mapping"),
    ([], "germinate must be a mapping"),
    ({"enabled": False, "cadence": "daily"}, "Unknown germinate setting"),
    ({"enabled": "yes"}, "germinate.enabled must be true or false"),
    ({"enabled": 1}, "germinate.enabled must be true or false"),
    ({"second_look_days": 0}, "second_look_days must be a positive integer"),
    ({"second_look_days": -2}, "second_look_days must be a positive integer"),
    ({"second_look_days": 2.5}, "second_look_days must be a positive integer"),
    ({"second_look_days": "7"}, "second_look_days must be a positive integer"),
    ({"second_look_days": True}, "second_look_days must be a positive integer"),
])
def test_each_invalid_value_raises(tmp_path, section, message):
    """Each parametrized germinate section is malformed in one way: not a mapping (including false, zero, an empty
    string and an empty list, which must not pass for an absent section), an unknown key, an enabled flag that is
    not a boolean, or a second_look_days that is not a positive integer. Reading the property raises a ValueError
    naming that fault, even with Pollinate enabled."""
    config = _config(tmp_path, {"pollinate": {"enabled": True}, "germinate": section})

    with pytest.raises(ValueError, match=message):
        config.germinate


@pytest.mark.parametrize("pollinate", [None, {}, {"enabled": False}, {"enabled": "true"}, ["enabled"], "on", True])
def test_enabled_without_pollinate_enabled_raises(tmp_path, pollinate):
    """Germinate enabled while the workspace's own pollinate block is absent, empty, disabled, set to something
    other than exactly true, or not a mapping at all (a list, a string or a boolean such as a bare `pollinate: true`)
    raises this ValueError, because Germinate would have nothing to read. A different exception would not do: the
    worker reads germinate through getattr with a default, which turns an AttributeError into a silently disabled
    Germinate."""
    document = {"germinate": {"enabled": True}}
    if pollinate is not None:
        document["pollinate"] = pollinate
    config = _config(tmp_path, document)

    with pytest.raises(ValueError, match="germinate.enabled requires pollinate.enabled"):
        config.germinate
