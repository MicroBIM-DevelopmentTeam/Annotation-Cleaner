import pytest

from scripts.release import release_metadata


def test_explicit_version_and_commit_body():
    notes = "Improved grid placement, reduced pipe crossings and execute much faster"
    message = f"[release] v2.0.0\n\n{notes}\n"
    assert release_metadata(message, ["v1.0.1"]) == ("v2.0.0", notes)


def test_unversioned_marker_increments_highest_stable_patch():
    tags = ["v1.0.1", "v2.0.9", "v2.0.10", "v3.0.0-beta", "old"]
    assert release_metadata("Update bundle [release]", tags) == ("v2.0.11", "")
    assert release_metadata("[release]", []) == ("v1.0.1", "")


def test_marker_in_body_is_removed_and_markdown_preserved():
    message = "Update bundle\n\n[RELEASE] v2.0.1\n\n- Faster\n- Fixed spacing"
    assert release_metadata(message, []) == ("v2.0.1", "- Faster\n- Fixed spacing")


@pytest.mark.parametrize(
    "message", ["No release", "[release] v2.0", "[release] v2.0.0"]
)
def test_missing_marker_invalid_version_or_duplicate_tag_fails(message):
    with pytest.raises(ValueError):
        release_metadata(message, ["v2.0.0"])
