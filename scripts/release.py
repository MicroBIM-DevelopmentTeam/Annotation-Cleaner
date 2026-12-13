"""Publish the committed Windows bundle from a marked GitHub push."""

import os
import re
import subprocess


MARKER = re.compile(r"\[release\](?:[ \t]+(v?[0-9]\S*))?", re.IGNORECASE)
VERSION = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def release_metadata(message, tags):
    """Read an explicit version or increment the highest stable tag's patch."""
    marker = MARKER.search(message)
    if not marker:
        raise ValueError("Missing [release] in the pushed commit")

    if marker[1]:
        version = "v" + marker[1].lower().removeprefix("v")
        if not VERSION.fullmatch(version):
            raise ValueError(f"Invalid version {marker[1]!r}. Use [release] vX.Y.Z")
    else:
        versions = (
            tuple(map(int, match.groups()))
            for tag in tags
            if (match := VERSION.fullmatch(tag))
        )
        major, minor, patch = max(versions, default=(1, 0, 0))
        version = f"v{major}.{minor}.{patch + 1}"

    if version in tags:
        raise ValueError(f"Tag {version} already exists. Choose a new version.")

    # The first line is the commit subject. Keep the body, including Markdown.
    body = MARKER.sub("", message, count=1).partition("\n")[2]
    return version, body.strip()


def main():
    sha = os.environ["GITHUB_SHA"]
    message = subprocess.check_output(
        ["git", "show", "-s", "--format=%B", sha], encoding="utf-8"
    )
    tags = subprocess.check_output(
        ["git", "tag", "--list", "v*"], encoding="utf-8"
    ).splitlines()
    version, notes = release_metadata(message, tags)
    asset = f"AnnotationCleaner-{version}-windows-x64.zip"
    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            f"--output={asset}",
            sha,
            "--",
            "Annotation_cleaner/",
        ],
        check=True,
    )
    subprocess.run(
        [
            "gh",
            "release",
            "create",
            version,
            asset,
            "--repo",
            os.environ["GITHUB_REPOSITORY"],
            "--target",
            sha,
            "--title",
            f"AnnotationCleaner {version}",
            f"--notes={notes}" if notes else "--generate-notes",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
