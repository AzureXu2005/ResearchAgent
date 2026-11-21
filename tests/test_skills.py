import io
import zipfile

import pytest

from research_agent.skills import parse_package, parse_skill


def make_package(extra):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "review/SKILL.md",
            "---\nname: bundled-review\ndescription: Review papers\n---\nRead references/method.md when evaluating methods.",
        )
        for path, content in extra.items():
            archive.writestr(path, content)
    return buffer.getvalue()


@pytest.mark.parametrize("filename", ["SKILL.md", "skill.zip"])
def test_user_skill_description_accepts_1000_characters(filename):
    def skill_file(length):
        markdown = f"---\nname: review\ndescription: {'文' * length}\n---\n阅读论文。".encode()
        if filename.endswith(".md"):
            return markdown
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("review/SKILL.md", markdown)
        return buffer.getvalue()

    assert len(parse_package(skill_file(1000), filename)["description"]) == 1000
    with pytest.raises(ValueError, match="1000"):
        parse_package(skill_file(1001), filename)


def test_zip_resources_are_disclosed_progressively():
    from research_agent.skills import parse_package, read_skill_resource

    skill = parse_package(
        make_package(
            {
                "review/references/method.md": "Private detail " * 1000,
                "review/scripts/helper.py": "raise RuntimeError('never executed')",
            }
        ),
        "skill.zip",
    )
    entry = read_skill_resource(skill)
    assert "Private detail" not in entry["untrusted_instructions"]
    assert len(entry["files"]) == 2
    first = read_skill_resource(skill, "references/method.md")
    rest = read_skill_resource(skill, "references/method.md", 8000)
    assert first["has_more"]
    assert (
        first["untrusted_instructions"] + rest["untrusted_instructions"] == "Private detail " * 1000
    )
    with pytest.raises(ValueError):
        read_skill_resource(skill, "../other-user/SKILL.md")


@pytest.mark.parametrize(
    "path",
    ["../escape.md", "/absolute.md", "review/../../secret.md", "review/C:secret.md", "outside.md"],
)
def test_zip_rejects_escaping_paths(path):
    from research_agent.skills import parse_package

    with pytest.raises(ValueError):
        parse_package(make_package({path: "bad"}), "bad.zip")


def test_builtin_references_resolve_without_loading_all_contents():
    import re

    from research_agent.skills import builtin_skills, read_skill_resource

    assert {skill["name"] for skill in builtin_skills()} == {
        "drawio",
        "literature-review",
        "scientific-critical-thinking",
    }
    for skill in builtin_skills():
        entry = read_skill_resource(skill)
        for target in re.findall(r"\]\((references/[^)]+)\)", entry["untrusted_instructions"]):
            assert read_skill_resource(skill, target)["untrusted_instructions"]


def test_valid_markdown_skill():
    result = parse_skill(
        b"---\nname: literature-review\ndescription: Compare papers\n---\nCite every claim.",
        "SKILL.md",
    )
    assert result == {
        "name": "literature-review",
        "description": "Compare papers",
        "content": "Cite every claim.",
    }


@pytest.mark.parametrize(
    "source,name",
    [
        (b"script", "skill.py"),
        (b"archive", "skills.zip"),
        (b"No frontmatter", "SKILL.md"),
        (b"---\nname: ../../escape\ndescription: bad\n---\nx", "SKILL.md"),
        (b"---\nname: x\ndescription: []\n---\nx", "SKILL.md"),
        (b"---\nname: x\ndescription: test\n---\n", "SKILL.md"),
        (b"x" * 65537, "SKILL.md"),
    ],
    ids=[
        "script",
        "archive",
        "no-frontmatter",
        "unsafe-name",
        "invalid-description",
        "empty-body",
        "too-large",
    ],
)
def test_rejects_invalid_skills(source, name):
    with pytest.raises(ValueError):
        parse_skill(source, name)


def test_yaml_cannot_instantiate_python_objects():
    source = b"---\nname: !!python/object:evil {}\ndescription: test\n---\nx"
    with pytest.raises(ValueError):
        parse_skill(source, "SKILL.md")


def test_builtin_files_match_pinned_upstream_bytes():
    import hashlib
    import json
    from pathlib import Path

    import research_agent.skills as module

    root = Path(module.__file__).parent / "builtin_skills"
    manifest = json.loads((root / "upstream.json").read_text())
    assert len(manifest["commit"]) == 40
    for filename, digest in manifest["files"].items():
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest
