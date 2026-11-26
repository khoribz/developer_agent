from pathlib import Path

import pytest

from developer_agent.skills.registry import Skill, SkillRegistry


def write(directory: Path, filename: str, name: str, body: str = "Body text.") -> None:
    text = f"---\nname: {name}\ndescription: about {name}\n---\n\n{body}\n"
    (directory / filename).write_text(text, encoding="utf-8")


def test_loads_skills_sorted_by_name(tmp_path: Path) -> None:
    write(tmp_path, "z.md", "alpha")
    write(tmp_path, "a.md", "beta")

    registry = SkillRegistry.from_directory(tmp_path, max_bytes=100)

    assert [skill.name for skill in registry] == ["alpha", "beta"]
    assert registry.get("alpha") == Skill("alpha", "about alpha", "Body text.")


@pytest.mark.parametrize("name", ["../secret", "alpha.md", "/etc/passwd", "", "gamma"])
def test_get_never_uses_the_name_as_a_path(tmp_path: Path, name: str) -> None:
    directory = tmp_path / "skills"
    directory.mkdir()
    write(directory, "alpha.md", "alpha")
    (tmp_path / "secret").write_text("SECRET")

    assert SkillRegistry.from_directory(directory, max_bytes=100).get(name) is None


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("no frontmatter", "frontmatter"),
        ("---\nname: a\n---\nbody", "description"),
        ("---\ndescription: d\n---\nbody", "name"),
        ("---\nname: a\ndescription: d\n", "frontmatter"),
        ("---\nname: Bad Name\ndescription: d\n---\nbody", "name"),
        ("---\nname: a\ndescription: d\n---\n\n", "empty"),
    ],
)
def test_rejects_broken_skill_files(tmp_path: Path, text: str, problem: str) -> None:
    (tmp_path / "a.md").write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=problem):
        SkillRegistry.from_directory(tmp_path, max_bytes=100)


def test_rejects_duplicate_names(tmp_path: Path) -> None:
    write(tmp_path, "a.md", "same")
    write(tmp_path, "b.md", "same")

    with pytest.raises(ValueError, match="same"):
        SkillRegistry.from_directory(tmp_path, max_bytes=100)


def test_rejects_a_skill_over_the_size_limit(tmp_path: Path) -> None:
    write(tmp_path, "a.md", "big", "я" * 100)

    with pytest.raises(ValueError, match="limit"):
        SkillRegistry.from_directory(tmp_path, max_bytes=150)


def test_packaged_skills_load_within_the_default_limit() -> None:
    registry = SkillRegistry.packaged(max_bytes=4096)

    assert [skill.name for skill in registry] == [
        "debugging",
        "git-workflow",
        "python-testing",
        "refactoring",
    ]
