"""Read skill files at startup; afterwards a skill is looked up by name only."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

NAME_PATTERN = re.compile(r"[a-z][a-z0-9_-]*")


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str


def _parse(path: Path) -> Skill:
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError(f"{path.name}: no frontmatter between --- lines")
    end = lines.index("---", 1)
    fields = {}
    for line in lines[1:end]:
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    name, description = fields.get("name", ""), fields.get("description", "")
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"{path.name}: bad or missing name")
    if not description:
        raise ValueError(f"{path.name}: missing description")
    body = "\n".join(lines[end + 1 :]).strip()
    if not body:
        raise ValueError(f"{path.name}: the skill text is empty")
    return Skill(name, description, body)


class SkillRegistry:
    def __init__(self, skills: Sequence[Skill]) -> None:
        self._skills: dict[str, Skill] = {}
        for skill in sorted(skills, key=lambda item: item.name):
            if skill.name in self._skills:
                raise ValueError(f"Duplicate skill name: {skill.name}")
            self._skills[skill.name] = skill

    @classmethod
    def from_directory(cls, directory: Path, max_bytes: int) -> Self:
        skills = []
        for path in sorted(directory.glob("*.md")):
            skill = _parse(path)
            if len(skill.body.encode()) > max_bytes:
                raise ValueError(f"{path.name}: the skill is over the limit of {max_bytes} bytes")
            skills.append(skill)
        return cls(skills)

    @classmethod
    def packaged(cls, max_bytes: int) -> Self:
        """The skills shipped with the harness."""
        return cls.from_directory(Path(__file__).parent, max_bytes)

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def __iter__(self) -> Iterator[Skill]:
        return iter(self._skills.values())
