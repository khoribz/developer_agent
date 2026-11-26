---
name: refactoring
description: changing code structure without changing behaviour
---

# Refactoring

- Run the tests first. If the code you will change has no tests, add them before editing.
- Change one thing at a time and run the tests after each change.
- Keep behaviour the same. Fix bugs in a separate step and say that you did.
- Before renaming or moving something, search for every use of it, including tests,
  imports and documentation.
- Follow the style of the surrounding code.
- Remove code only after checking that nothing uses it.
- Do not add options, layers or abstractions that the task does not ask for.
