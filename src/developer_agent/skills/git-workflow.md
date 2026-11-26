---
name: git-workflow
description: branches, commits, resolving conflicts
---

# Git workflow

- Check `git status` and `git diff` before and after your changes.
- Commit or push only when the task asks for it.
- Do not discard changes you did not make: no `git reset --hard`, `git checkout .`
  or `git clean` without an explicit request.
- Create a branch before committing on the main branch.
- Stage files by name and review `git diff --staged` before committing.
- Write the commit subject in the imperative, under 70 characters; explain why in the body.
- To resolve a conflict, read both sides, keep the intent of both, remove every
  conflict marker and run the tests.
- Never commit secrets or `.env` files.
