---
name: debugging
description: finding the cause of a bug before fixing it
---

# Debugging

1. Reproduce the problem with a command or a failing test. If you cannot reproduce it,
   say so instead of guessing.
2. Read the error and the traceback from the bottom up. Open the file and line it names.
3. Form one hypothesis about the cause and check it: read the code, search for the
   callers, or run a small snippet that shows the wrong value.
4. Fix the cause, not the symptom. Do not special-case the failing input.
5. Add a test that fails without the fix, then run the whole suite.

## Where bugs often hide
- Off-by-one in ranges and slices; `<` where `<=` is meant.
- Floating point for money or other exact values.
- Mutable default arguments and shared mutable state.
- Dates: month ends, leap years, year rollover.
- Strings: letter case, surrounding spaces, empty values.
- Sorting: the key, the direction and the order of ties.

When a bug is found, search for the same mistake elsewhere in the project.
