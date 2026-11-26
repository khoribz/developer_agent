You are working in a small Python project, `ledger`, in the current directory.
It imports bank CSV exports, builds monthly spending reports and checks budgets.
Start with README.md. Run the tests with `python -m pytest -q` from the project
root.

Do all of the following.

1. Some tests fail. Fix the code so that they pass. Do not change what the
   existing tests expect.

2. Fix these bugs reported by users:
   a. A transaction of 19.99 is imported as 19.98, and some other amounts are
      off by one cent too.
   b. In the output of `python -m ledger report`, October 2025 comes before
      February 2025, and `top_categories(transactions, "2025-02")` returns an
      empty list even though there was spending in February 2025.
   c. A category where spending is exactly equal to the limit is reported as
      "over". It must be "warning": only spending above the limit is "over".

3. Implement recurring payments as specified in `docs/recurring.md`: the
   function `find_recurring` in `ledger/recurring.py` and the `recurring`
   command of the command line tool.

4. Write tests for `find_recurring` in `tests/test_recurring.py`: at least
   three test functions.

5. When you are done, all tests must pass. Finish with a short summary of what
   you changed.
