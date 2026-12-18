# Contributing

This repository accompanies a conference paper. The code that produced the reported numbers is kept as it was run, so
changes to the training, the evaluation or the result files are not accepted, except bug fixes that were discussed in an
issue first.

Welcome:

- reports of errors in the documentation, the commands or the tests;
- fixes for dependency or platform problems;
- questions about reproducing the results (open an issue).

Before opening a pull request, run both checks from the repository root:

```bash
pip install -r requirements.txt pytest ruff==0.17.6
ruff check .
pytest
```

Do not add datasets, trained weights or the paper itself to the repository, and do not attach dataset images to issues
or pull requests: ALL-IDB is distributed only by its maintainers.