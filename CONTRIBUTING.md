# Contributing to protea-backends

protea-backends is the package of protein language model embedding backends of PROTEA
(PROtein functional Embedding-based Annotation). PROTEA is the open science platform of
a doctoral thesis on protein function prediction. Bug reports, questions and pull
requests are welcome.

## Before you start

- Ask questions and report bugs in [issues](https://github.com/frapercan/protea-backends/issues).
- Report security problems privately, as [SECURITY.md](SECURITY.md) explains.
- Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).
- For a change larger than a fix, open an issue first, so that the design is agreed before
  the code is written.

## Branches

`develop` is the development branch and `main` holds released versions. Branch from
`develop`, name the branch by what it does (`feat/...`, `fix/...`, `docs/...`,
`chore/...`) and open the pull request against `develop`.

## Pull requests

- Open every pull request as a **draft**, and mark it ready for review only when it is
  complete and its checks pass. Here a pull request into `develop` that is not a draft
  is merged automatically as soon as its required checks pass, so the draft state is
  what keeps a change open for review.
- One purpose per pull request. Its description says why the change is made and how it
  was checked.
- Commit messages and descriptions are written in English and carry no attribution
  lines added by coding assistants (co-author trailers, session links, "generated with"
  footers); the `coauthor-guard` check fails a pull request that carries one.

## Local checks

Run what the continuous integration runs before you push:

```sh
poetry check --lock
poetry install --with dev,docs
poetry run ruff check .
poetry run python scripts/check_smells.py --target src
poetry run mypy src tests
poetry run pytest --cov=protea_backends --cov-fail-under=15
poetry run sphinx-build -b html -W --keep-going docs/source docs/build/html
```

## Writing

- English, with plain punctuation: no em-dashes, no typographic quotes.
- Descriptive names rather than acronyms. One concept keeps one name in code,
  documentation and data; the project's names are recorded in the
  [semantic model](https://github.com/frapercan/protein-function-prediction-semantic-model).

## Adding a backend

A new backend is one module and one entry point; the [contributing page of the
documentation](https://protea-backends.readthedocs.io/en/latest/contributing.html) gives
the steps. A backend names the model it loads, and the model's licence is checked before
the platform stores anything computed with it.

## Licence

This repository is released into the public domain under the [Unlicense](LICENSE). By
contributing you agree that your contribution is released under the same licence.
