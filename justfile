# justfile — standard commands for ticker-ml
#
#   just --list            show recipes
#   just demo              Dense/CNN/LSTM on the synthetic series
#   just test              offline test suite
#   just check             lint + typecheck + tests
#   just doctor            versions, paths, sibling CLIs
#
# Recipes enter the Nix dev shell themselves, so `just` works from a bare
# terminal. Inside `nix develop` the plain commands work too.

set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

demo *ARGS:
    nix develop --command python -m ticker_ml demo {{ARGS}}

test:
    nix develop --command python -m pytest -m "not live"

test-all:
    nix develop --command python -m pytest -m "not live"

lint:
    nix develop --command ruff check src/ tests/ examples/ tools/
    nix develop --command ruff format --check src/ tests/ examples/ tools/

format:
    nix develop --command ruff format src/ tests/ examples/ tools/
    nix develop --command ruff check --fix src/ tests/ examples/ tools/

typecheck:
    nix develop --command basedpyright src/ticker_ml

check: lint typecheck test

fetch *ARGS:
    nix develop --command ticker-ml fetch {{ARGS}}

signals *ARGS:
    nix develop --command ticker-ml signals {{ARGS}}

train *ARGS:
    nix develop --command ticker-ml train {{ARGS}}

scan *ARGS:
    nix develop --command python -m ticker_ml scan {{ARGS}}

scan-diff *ARGS:
    nix develop --command python -m ticker_ml scan-diff {{ARGS}}

show *ARGS:
    nix develop --command ticker-ml show {{ARGS}}

doctor:
    nix develop --command ticker-ml doctor

notebook:
    nix develop --command python tools/build_notebook.py
    nix develop --command python tools/validate_notebook.py

nix-check:
    nix flake check
