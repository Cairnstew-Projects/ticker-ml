{
  description = "ticker-ml — Week 9-inspired time-series forecasting on tickerkit + ticker-news-signals";

  # Pinned to the stable 25.11 branch: its python312 torch is in
  # cache.nixos.org, so `nix develop` downloads a binary instead of building
  # PyTorch from source (unstable revisions frequently are not cached).
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAll = nixpkgs.lib.genAttrs systems;

      # PyTorch comes from nixpkgs (CPU build) rather than a lockfile of PyPI
      # wheels: it is already binary-cached, and a multi-GB CUDA wheel graph is
      # the wrong default for a training lab that runs on CPU.
      pythonFor =
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in
        {
          inherit pkgs;
          python = pkgs.python312;
          pythonEnv = pkgs.python312.withPackages (
            ps: with ps; [
              numpy
              pandas
              torch
              matplotlib
              pytest
              pytest-cov
              ruff
              ipykernel
              jupyterlab
              nbformat
              nbclient
            ]
          );
        };
    in
    {
      devShells = forAll (
        system:
        let
          inherit (pythonFor system) pkgs pythonEnv;
        in
        {
          default = pkgs.mkShell {
            packages = [
              pythonEnv
              pkgs.git
              pkgs.just
              pkgs.basedpyright
            ];

            shellHook = ''
              # src/ layout: `import ticker_ml` works before the package is installed.
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
              export PYTHONDONTWRITEBYTECODE=1
              export MPLBACKEND=Agg

              echo "ticker-ml dev shell — python $(python -V 2>&1 | cut -d' ' -f2), torch $(python -c 'import torch; print(torch.__version__)')"
              echo "  python -m pytest -m 'not live'"
              echo "  python -m ticker_ml demo --length 2000 --epochs 5"
              echo "  python tools/validate_notebook.py"
              echo "  ticker-ml doctor"
            '';
          };
        }
      );

      packages = forAll (
        system:
        let
          inherit (pythonFor system) pkgs python;
        in
        {
          default = python.pkgs.buildPythonApplication {
            pname = "ticker-ml";
            version = "0.1.0";
            format = "pyproject";
            src = nixpkgs.lib.cleanSource ./.;

            nativeBuildInputs = [ python.pkgs.hatchling ];
            propagatedBuildInputs = [
              python.pkgs.numpy
              python.pkgs.pandas
              python.pkgs.torch
            ];

            doCheck = false;
            pythonImportsCheck = [ "ticker_ml" ];
          };
        }
      );

      apps = forAll (
        system:
        let
          inherit (pythonFor system) pkgs pythonEnv;
          package = self.packages.${system}.default;
          wrap =
            name: text:
            pkgs.writeShellApplication {
              inherit name;
              runtimeInputs = [ pythonEnv ];
              inherit text;
            };
        in
        {
          default = {
            type = "app";
            program = "${package}/bin/ticker-ml";
          };
          ticker-ml = {
            type = "app";
            program = "${package}/bin/ticker-ml";
          };

          test = {
            type = "app";
            program = "${wrap "ticker-ml-test" ''
              if [ ! -f pyproject.toml ]; then
                echo "run this from the ticker-ml checkout" >&2
                exit 1
              fi
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
              exec python -m pytest -m "not live" "$@"
            ''}/bin/ticker-ml-test";
          };

          demo = {
            type = "app";
            program = "${wrap "ticker-ml-demo" ''
              if [ ! -f pyproject.toml ]; then
                echo "run this from the ticker-ml checkout" >&2
                exit 1
              fi
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
              exec python -m ticker_ml demo "$@"
            ''}/bin/ticker-ml-demo";
          };

          notebook = {
            type = "app";
            program = "${wrap "ticker-ml-notebook" ''
              if [ ! -f pyproject.toml ]; then
                echo "run this from the ticker-ml checkout" >&2
                exit 1
              fi
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
              python tools/build_notebook.py
              exec python tools/validate_notebook.py "$@"
            ''}/bin/ticker-ml-notebook";
          };
        }
      );

      checks = forAll (
        system:
        let
          inherit (pythonFor system) pkgs pythonEnv;
        in
        {
          ruff = pkgs.runCommand "ticker-ml-ruff" { nativeBuildInputs = [ pkgs.ruff ]; } ''
            cd ${self}
            ruff check --no-cache src/ tests/ examples/ tools/
            touch $out
          '';

          tests = pkgs.runCommand "ticker-ml-tests" {
            nativeBuildInputs = [ pythonEnv ];
            PYTHONPATH = "${self}/src";
            PYTHONDONTWRITEBYTECODE = "1";
          } ''
            export HOME="$TMPDIR"
            export MPLCONFIGDIR="$TMPDIR/mpl"
            export TORCH_HOME="$TMPDIR/torch"
            cd ${self}
            python -m pytest -q -p no:cacheprovider -m "not live and not slow"
            touch $out
          '';
        }
      );

      formatter = forAll (system: nixpkgs.legacyPackages.${system}.nixfmt-rfc-style);
    };
}
