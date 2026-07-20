# Pyproject + Pixi Python package template

A publishable, typed Python 3.13 package template whose project metadata, build configuration, Pixi workspace, and quality-tool settings all live in `pyproject.toml`.

- `[project]` and Hatchling define the installable Python distribution.
- Pixi owns the interpreter, development tools, supported platforms, tasks, editable package, and lock-file inputs.
- Ruff, ty, and pytest provide formatting, linting, type checking, and tests.
- GitHub Actions runs the same locked quality gate on Linux, Windows, and macOS.
- Repository-local agent Skills document Pixi usage, Docker Buildx workflows, and optional PyTorch setup.

## Quick start

Install [Pixi](https://pixi.sh/latest/installation/), then run from the repository root:

```shell
pixi install --locked
pixi run --locked check
```

There is intentionally no `pixi.toml`. Pixi automatically discovers the embedded `[tool.pixi]` workspace in `pyproject.toml`.

The workspace supports `linux-64`, `win-64`, and `osx-arm64`. Keep `pixi.lock` committed so the exact conda and PyPI resolutions for all three platforms remain reproducible.

## Commands

| Command | Purpose |
| --- | --- |
| `pixi run format` | Format Python files with Ruff. |
| `pixi run format-check` | Check Ruff formatting without changing files. |
| `pixi run lint` | Run Ruff lint checks. |
| `pixi run lint-fix` | Apply Ruff's safe automatic lint fixes. |
| `pixi run typecheck` | Type-check `src/` and `tests/` with ty. |
| `pixi run test` | Run the pytest suite. |
| `pixi run build` | Build the wheel and source distribution with Hatchling. |
| `pixi run check` | Run format, lint, type, test, and build checks. |

Use the fixing commands only when you intend to modify source files. Run `pixi run --locked check` before opening a pull request.

## Configuration ownership

`pyproject.toml` is the single configuration entry point, with each table retaining a distinct responsibility:

- `[project]` owns published distribution metadata, the Python version requirement, and runtime dependencies included in wheel metadata.
- `[build-system]` selects Hatchling, while `[tool.hatch.build.targets.wheel]` maps the `src/python_package` package into the wheel.
- `[tool.pixi]` owns Python 3.13, development tools, supported platforms, tasks, the editable local package, and the inputs used to produce `pixi.lock`.
- `[tool.ruff]`, `[tool.ty]`, and `[tool.pytest]` own formatting and lint rules, static type-checking scope, and test discovery respectively.
- `pixi.lock` records exact conda and PyPI resolutions for every declared platform. Do not edit it by hand.
- `.github/workflows/ci.yml` installs the locked environment and runs the quality gate on the three CI operating systems.
- `.vscode/` contains recommended extensions and editor settings; see [the VS Code setup guide](.vscode/README.md).

Add a dependency needed by users of the published package to the `dependencies` array under `[project]`, then run `pixi lock`. This records the dependency in both wheel metadata and the Pixi environment. Add a conda-forge environment or development dependency with `pixi add PACKAGE`. Use `pixi add --pypi PACKAGE` only for a PyPI dependency owned exclusively by the Pixi environment, such as a development tool that must not become a runtime requirement of the distribution. Do not use bare `pip install`, because it bypasses the manifest and lock file.

For editor language services and debugging, select the interpreter inside `.pixi/envs/default` as described in the VS Code guide. Keep automation and terminal commands behind `pixi run`; do not commit a machine-specific absolute interpreter path.

## Typed package distribution

The package uses a `src/` layout and ships `src/python_package/py.typed`. That marker declares the distribution's inline annotations to type checkers under [PEP 561](https://peps.python.org/pep-0561/). Keep the marker included when renaming or extending the package so downstream users can type-check calls into the installed distribution.

## Repository Skills and optional PyTorch support

PyTorch is intentionally absent from the default manifest and lock file. The repository includes four agent Skills under `.agents/skills/`:

- [`$use-pixi`](.agents/skills/use-pixi/SKILL.md) explains Pixi manifests, targets, features, environments, tasks, lock files, CI, and editor boundaries.
- [`$install-torch`](.agents/skills/install-torch/SKILL.md) installs an explicitly selected backend using a compatible `torch`, `torchvision`, and `torchaudio` release trio.
- [`$setup-torch`](.agents/skills/setup-torch/SKILL.md) inspects the host, proposes CPU, MPS, or a concrete CUDA wheel channel, delegates installation to `$install-torch`, and verifies the actual runtime device with computation.
- [`$use-docker-buildx-for-building`](.agents/skills/use-docker-buildx-for-building/SKILL.md) inspects repository evidence to derive an explicit-platform Buildx build, loaded image name, and bounded runtime smoke check without guessing Dockerfile context or image identity.

Always keep `torch`, `torchvision`, and `torchaudio` aligned to one release group published by PyTorch. The CUDA value printed by `nvidia-smi` describes the maximum CUDA level supported by the driver; it does not report an installed CUDA toolkit and does not prove that `nvcc` is available.

## Layout

```text
.
├── .agents/skills/       # Pixi, Docker Buildx, and optional PyTorch guidance
├── .github/workflows/    # Three-OS GitHub Actions checks
├── .vscode/              # Recommended extensions and editor setup
├── src/python_package/   # Typed package source and py.typed marker
├── tests/                # Package and Skill helper tests
├── pixi.lock             # Cross-platform resolved dependencies
└── pyproject.toml        # Project, build, environment, and tool configuration
```

Build artifacts are written to the ignored `dist/` directory.

## Rename after creating from the template

This template intentionally has no initializer script. After creating a repository from it, rename the example project manually so every public name remains an explicit choice:

1. Replace the template name and description in this `README.md`.
2. Change `[project].name` and `[tool.pixi.workspace].name`, then update the descriptions in `[project]` and `[tool.pixi.workspace]`.
3. Change the editable `python-package` key under `[tool.pixi.pypi-dependencies]` to the new distribution name so it stays synchronized with `[project].name`.
4. Rename `src/python_package`, its Python imports, the Hatchling package path under `[tool.hatch.build.targets.wheel]`, and the example tests.
5. Review and update both `[project].authors` and `[tool.pixi.workspace].authors` as appropriate.
6. Keep the existing MIT copyright and permission notice in `LICENSE`; do not remove or replace them. If needed, append an additional copyright line alongside the existing one.
7. Use your editor's workspace search for `template-python-pyproject`, `python-package`, and `python_package`, or run this single-line command in a POSIX shell or PowerShell with Git installed:

   ```shell
   git grep -n -E "template-python-pyproject|python-package|python_package" -- README.md AGENTS.md pyproject.toml src tests .github .vscode .agents
   ```

   Update project-owned names and any test fixtures that should follow the rename. A deliberate generic example may remain, so review the matches and document any expected residuals instead of requiring this search to return no results.
8. Regenerate and verify the environment:

   ```shell
   pixi lock
   pixi lock --check
   pixi run check
   ```
