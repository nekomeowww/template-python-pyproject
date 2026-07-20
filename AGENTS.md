# Repository instructions

## Environment and dependencies

- This repository has no `pixi.toml`. Pixi automatically discovers its embedded workspace in `pyproject.toml`.
- `[project]` owns published package metadata and runtime dependencies. Add a distributed runtime dependency to `project.dependencies`, then run `pixi lock`, so the requirement is recorded in both wheel metadata and the Pixi environment.
- `[tool.pixi]` owns the Python interpreter, Pixi-only development and environment dependencies, tasks, supported platforms, editable local package, and `pixi.lock` inputs. Use `pixi add PACKAGE` for conda-forge dependencies and `pixi add --pypi PACKAGE` only for PyPI dependencies that must not become runtime requirements of the distribution.
- Run repository commands through `pixi run`. Do not use bare `pip install` or invoke environment tools from an unmanaged shell.
- Keep `linux-64`, `win-64`, and `osx-arm64` solvable in the committed lock file. Do not hand-edit `pixi.lock`.
- Keep `src/python_package/py.typed` in the built distribution. It marks the package's inline type information for downstream type checkers under PEP 561.

## Checks and generated files

- Run `pixi run --locked check` as the full quality gate before reporting completion. It checks formatting, linting, types, tests, and package builds without updating the lock file.
- Use `pixi run format` and `pixi run lint-fix` only when their source edits are expected. Review those edits before continuing.
- When a dependency or Pixi configuration changes, run `pixi lock`, inspect the `pyproject.toml` and `pixi.lock` diffs, then run `pixi lock --check` and `pixi run --locked check`.
- `dist/` contains ignored build output. Do not commit it.

## Repository Skills

- Read [`.agents/skills/use-pixi/SKILL.md`](.agents/skills/use-pixi/SKILL.md) (`$use-pixi`) before explaining or changing Pixi manifests, dependencies, platforms, targets, features, environments, tasks, lock files, CI commands, or IDE setup.
- Read [`.agents/skills/install-torch/SKILL.md`](.agents/skills/install-torch/SKILL.md) (`$install-torch`) when the target backend and platform are already explicit and Torch must be installed.
- Read [`.agents/skills/setup-torch/SKILL.md`](.agents/skills/setup-torch/SKILL.md) (`$setup-torch`) when the host environment must be detected, an accelerator candidate must be selected, or installed Torch must be verified on a real device.
- Read [`.agents/skills/use-docker-buildx-for-building/SKILL.md`](.agents/skills/use-docker-buildx-for-building/SKILL.md) (`$use-docker-buildx-for-building`) before building or validating a Docker image with Buildx; derive the Dockerfile, context, image identity, platform, and smoke check from repository evidence.

Torch is optional and must not be added to the default template unless a task explicitly requests it. When adding it, install a mutually compatible `torch`, `torchvision`, and `torchaudio` trio from one official release group; never omit a member or mix release rows. The CUDA field printed by `nvidia-smi` is the maximum CUDA level supported by the driver, not evidence that a local CUDA toolkit is installed.
