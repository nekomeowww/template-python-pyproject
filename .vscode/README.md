# Visual Studio Code setup

Install the extensions recommended by this workspace when Visual Studio Code prompts you. You can also open **Extensions: Show Recommended Extensions** from the Command Palette.

Create the locked development environment from the repository root:

```shell
pixi install --locked
```

This repository has no `pixi.toml`. Pixi automatically discovers the embedded `[tool.pixi]` configuration in `pyproject.toml`.

For editor language services and debugging, run **Python: Select Interpreter** and choose the interpreter inside Pixi's default environment:

- POSIX: `.pixi/envs/default/bin/python`
- Windows: `.pixi\envs\default\python.exe`

Do not commit or depend on an absolute interpreter path. Terminal commands, editor tasks, tests, and CI should run through `pixi run`, for example:

```shell
pixi run --locked check
pixi run --locked test
```

## Configuration ownership

- `pyproject.toml` is the single source of truth for project metadata, the Hatchling build, the Pixi environment and tasks, Ruff, ty, and pytest.
- `pixi.lock` records the exact cross-platform environment resolved from `[tool.pixi]`.
- Ruff owns formatting, import organization, and linting.
- ty owns static type checking.
- pytest owns the test suite and test discovery.

Keeping commands behind Pixi tasks gives local shells, Visual Studio Code workflows, and GitHub Actions the same tool versions and behavior.
