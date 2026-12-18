import nox


@nox.session(reuse_venv=True, name="test-pydantic-v1", venv_backend="uv")
def test_pydantic_v1(session: nox.Session) -> None:
    # Install the locked dev environment into nox's venv, then downgrade pydantic on top.
    session.run_install(
        "uv",
        "sync",
        "--frozen",
        "--all-extras",
        f"--python={session.virtualenv.location}",
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
    )
    session.install("pydantic<2")

    session.run("pytest", "--showlocals", "--ignore=tests/functional", *session.posargs)
