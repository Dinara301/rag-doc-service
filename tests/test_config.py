from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from app.config import CHAT_MODEL, DEFAULT_CHROMA_PATH, Settings
from app.main import build_openai_client


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate each test from the developer's real environment and `.env` file."""
    for name in (
        "OPENAI_API_KEY",
        "CHAT_MODEL",
        "CHROMA_MODE",
        "CHROMA_PATH",
        "CHROMA_HOST",
        "CHROMA_PORT",
        "CHROMA_SSL",
        "CHROMA_TIMEOUT_SECONDS",
        "MAX_FILE_BYTES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def test_defaults_without_env() -> None:
    """With no environment, defaults apply and OpenAI is reported as not configured."""
    settings = Settings()

    assert settings.chat_model == CHAT_MODEL
    assert settings.chroma_path == DEFAULT_CHROMA_PATH
    assert settings.openai_configured is False


def test_reads_environment_variables(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Upper-case env vars populate the matching fields and are parsed to their types."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    monkeypatch.setenv("MAX_FILE_BYTES", "2048")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma-x"))

    settings = Settings()

    assert settings.openai_api_key.get_secret_value() == "sk-from-env"
    assert settings.openai_configured is True
    assert settings.max_file_bytes == 2048
    assert settings.chroma_path == tmp_path / "chroma-x"


def test_reads_dotenv_file(tmp_path: Path) -> None:
    """Values in a `.env` file in the working directory are loaded; unknown keys are ignored."""
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-from-file\nUNRELATED=1\n")

    assert Settings().openai_api_key.get_secret_value() == "sk-from-file"


def test_constructor_argument_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit arguments win over the environment, which keeps tests hermetic."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")

    assert Settings(openai_api_key=SecretStr("")).openai_configured is False


def test_api_key_is_masked_in_repr() -> None:
    """The secret never appears in `repr` or `str`, so it cannot leak into logs."""
    settings = Settings(openai_api_key=SecretStr("sk-very-secret"))

    assert "sk-very-secret" not in repr(settings)
    assert "sk-very-secret" not in str(settings)


def test_invalid_values_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-numeric or non-positive limits fail fast at startup."""
    monkeypatch.setenv("MAX_FILE_BYTES", "not-a-number")
    with pytest.raises(ValidationError):
        Settings()

    with pytest.raises(ValidationError):
        Settings(max_file_bytes=0)


def test_openai_client_uses_timeout_and_retry_settings() -> None:
    """The built OpenAI client carries the configured timeout and retry budget."""
    settings = Settings(
        openai_api_key=SecretStr("sk-test"), openai_timeout_seconds=12.5, openai_max_retries=4
    )

    client = build_openai_client(settings)
    try:
        assert client.timeout == 12.5
        assert client.max_retries == 4
    finally:
        client.close()


def test_openai_client_defaults() -> None:
    """Defaults are a 30s timeout and the SDK's usual 2 retries."""
    client = build_openai_client(Settings())
    try:
        assert client.timeout == 30.0
        assert client.max_retries == 2
    finally:
        client.close()


@pytest.mark.parametrize(
    "overrides",
    [
        {"openai_timeout_seconds": 0},
        {"openai_timeout_seconds": -1},
        {"openai_max_retries": -1},
        {"openai_max_retries": 11},
    ],
)
def test_invalid_openai_limits_are_rejected(overrides: dict[str, float]) -> None:
    """Non-positive timeouts and out-of-range retry counts fail at startup."""
    with pytest.raises(ValidationError):
        Settings(**overrides)  # type: ignore[arg-type]


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    """The splitter library needs overlap < size, so settings reject anything else at startup."""
    with pytest.raises(ValidationError, match="chunk_overlap_tokens"):
        Settings(chunk_size_tokens=100, chunk_overlap_tokens=100)
    assert Settings(chunk_size_tokens=100, chunk_overlap_tokens=99).chunk_overlap_tokens == 99


def test_chroma_defaults_to_embedded_mode() -> None:
    """Without configuration the app uses the embedded store, as before."""
    settings = Settings()

    assert settings.chroma_mode == "embedded"
    assert (settings.chroma_host, settings.chroma_port) == ("localhost", 8000)
    assert settings.chroma_ssl is False


def test_http_mode_reads_connection_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTTP mode takes host, port, SSL and timeout from the environment."""
    monkeypatch.setenv("CHROMA_MODE", "http")
    monkeypatch.setenv("CHROMA_HOST", "chroma")
    monkeypatch.setenv("CHROMA_PORT", "9000")
    monkeypatch.setenv("CHROMA_SSL", "true")
    monkeypatch.setenv("CHROMA_TIMEOUT_SECONDS", "2.5")

    settings = Settings()

    assert settings.chroma_mode == "http"
    assert (settings.chroma_host, settings.chroma_port, settings.chroma_ssl) == (
        "chroma",
        9000,
        True,
    )
    assert settings.chroma_timeout_seconds == 2.5


@pytest.mark.parametrize("field", ["chroma_host", "chroma_port", "chroma_ssl"])
def test_embedded_mode_rejects_http_options(field: str) -> None:
    """Setting a server option without CHROMA_MODE=http is a mistake, so startup stops."""
    values = {"chroma_host": "chroma", "chroma_port": 9000, "chroma_ssl": True}

    with pytest.raises(ValidationError, match=f"{field.upper()} ignored.*CHROMA_MODE=http"):
        Settings(**{field: values[field]})  # type: ignore[arg-type]


def test_http_mode_rejects_chroma_path(tmp_path: Path) -> None:
    """A data directory means nothing to a remote server, so setting it is rejected."""
    with pytest.raises(ValidationError, match="CHROMA_PATH ignored"):
        Settings(chroma_mode="http", chroma_path=tmp_path)


@pytest.mark.parametrize("port", [0, 65536])
def test_http_mode_rejects_invalid_port(port: int) -> None:
    """Ports outside 1-65535 are rejected."""
    with pytest.raises(ValidationError):
        Settings(chroma_mode="http", chroma_port=port)


def test_http_mode_rejects_empty_host_and_non_positive_timeout() -> None:
    """An empty host or a zero timeout cannot work."""
    with pytest.raises(ValidationError):
        Settings(chroma_mode="http", chroma_host="")
    with pytest.raises(ValidationError):
        Settings(chroma_mode="http", chroma_timeout_seconds=0)
