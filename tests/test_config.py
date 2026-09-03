from __future__ import annotations

import textwrap

import pytest

from ftmobot.config import AppConfig, load_env

EXAMPLE = textwrap.dedent(
    """
    [account]
    initial_capital = 100000.0
    variant = "2-step"
    phase = "challenge"

    [trading]
    symbols = ["EURUSD", "XAUUSD"]
    timeframe = "H1"

    [risk]
    risk_per_trade_pct = 0.004
    max_open_positions = 3

    [strategy]
    entry_z = 2.5

    [runtime]
    dry_run = true
    """
)


def write_config(tmp_path, body: str = EXAMPLE):
    path = tmp_path / "config.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_loads_a_full_config(tmp_path) -> None:
    config = AppConfig.load(write_config(tmp_path), env_path=tmp_path / "missing.env")

    assert config.rules.initial_capital == 100_000.0
    assert config.rules.max_daily_loss == 5_000.0
    assert config.symbols == ["EURUSD", "XAUUSD"]
    assert config.limits.max_open_positions == 3
    assert config.strategy.entry_z == 2.5
    assert config.dry_run is True


def test_dry_run_defaults_to_true_when_unspecified(tmp_path) -> None:
    """Live trading must never be reached by omission."""
    body = '[account]\ninitial_capital = 100000.0\n[trading]\nsymbols = ["EURUSD"]\n'
    config = AppConfig.load(write_config(tmp_path, body), env_path=tmp_path / "missing.env")
    assert config.dry_run is True


def test_one_step_variant_selects_the_tighter_rules(tmp_path) -> None:
    body = '[account]\ninitial_capital = 100000.0\nvariant = "1-step"\n'
    config = AppConfig.load(write_config(tmp_path, body), env_path=tmp_path / "missing.env")

    assert config.rules.max_daily_loss == 3_000.0
    assert config.rules.trailing_max_loss is True


def test_verification_phase_uses_the_five_percent_target(tmp_path) -> None:
    body = '[account]\ninitial_capital = 100000.0\nphase = "verification"\n'
    config = AppConfig.load(write_config(tmp_path, body), env_path=tmp_path / "missing.env")
    assert config.rules.profit_target == 5_000.0


def test_missing_config_names_the_example_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="config.example.toml"):
        AppConfig.load(tmp_path / "nope.toml")


# ---- credentials ---------------------------------------------------------


def test_env_file_parsing(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "# a comment\n\nMT5_LOGIN=12345\nMT5_PASSWORD='se cret'\nMT5_SERVER=\"FTMO-Demo\"\n",
        encoding="utf-8",
    )
    values = load_env(env)

    assert values["MT5_LOGIN"] == "12345"
    assert values["MT5_PASSWORD"] == "se cret"
    assert values["MT5_SERVER"] == "FTMO-Demo"


def test_credentials_are_read_from_the_env_file(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text("MT5_LOGIN=999\nMT5_PASSWORD=pw\nMT5_SERVER=FTMO-Demo\n", encoding="utf-8")
    config = AppConfig.load(write_config(tmp_path), env_path=env)

    credentials = config.credentials(env)
    assert credentials is not None
    assert credentials.login == 999
    assert credentials.server == "FTMO-Demo"


def test_no_login_means_attach_to_the_running_terminal(tmp_path) -> None:
    config = AppConfig.load(write_config(tmp_path), env_path=tmp_path / "missing.env")
    assert config.credentials(tmp_path / "missing.env") is None


def test_redaction_never_reveals_the_password(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text("MT5_LOGIN=999\nMT5_PASSWORD=hunter2\nMT5_SERVER=FTMO-Demo\n", encoding="utf-8")
    credentials = AppConfig.load(write_config(tmp_path), env_path=env).credentials(env)

    assert "hunter2" not in credentials.redacted()
    assert "999" in credentials.redacted()
