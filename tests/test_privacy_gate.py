"""Unit tests for GhostTrace privacy gate and configuration loading."""

from __future__ import annotations

from ghosttrace.config import load_config
from ghosttrace.privacy.privacy_gate import evaluate_privacy


def test_load_default_config_and_db_override(tmp_path) -> None:
    cfg = load_config()
    assert cfg.storage.db_path == "data/ghosttrace.sqlite3"
    assert cfg.capture.settle_debounce_ms == 1800
    assert cfg.capture.max_extractions_per_min == 12
    assert "incognito" in [k.lower() for k in cfg.privacy.blocked_window_keywords]
    assert "chase.com" in cfg.privacy.blocked_domains

    custom_db = tmp_path / "custom.sqlite3"
    overridden = load_config(db_path_override=custom_db)
    assert overridden.storage.db_path == str(custom_db)


def test_allows_normal_developer_activity() -> None:
    decision = evaluate_privacy(
        app_name="Code.exe",
        window_title="db.py - ghosttrace - Visual Studio Code",
        source_uri="https://docs.python.org/3/library/sqlite3.html",
        extracted_text="Implementing SQLite FTS5 triggers for user_authentication_handler.",
        vlm_privacy_risk="none",
    )
    assert decision.allowed is True
    assert decision.matched_rule is None


def test_drops_incognito_and_inprivate_windows() -> None:
    d1 = evaluate_privacy(
        app_name="chrome.exe",
        window_title="New Tab - Google Chrome (Incognito)",
        source_uri="https://example.com",
        extracted_text="Hello world",
    )
    assert d1.allowed is False
    assert "incognito" in d1.reason.lower()

    d2 = evaluate_privacy(
        app_name="msedge.exe",
        window_title="Search - InPrivate",
        source_uri="https://bing.com",
        extracted_text="Normal search",
    )
    assert d2.allowed is False
    assert "inprivate" in d2.reason.lower()


def test_drops_password_managers_by_app_or_title() -> None:
    for app, title in [
        ("1Password.exe", "Vault - Personal"),
        ("Bitwarden.exe", "Bitwarden"),
        ("KeePass.exe", "Database.kdbx - KeePass"),
    ]:
        decision = evaluate_privacy(
            app_name=app,
            window_title=title,
            source_uri=None,
            extracted_text="Login entries",
        )
        assert decision.allowed is False
        assert decision.matched_rule is not None
        assert decision.matched_rule.startswith("blocked_window_keyword:")


def test_drops_blocked_domains_and_subdomains_only() -> None:
    d_exact = evaluate_privacy(
        app_name="chrome.exe",
        window_title="Sign In",
        source_uri="https://chase.com/login",
        extracted_text="Welcome",
    )
    assert d_exact.allowed is False
    assert d_exact.matched_rule == "blocked_domain:chase.com"

    d_sub = evaluate_privacy(
        app_name="chrome.exe",
        window_title="Accounts",
        source_uri="https://secure.bankofamerica.com/myaccounts",
        extracted_text="Checking",
    )
    assert d_sub.allowed is False
    assert d_sub.matched_rule == "blocked_domain:bankofamerica.com"

    d_paypal = evaluate_privacy(
        app_name="chrome.exe",
        window_title="Wallet",
        source_uri="https://www.paypal.com/myaccount/summary",
        extracted_text="Balance",
    )
    assert d_paypal.allowed is False
    assert d_paypal.matched_rule == "blocked_domain:paypal.com"

    d_lookalike = evaluate_privacy(
        app_name="chrome.exe",
        window_title="Blog",
        source_uri="https://notchase.com/article",
        extracted_text="Just a normal article.",
    )
    assert d_lookalike.allowed is True


def test_drops_high_vlm_privacy_risk() -> None:
    d_high = evaluate_privacy(
        app_name="notepad.exe",
        window_title="notes.txt",
        source_uri=None,
        extracted_text="Some text",
        vlm_privacy_risk="high",
    )
    assert d_high.allowed is False
    assert d_high.matched_rule == "vlm_privacy_risk:high"

    d_medium = evaluate_privacy(
        app_name="notepad.exe",
        window_title="notes.txt",
        source_uri=None,
        extracted_text="Some text",
        vlm_privacy_risk="medium",
    )
    assert d_medium.allowed is True


def test_drops_secret_regex_patterns() -> None:
    samples = [
        "OPENAI_API_KEY=sk-proj-abc123def456ghi789jkl012mno",
        "aws_access_key_id = AKIAIOSFODNN7EXAMPLE",
        "token = ghp_1234567890abcdef1234567890abcdef1234",
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA...",
        "Card number: 4532-0151-1283-0366",
        "SSN: 123-45-6789",
    ]
    for sample in samples:
        decision = evaluate_privacy(
            app_name="WindowsTerminal.exe",
            window_title="PowerShell",
            source_uri=None,
            extracted_text=sample,
        )
        assert decision.allowed is False, f"Expected drop for sample: {sample}"
        assert decision.matched_rule is not None


def test_drops_unlabelled_high_entropy_secret() -> None:
    random_secret = "a9F3kL8mP2qR7tV5wX1zB4nC6jH0eD8yU"
    decision = evaluate_privacy(
        app_name="Code.exe",
        window_title=".env",
        source_uri=None,
        extracted_text=f"CUSTOM_TOKEN={random_secret}",
    )
    assert decision.allowed is False
    assert decision.matched_rule == "high_entropy_secret"


def test_allows_long_ecommerce_urls_with_analytics_and_slugs() -> None:
    myntra_url = (
        "https://www.myntra.com/shirts/roadster/roadster-men-navy-blue-checked-casual-shirt/"
        "12345678/buy?utm_source=X9kL2mP4qR7tV5wZ1bN6jH0eD8yU&qid=9f8e7d6c5b4a321098765432"
    )
    amazon_url = (
        "https://www.amazon.in/dp/B09V3KXJPB/ref=sr_1_1_sspa"
        "?crid=3K8F9L2M1N0P4Q5R6S7T8U9V0W&sprefix=laptop_9a8b7c6d5e4f3g2h1i"
    )
    for url in (myntra_url, amazon_url):
        decision = evaluate_privacy(
            app_name="chrome.exe",
            window_title="Shopping - Google Chrome",
            source_uri=url,
            extracted_text=f"Viewing product page {url}",
        )
        assert decision.allowed is True, f"Unexpectedly blocked e-commerce URL: {decision.reason}"
