import re

import pytest

pytest.importorskip("flask")

import config
from app import create_app
from database.connection import transaction


# Verify local routes, form protection and the CSV response without a data download.
def test_web_controls(tmp_path, monkeypatch) -> None:

    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "web.db")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "CRYPTO_RELEASE", None)
    monkeypatch.setattr(config, "CRYPTO_RELEASES", tmp_path / "releases")
    monkeypatch.setattr("routes.dashboard.scheduler_status", lambda: {"status": "Not registered", "next_run": None})
    application = create_app()
    application.config["TESTING"] = True
    client = application.test_client()

    for path in ("/", "/stock/portfolio", "/status", "/stock/backtesting", "/stock/backtesting?mode=interactive", "/crypto/prices", "/crypto/prediction", "/crypto/portfolio", "/crypto/backtesting"):
        response = client.get(path)
        assert response.status_code == 200

    page = client.get("/stock/portfolio").get_data(as_text=True)
    token = re.search(r'name="form_token" value="([^"]+)"', page).group(1)
    assert client.post("/stock/account/automatic", data={"enabled": "0"}).status_code == 403
    response = client.post("/stock/account/automatic", data={"enabled": "0", "form_token": token})
    assert response.status_code == 404
    assert "Enable monthly automation" not in page
    assert "Disable monthly automation" not in page
    assert client.get("/stock/export/daily_equity").status_code == 200
    assert client.get("/stock/export/daily_equity").headers["Content-Disposition"] == 'attachment; filename="daily_equity.csv"'
    assert client.get("/stock/export/unknown").status_code == 404

    with transaction() as connection:
        assert connection.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 0
