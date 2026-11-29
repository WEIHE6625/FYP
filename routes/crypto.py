from flask import Blueprint, render_template

from database.connection import transaction
from services.crypto.integration import integration_status

routes = Blueprint("crypto", __name__, url_prefix="/crypto")


# Reserve the crypto forecasting page for the teammate's integration.
@routes.get("/prediction")
def prediction() -> str:

    return render_template("crypto_prediction.html", status=integration_status())


# Display the separate crypto paper account and integration status.
@routes.get("/portfolio")
def portfolio() -> str:

    with transaction() as connection:
        account = connection.execute("SELECT * FROM accounts WHERE asset_type='crypto' AND trading_mode='paper'").fetchone()

    return render_template("crypto_portfolio.html", status=integration_status(), account=account)
