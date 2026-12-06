import os
import secrets

from flask import Flask

from database.connection import initialize
from routes.dashboard import routes as dashboard_routes
from routes.stock import routes as stock_routes
from routes.crypto import routes as crypto_routes
from routes.actions import routes as action_routes


# Create the local Flask application and initialize persistent storage.
def create_app() -> Flask:

    initialize()
    application = Flask(__name__)
    application.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
    application.register_blueprint(dashboard_routes)
    application.register_blueprint(stock_routes)
    application.register_blueprint(crypto_routes)
    application.register_blueprint(action_routes)

    return application


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
