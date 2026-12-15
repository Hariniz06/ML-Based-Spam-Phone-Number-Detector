"""
app.py
Application factory / entry point.

Run with:  python app.py
(Make sure MongoDB is running and models are trained first --
 see README.md for the full setup sequence.)
"""

from flask import Flask, jsonify

from config import config
from api.check import check_bp
from api.report import report_bp
from api.dashboard import dashboard_bp


def create_app():
    app = Flask(__name__)

    app.register_blueprint(check_bp)
    app.register_blueprint(report_bp)
    app.register_blueprint(dashboard_bp)

    @app.route("/api/health", methods=["GET"])
    def health():
        from models.number_model import number_model
        from models.sms_model import sms_model
        return jsonify({
            "status": "ok",
            "number_model_ready": number_model.is_ready(),
            "sms_model_ready": sms_model.is_ready(),
        }), 200

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Not found"}), 404

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error"}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=config.DEBUG, port=config.PORT)