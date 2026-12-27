"""Start the local prediction page with python app.py."""

from pathlib import Path
from flask import Flask, jsonify, render_template, request
from predictor import Predictor


def create_app(model_path=None):
    app = Flask(__name__)
    predictor = Predictor(model_path)

    # Read known combinations once from the saved model snapshot.
    grades_by_estate = {
        estate: [grade for grade in predictor.grades
                 if (estate, grade) in predictor.counts]
        for estate in predictor.estates
    }

    @app.after_request
    def private(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/options")
    def options():
        return jsonify(predictor.options())

    @app.get("/api/health")
    def health():
        return jsonify(
            status="ok",
            model=predictor.label,
            history_ends=predictor.cutoff.isoformat(),
        )

    def estimate(data):
        return predictor.predict(
            data.get("date"), data.get("estate"), data.get("grade"), data.get("kilos")
        )

    @app.post("/api/predict")
    def api_predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return (
                jsonify(error="Send a JSON object with date, estate, grade and kilos."),
                400,
            )
        try:
            return jsonify(estimate(body))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            app.logger.exception("Prediction failed")
            return jsonify(error="Prediction failed. Check the server log."), 500

    @app.route("/", methods=["GET", "POST"])
    def home():
        result = error = None
        if request.method == "POST":
            try:
                result = estimate(request.form)
            except ValueError as exc:
                error = str(exc)
        return render_template(
            "index.html",
            estates=predictor.estates,
            grades=grades_by_estate.get(request.form.get("estate"), []),
            grades_by_estate=grades_by_estate,
            r=result,
            err=error,
            f=request.form,
            min_date=predictor.first_day,
        )

    return app


app = create_app()
if __name__ == "__main__":
    print("Estate grade filter v2 active", Path(__file__).resolve())
    app.run(host="127.0.0.1", port=5000, debug=False)
