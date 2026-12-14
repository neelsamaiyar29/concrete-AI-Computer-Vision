"""Generate a clearly labeled preliminary screening report."""
from datetime import datetime, timezone
from html import escape


def report_html(filename, prediction, model_version="best_model.keras", include_note=True):
    return f"""<!doctype html><meta charset='utf-8'><title>Preliminary AI Screening Report</title>
<h1>ConcreteGuard AI — Preliminary AI Screening Report</h1>
<p>Analysis timestamp (UTC): {datetime.now(timezone.utc).isoformat()}</p>
<p>Image: {escape(filename)} | Model: {escape(model_version)}</p>
<p>Category: {escape(prediction['class'])}; crack probability: {prediction['crack_probability']:.4f}; threshold: {prediction['threshold']:.2f}</p>
<p>{'AI screening does not certify structural safety. Consider qualified follow-up inspection.' if include_note else ''}</p>"""
