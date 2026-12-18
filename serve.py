"""Local educational API. Accept only fictional feature counts."""
import json
import math
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = json.loads(Path(__file__).with_name("model.json").read_text())
KEYS = list(MODEL["weights"])[:8]


def predict(row):
    if not isinstance(row, dict) or set(row) != set(KEYS):
        raise ValueError("Supply the eight integer counts")
    if any(type(v) != int or not 0 <= v <= 10000 for v in row.values()) or not 1 <= row["time_in_hospital"] <= 14:
        raise ValueError("Invalid counts")
    total = sum(row[k] for k in KEYS[4:7])
    x = dict(row, prior_visits=total, repeat_admission=int(row["number_inpatient"] >= 2),
             prior_inpatient_share=row["number_inpatient"]/max(total, 1),
             medications_per_day=row["num_medications"]/row["time_in_hospital"])
    z = MODEL["intercept"] + sum(x[k]*w for k,w in MODEL["weights"].items())
    return {"demo_score": 1/(1+math.exp(-max(-60, min(z, 60))))}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/score":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size < 4096:
                raise ValueError()
            data = json.dumps(predict(json.loads(self.rfile.read(size)))).encode()
        except (ValueError, RecursionError):
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8091), Handler).serve_forever()
