"""Optional process-shared per-attempt spending limit for live benchmark reruns."""
from contextlib import closing
import json
import sqlite3

# Integer nanodollars per token. Standard us-east-1 Bedrock Converse pricing.
RATES = {"openai.gpt-oss-120b-1:0": (150, 600), "deepseek.v3.2": (620, 1850)}
LIMIT = 50_000_000_000


def reserve(path, region, request, fingerprint):
    if region != "us-east-1" or request["modelId"] not in RATES:
        raise ValueError("No verified Bedrock price for this region and model")
    in_rate, out_rate = RATES[request["modelId"]]
    # Text-only requests. Include serialized roles, framing overhead and the full output limit.
    size = len(json.dumps(request, ensure_ascii=False).encode("utf-8")) + 4096
    upper = size * in_rate + int(request["inferenceConfig"]["maxTokens"]) * out_rate
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY, started TEXT DEFAULT CURRENT_TIMESTAMP, model TEXT,
            fingerprint TEXT, upper_nusd INTEGER NOT NULL, actual_nusd INTEGER, input INTEGER, output INTEGER
        )""")
        used = db.execute("SELECT COALESCE(SUM(COALESCE(actual_nusd,upper_nusd)),0) FROM attempts").fetchone()[0]
        if upper <= 0 or used + upper > LIMIT:
            raise RuntimeError("LLM budget cap reached before dispatch (global USD 50)")
        return db.execute("INSERT INTO attempts(model,fingerprint,upper_nusd) VALUES(?,?,?)",
                          (request["modelId"], fingerprint, upper)).lastrowid


def settle(path, key, model, usage):
    if not all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("inputTokens", "outputTokens")):
        return
    inputs, outputs = usage["inputTokens"], usage["outputTokens"]
    a, b = RATES[model]
    actual = a * inputs + b * outputs
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        changed = db.execute("""UPDATE attempts SET actual_nusd=?, input=?, output=?
                             WHERE id=? AND actual_nusd IS NULL AND upper_nusd>=?""",
                             (actual, inputs, outputs, key, actual)).rowcount
        if changed != 1:
            raise RuntimeError("Bedrock usage exceeded reservation or attempt was already settled")
