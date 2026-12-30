"""Offline teaching example and an opt-in local planner for isolated environments."""

import ast
import http.client
import json
import re


def complete(prompt, model):
    """Use a fixed loopback server, without external credentials or redirects."""
    request = {
        "model": model,
        "messages": [{"role": "user", "content": json.dumps(prompt)}],
    }
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=180)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(request),
            headers={"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Planner returned HTTP {response.status}")
        record = json.loads(response.read())
        return record["choices"][0]["message"]["content"], record.get("usage") or {}
    finally:
        conn.close()


def local_planner(model):
    def generate(prompt):
        text, _ = complete(prompt, model)
        blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, re.S | re.I)
        if len(blocks) != 1:
            raise ValueError("Expected one fenced Python block")
        ast.parse(blocks[0])
        return text.split("```")[0], blocks[0]

    return generate


def demo_planner(prompt):
    """Repeat a measured family twice to illustrate the stopping rule."""
    if json.loads(prompt["Experiment history, oldest first"]):
        return "Repeat the incumbent.", prompt["Best module so far"]
    return (
        "Compare two small decision trees.",
        """
from sklearn.tree import DecisionTreeClassifier

def candidates(X, y):
    return {f"tree_{depth}": DecisionTreeClassifier(max_depth=depth, random_state=42)
            for depth in (1, 4)}
""",
    )
