"""Request a complete image classifier from the local planner."""

import ast
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from superagent.planner import complete


def code_from_reply(reply):
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", reply, re.S | re.I)
    if len(blocks) != 1:
        raise ValueError("Expected exactly one Python implementation")
    code = blocks[0]
    tree = ast.parse(code)
    allowed = {
        "numpy",
        "torch",
        "torchvision",
        "PIL",
        "sklearn",
        "raw_support",
        "vision",
        "math",
        "random",
        "collections",
        "typing",
        "copy",
        "functools",
        "itertools",
        "__future__",
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [n.name for n in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            if any(m.split(".")[0] not in allowed for m in modules):
                raise ValueError("Candidate imported an unsupported module")
        if isinstance(node, ast.Name) and node.id in {
            "open",
            "eval",
            "exec",
            "__import__",
            "compile",
            "globals",
            "locals",
            "getattr",
        }:
            raise ValueError("Candidate used an unsupported runtime operation")
        if isinstance(node, ast.Attribute) and node.attr in {
            "hub",
            "datasets",
            "load",
            "save",
            "load_state_dict_from_url",
            "__dict__",
        }:
            raise ValueError("Candidate used external state or explicit file access")
    if re.search(
        r"\b(?:svm|SVC|NuSVC|LinearSVC|OneClassSVM)\b", ast.unparse(tree), re.I
    ):
        raise ValueError("SVM is excluded")
    if not any(
        isinstance(n, ast.ClassDef) and n.name == "Classifier" for n in tree.body
    ):
        raise ValueError("Missing top-level Classifier")
    return code


def main():
    folder = Path(sys.argv[1])
    request = json.loads((folder / "request.json").read_text("utf8"))
    request.pop("account", None)
    reply, usage = complete(request, os.environ["SUPERAGENT_LOCAL_MODEL"])
    (folder / "receipt.json").write_text(json.dumps(usage), "utf8")
    (folder / "candidate.py").write_text(code_from_reply(reply), "utf8")


if __name__ == "__main__":
    main()
