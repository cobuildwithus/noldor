"""python-math-v1. Evaluate a small numerical subset of Python without eval or exec."""
import ast
import json
import math
import operator
import re
import statistics
import sys

BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.Pow: math.pow, ast.Mod: operator.mod}
SCALAR = {name: getattr(math, name) for name in
          "sqrt log log10 log2 exp expm1 log1p erf erfc sin cos tan asin acos atan atan2 hypot floor ceil lgamma".split()}
SCALAR.update(abs=abs, round=round)
SERIES = {"mean": statistics.fmean, "median": statistics.median, "stdev": statistics.stdev,
          "variance": statistics.variance, "sum": math.fsum, "min": min, "max": max}


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def calculate(script):
    if not re.fullmatch(rb"[ -~\n]{1,1500}", script):
        raise ValueError("invalid script bytes")
    tree = ast.parse(script.decode("ascii"))
    # Bound the source and number of statements, independent of how Python
    # represents operators and variable references in its syntax tree.
    if not 1 <= len(tree.body) <= 48:
        raise ValueError("expected 1 to 48 statements")
    variables = {"pi": math.pi, "e": math.e}

    def scalar(node):
        if isinstance(node, ast.Constant):
            return number(node.value)
        if isinstance(node, ast.Name):
            return variables[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * scalar(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            return number(BINARY[type(node.op)](scalar(node.left), scalar(node.right)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in SERIES and len(node.args) == 1 and isinstance(node.args[0], ast.List):
                return number(SERIES[name]([scalar(v) for v in node.args[0].elts]))
            if name in SCALAR:
                args = [scalar(a) for a in node.args]
                if name == "round" and len(args) == 2 and args[1].is_integer() and abs(args[1]) <= 15:
                    return number(round(args[0], int(args[1])))
                return number(SCALAR[name](*args))
        raise ValueError("unsupported expression")

    for line in tree.body[:-1]:
        if not (isinstance(line, ast.Assign) and len(line.targets) == 1
                and isinstance(line.targets[0], ast.Name)):
            raise ValueError("expected scalar assignment")
        name = line.targets[0].id
        if name in SCALAR or name in SERIES or name in ("print", "pi", "e"):
            raise ValueError("reserved name")
        variables[name] = scalar(line.value)
    last = tree.body[-1]
    if not (isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
            and isinstance(last.value.func, ast.Name) and last.value.func.id == "print"
            and not last.value.keywords and 1 <= len(last.value.args) <= 32):
        raise ValueError("end the script with print")
    # Limit cross-platform libm noise. Preserve order and reject NaN and overflow.
    result = [float(format(scalar(arg), ".12g")) for arg in last.value.args]
    return json.dumps(result, allow_nan=False, separators=(",", ":")).encode("ascii")


def serve(path):
    import os
    import socket
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(path)
        os.chmod(path, 0o660)
        listener.listen(4)
        while True:
            client, _ = listener.accept()
            with client:
                client.settimeout(3)
                try:
                    with client.makefile("rb") as source:
                        result = calculate(source.read(1501))
                    client.sendall(b"OK\n" + result)
                except Exception:
                    # Explicit rejection frame distinguishes invalid scripts from worker death.
                    # Never log the program or data.
                    try:
                        client.sendall(b"ERR\n")
                    except OSError:
                        pass
                    continue


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--socket":
        serve(sys.argv[2])
    elif len(sys.argv) == 1:
        sys.stdout.buffer.write(calculate(sys.stdin.buffer.read(1501)))
    else:
        sys.exit("Expected a script on stdin or --socket PATH")
