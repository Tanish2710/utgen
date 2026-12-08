"""Mutation engine: make small, realistic bugs in Python code by editing its syntax tree.

A "mutant" is a copy of the program with ONE small change (e.g. `<` -> `<=`). A good test suite
"kills" a mutant: at least one test fails on it. Mutation score = killed / total. It measures whether
tests would actually catch bugs, which line coverage alone does not.
"""
import ast, copy, random

SWAPS = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult,
    ast.Div: ast.Mult, ast.Mod: ast.FloorDiv, ast.Pow: ast.Mult,
    ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In,
    ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.And: ast.Or, ast.Or: ast.And,
}
SYMBOL = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.Div: "/", ast.Mod: "%",
          ast.Pow: "**", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==",
          ast.NotEq: "!=", ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not",
          ast.And: "and", ast.Or: "or"}
NAME_SWAPS = {"min": "max", "max": "min", "any": "all", "all": "any", "True": "False", "False": "True"}


def _inside_functions(tree):
    """Only mutate code inside function bodies (not imports, not docstrings)."""
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = fn.body[1:] if (fn.body and isinstance(fn.body[0], ast.Expr)
                                    and isinstance(getattr(fn.body[0], "value", None), ast.Constant)) else fn.body
            for stmt in body:
                yield from ast.walk(stmt)


def mutation_points(tree):
    """Every place one mutation can be applied: (node index in walk order, kind, description)."""
    pts = []
    for node in _inside_functions(tree):
        ln = getattr(node, "lineno", None)
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and type(node.op) in SWAPS:
            pts.append((node, "op", f"line {ln}: `{SYMBOL[type(node.op)]}` -> `{SYMBOL[SWAPS[type(node.op)]]}`"))
        elif isinstance(node, ast.BoolOp):
            pts.append((node, "op", f"line {ln}: `{SYMBOL[type(node.op)]}` -> `{SYMBOL[SWAPS[type(node.op)]]}`"))
        elif isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                if type(op) in SWAPS:
                    pts.append((node, ("cmp", i), f"line {ln}: `{SYMBOL[type(op)]}` -> `{SYMBOL[SWAPS[type(op)]]}`"))
        elif isinstance(node, ast.Constant) and type(node.value) is int:
            pts.append((node, "int+1", f"line {ln}: `{node.value}` -> `{node.value + 1}`"))
            if node.value != 0:
                pts.append((node, "int-1", f"line {ln}: `{node.value}` -> `{node.value - 1}`"))
        elif isinstance(node, ast.Constant) and type(node.value) is bool:
            pts.append((node, "bool", f"line {ln}: `{node.value}` -> `{not node.value}`"))
        elif isinstance(node, ast.Name) and node.id in NAME_SWAPS and isinstance(node.ctx, ast.Load):
            pts.append((node, "name", f"line {ln}: `{node.id}` -> `{NAME_SWAPS[node.id]}`"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            pts.append((node, "drop_not", f"line {ln}: removed `not`"))
        elif isinstance(node, ast.If) and node.orelse == [] and len(node.body) >= 1:
            pts.append((node, "negate_if", f"line {ln}: `if` condition negated"))
        elif isinstance(node, (ast.Break, ast.Continue)):
            pts.append((node, "swap_jump", f"line {ln}: `{'break' if isinstance(node, ast.Break) else 'continue'}` swapped"))
        elif isinstance(node, ast.Return) and node.value is not None:
            pts.append((node, "return_none", f"line {ln}: returns None instead"))
    return pts


class _Apply(ast.NodeTransformer):
    def __init__(self, target_idx, kind):
        self.target_idx, self.kind, self.i = target_idx, kind, -1

    def generic_visit(self, node):
        return super().generic_visit(node)

    def visit(self, node):
        self.i += 1
        if self.i != self.target_idx:
            return super().visit(node)
        k = self.kind
        if k == "op":
            node.op = SWAPS[type(node.op)]()
        elif isinstance(k, tuple):
            node.ops[k[1]] = SWAPS[type(node.ops[k[1]])]()
        elif k == "int+1":
            node.value += 1
        elif k == "int-1":
            node.value -= 1
        elif k == "bool":
            node.value = not node.value
        elif k == "name":
            node.id = NAME_SWAPS[node.id]
        elif k == "drop_not":
            return node.operand
        elif k == "negate_if":
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
        elif k == "swap_jump":
            return ast.Continue() if isinstance(node, ast.Break) else ast.Break()
        elif k == "return_none":
            node.value = ast.Constant(value=None)
        return node


def generate_mutants(src: str, max_n=25, seed=0):
    """Return up to max_n (mutant_source, description) pairs, each with exactly one change."""
    tree = ast.parse(src)
    # NodeTransformer visits in a different order than ast.walk, so index by a fresh DFS order instead
    order = []

    class _Order(ast.NodeVisitor):
        def visit(self, node):
            order.append(node)
            super().visit(node)
    _Order().visit(tree)
    dfs_index = {id(n): i for i, n in enumerate(order)}
    pts = mutation_points(tree)
    rng = random.Random(seed)
    rng.shuffle(pts)
    out, seen = [], {ast.unparse(tree)}
    for node, kind, desc in pts:
        new_tree = _Apply(dfs_index[id(node)], kind).visit(copy.deepcopy(tree))
        try:
            ast.fix_missing_locations(new_tree)
            code = ast.unparse(new_tree)
            compile(code, "mutant.py", "exec")
        except Exception:  # noqa: BLE001 - skip mutations that produce invalid code
            continue
        if code not in seen:
            seen.add(code)
            out.append((code, desc))
        if len(out) >= max_n:
            break
    return out
