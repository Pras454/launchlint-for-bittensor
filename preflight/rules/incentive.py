"""Incentive rules (INC): validator weight-setting hygiene.

Heuristic pattern checks over validator code. Messages say a pattern
was "not found" rather than claiming the subnet is certainly broken,
and severity is capped at high: only a live run can prove incentive
behaviour, which this static checker deliberately does not claim.
"""
import ast
import math
import os
import re

from ..models import Finding

CAT = "incentive"


def _validator_files(ctx):
    files = [f for f in ctx.py_files if "validator" in os.path.basename(f.rel_path).lower()]
    return files or ctx.py_files


def _code_search(files, pattern):
    regex = re.compile(pattern)
    for f in files:
        for idx, line in enumerate(f.code_lines, start=1):
            if regex.search(line):
                yield f, idx


_FINITE_GUARDS = {"isfinite", "isnan", "isinf", "nan_to_num"}


def _call_name(node):
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _is_example_or_mock(f):
    parts = [p.lower() for p in f.rel_path.replace("\\", "/").split("/")]
    return any(p in ("examples", "example", "mock", "mocks") for p in parts) \
        or "mock" in parts[-1]


def _number_literal_value(node):
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) \
            and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return sign * node.value
    return None


def _finite_number_literal(node):
    value = _number_literal_value(node)
    return value is not None and math.isfinite(value)


def _is_zero_literal(node):
    return _number_literal_value(node) == 0


def _is_nonnegative_guard(call):
    """True for a call that floors values at zero (INC014 guard).

    relu(...) always floors at zero. clamp/clip count only with a
    zero lower bound -- clamp(max=1.0) is a ceiling, not a floor.
    maximum/fmax and the builtin max count with a literal 0 among
    their positional arguments (max(0.0, score) per element, or
    np.maximum(scores, 0) vectorised).
    """
    name = _call_name(call)
    if name == "relu":
        return True
    if name in ("clamp", "clip"):
        if len(call.args) >= 2 and _is_zero_literal(call.args[1]):
            return True
        lower_bounds = ("min",) if name == "clamp" else ("a_min", "min")
        return any(kw.arg in lower_bounds and _is_zero_literal(kw.value)
                   for kw in call.keywords)
    if name in ("maximum", "fmax", "max"):
        return any(_is_zero_literal(arg) for arg in call.args)
    return False


def _weights_arg(call):
    for kw in call.keywords:
        if kw.arg in ("weights", "weight"):
            return kw.value
    # Positional layouts seen in validator code: set_weights(uids,
    # weights) and set_weights(netuid, uids, weights).
    if len(call.args) == 2:
        return call.args[1]
    if len(call.args) >= 3:
        return call.args[2]
    return None


def _is_finite_literal_weights(node):
    return isinstance(node, (ast.List, ast.Tuple)) and all(
        _finite_number_literal(elt) for elt in node.elts)


def _is_nonnegative_literal_weights(node):
    if not isinstance(node, (ast.List, ast.Tuple)):
        return False
    values = [_number_literal_value(elt) for elt in node.elts]
    return all(v is not None and math.isfinite(v) and v >= 0
               for v in values)


def _is_positive_literal_weights(node):
    if not isinstance(node, (ast.List, ast.Tuple)):
        return False
    values = [_number_literal_value(elt) for elt in node.elts]
    return all(v is not None and math.isfinite(v) for v in values) \
        and any(v > 0 for v in values)


def _has_zero_total_guard(tree):
    """True for an explicit total-positive check (INC015 guard).

    Recognised: a comparison of a sum/any/max call against literal
    0 (either operand order), ``not weights.any()``, a softmax call
    (total is 1 by construction), and the same comparison through a
    variable assigned from a sum/any/max call in the same file
    (``total = sum(scores); if total <= 0: ...``). An epsilon in a
    denominator (``weights / (weights.sum() + 1e-9)``) is NOT a
    guard: it prevents NaN but still sends the all-zero vector.
    """
    total_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) \
                and _call_name(node.value) in ("sum", "any", "max"):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    total_names.add(target.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) == "softmax":
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) \
                and isinstance(node.operand, ast.Call) \
                and _call_name(node.operand) == "any":
            return True
        if isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            has_zero = any(_is_zero_literal(op) for op in operands)
            has_total = any(
                (isinstance(op, ast.Call)
                 and _call_name(op) in ("sum", "any", "max"))
                or (isinstance(op, ast.Name) and op.id in total_names)
                for op in operands)
            if has_zero and has_total:
                return True
    return False


def _uids_arg(call):
    for kw in call.keywords:
        if kw.arg in ("uids", "uid"):
            return kw.value
    if len(call.args) == 2:
        return call.args[0]
    if len(call.args) >= 3:
        return call.args[1]
    return None


def _is_length_matched_literal(call):
    uids = _uids_arg(call)
    weights = _weights_arg(call)
    return isinstance(uids, (ast.List, ast.Tuple)) \
        and isinstance(weights, (ast.List, ast.Tuple)) \
        and len(uids.elts) == len(weights.elts)


def _is_length_expr(node):
    """len(x), x.shape[0], or x.size(0) -- a sequence-length value."""
    if isinstance(node, ast.Call) and _call_name(node) == "len":
        return True
    if isinstance(node, ast.Subscript) \
            and isinstance(node.value, ast.Attribute) \
            and node.value.attr == "shape" \
            and _number_literal_value(node.slice) == 0:
        return True
    return isinstance(node, ast.Call) \
        and isinstance(node.func, ast.Attribute) \
        and node.func.attr == "size" \
        and bool(node.args) and _number_literal_value(node.args[0]) == 0


def _has_length_guard(tree):
    """True for an explicit UID/weight length guard (INC016 guard).

    Recognised: an Eq/NotEq comparison between two length
    expressions (``len(uids) == len(weights)``, ``.shape[0]`` /
    ``.size(0)`` allowed on either side), ``zip(..., strict=True)``
    pairing, and length-guaranteeing construction -- ``zeros`` /
    ``ones`` / ``empty`` / ``full`` sized by ``len(...)``, or
    ``range`` / ``arange`` over ``len(...)`` / ``.shape[0]`` (UIDs
    derived from the weight length, or vice versa). Comparing
    ``len(...)`` against a numeric literal alone is NOT a guard:
    that checks emptiness or a fixed size, not pair equality.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            for op, left, right in zip(node.ops, operands, operands[1:]):
                if isinstance(op, (ast.Eq, ast.NotEq)) \
                        and _is_length_expr(left) \
                        and _is_length_expr(right):
                    return True
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name == "zip" and any(
                    kw.arg == "strict"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords):
                return True
            if name in ("zeros", "ones", "empty", "full") and any(
                    isinstance(arg, ast.Call)
                    and _call_name(arg) == "len"
                    for arg in node.args):
                return True
            if name in ("range", "arange") and any(
                    _is_length_expr(arg) for arg in node.args):
                return True
    return False


def _is_set_call(node):
    return isinstance(node, ast.Call) and _call_name(node) == "set"


def _is_len_of_set(node):
    return isinstance(node, ast.Call) and _call_name(node) == "len" \
        and bool(node.args) and _is_set_call(node.args[0])


def _is_len_call(node):
    return isinstance(node, ast.Call) and _call_name(node) == "len" \
        and bool(node.args) and not _is_set_call(node.args[0])


def _is_unique_literal_uids(node):
    if not isinstance(node, (ast.List, ast.Tuple, ast.Set)) or not node.elts:
        return False
    values = []
    for elt in node.elts:
        if not isinstance(elt, ast.Constant) \
                or isinstance(elt.value, bool) \
                or not isinstance(elt.value, (int, str)):
            return False
        values.append(elt.value)
    return len(set(values)) == len(values)


def _has_uniqueness_guard(tree):
    """True for an explicit duplicate-UID guard (INC017 guard).

    Recognised: a comparison between ``len(set(uids))`` and
    ``len(uids)`` (Eq/NotEq, or ``<``/``>`` duplicate detection,
    either operand order), explicit dedup -- ``dict.fromkeys(...)``,
    ``list(set(...))`` / ``sorted(set(...))`` / ``tuple(set(...))``,
    or a bare ``set(...)`` assigned as a value -- and UID
    construction from ``range``/``arange`` (unique by construction,
    recognised when wrapped in list/tuple/sorted or assigned).
    Deduplicating the weight/score vector itself
    (``list(set(weights))``) is NOT a UID guard -- that is the
    INC026 misalignment, not duplicate-UID protection.
    Comments and string literals do not count (AST, not text).
    """
    def dedup_source_is_weightish(call):
        return bool(call.args) and _is_weightish_expr(call.args[0])

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            for op, left, right in zip(node.ops, operands, operands[1:]):
                if isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.Gt)) \
                        and ((_is_len_of_set(left) and _is_len_call(right)
                              and not dedup_source_is_weightish(
                                  left.args[0]))
                             or (_is_len_call(left)
                                 and _is_len_of_set(right)
                                 and not dedup_source_is_weightish(
                                     right.args[0]))):
                    return True
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name == "fromkeys" \
                    and not dedup_source_is_weightish(node):
                return True
            if name in ("list", "tuple", "sorted") and node.args \
                    and ((_is_set_call(node.args[0])
                          and not dedup_source_is_weightish(
                              node.args[0]))
                         or (isinstance(node.args[0], ast.Call)
                             and _call_name(node.args[0])
                             in ("range", "arange"))):
                return True
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            if (_is_set_call(value)
                    and not dedup_source_is_weightish(value)) \
                    or (isinstance(value, ast.Call)
                        and _call_name(value)
                        in ("range", "arange")):
                return True
    return False


def _is_subnet_size(node):
    """metagraph.n / n_neurons / num_neurons / len(metagraph.uids)."""
    if isinstance(node, ast.Attribute):
        return node.attr in ("n", "n_neurons", "num_neurons")
    if isinstance(node, ast.Name):
        return node.id in ("n_neurons", "num_neurons")
    return isinstance(node, ast.Call) and _call_name(node) == "len" \
        and bool(node.args) \
        and isinstance(node.args[0], ast.Attribute) \
        and node.args[0].attr == "uids"


def _compare_bounds(node):
    """Range bounds one Compare establishes, as a set of labels.

    ``lower``/``upper`` are the good forms (``0 <= u``, ``u >= 0``,
    ``u < metagraph.n``, ``metagraph.n > u``); ``lower_bad`` /
    ``upper_bad`` are the detection forms (``u < 0``,
    ``u >= metagraph.n``). A chained compare can yield both.
    """
    bounds = set()
    operands = [node.left] + list(node.comparators)
    for op, left, right in zip(node.ops, operands, operands[1:]):
        if _is_zero_literal(left) and isinstance(op, ast.LtE):
            bounds.add("lower")
        if _is_zero_literal(right) and isinstance(op, ast.GtE):
            bounds.add("lower")
        if _is_subnet_size(right) and isinstance(op, ast.Lt):
            bounds.add("upper")
        if _is_subnet_size(left) and isinstance(op, ast.Gt):
            bounds.add("upper")
        if _is_zero_literal(right) and isinstance(op, ast.Lt):
            bounds.add("lower_bad")
        if _is_zero_literal(left) and isinstance(op, ast.Gt):
            bounds.add("lower_bad")
        if _is_subnet_size(right) and isinstance(op, ast.GtE):
            bounds.add("upper_bad")
        if _is_subnet_size(left) and isinstance(op, ast.LtE):
            bounds.add("upper_bad")
    return bounds


def _expr_bounds(node, mode):
    """Bounds an expression establishes under ``and``/``or`` logic.

    Good bounds only combine under ``and`` (``u >= 0 and
    u < metagraph.n``, also inside ``all(...)`` generators and
    comprehension filters); bad-detection bounds only combine
    under ``or`` (``u < 0 or u >= metagraph.n``, inside
    ``any(...)``). Mixing the modes does not count.
    """
    if isinstance(node, ast.Compare):
        return _compare_bounds(node)
    if isinstance(node, ast.BoolOp):
        want = "and" if isinstance(node.op, ast.And) else "or"
        if want != mode:
            return set()
        bounds = set()
        for value in node.values:
            bounds |= _expr_bounds(value, mode)
        return bounds
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _expr_bounds(node.operand, mode)
    if isinstance(node, ast.Call) and _call_name(node) in ("all", "any") \
            and node.args:
        gen = node.args[0]
        if isinstance(gen, ast.GeneratorExp):
            bounds = set()
            for comp in gen.generators:
                for cond in comp.ifs:
                    bounds |= _expr_bounds(cond, mode)
            bounds |= _expr_bounds(gen.elt, mode)
            return bounds
    return set()


def _is_metagraph_uids(node):
    return isinstance(node, ast.Attribute) and node.attr == "uids"


def _has_range_guard(tree):
    """True for an explicit UID range guard (INC018 guard).

    Recognised: a two-bound check ``0 <= u < metagraph.n`` (either
    operand order, ``all(...)``/``any(...)`` detection forms,
    comprehension filtering, or ``min(uids) >= 0`` together with
    ``max(uids) < metagraph.n``), and range-guaranteeing
    construction -- ``range``/``arange`` over the subnet size, or
    a UID list derived directly from ``metagraph.uids``. A
    one-bound check alone does NOT count (negative UIDs and
    UIDs >= n are both real), and neither does clamping UIDs,
    which silently redirects weight to an edge neuron instead of
    checking. Comments and string literals do not count.
    """
    min_lower = False
    max_upper = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.BoolOp, ast.Compare)):
            if {"lower", "upper"} <= _expr_bounds(node, "and"):
                return True
            if {"lower_bad", "upper_bad"} <= _expr_bounds(node, "or"):
                return True
        if isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            for op, left, right in zip(node.ops, operands, operands[1:]):
                if isinstance(left, ast.Call) \
                        and _call_name(left) == "min" \
                        and isinstance(op, ast.GtE) \
                        and _is_zero_literal(right):
                    min_lower = True
                if isinstance(left, ast.Call) \
                        and _call_name(left) == "max" \
                        and isinstance(op, ast.Lt) \
                        and _is_subnet_size(right):
                    max_upper = True
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in ("range", "arange") and any(
                    _is_subnet_size(arg) for arg in node.args):
                return True
            if name in ("list", "tuple", "sorted", "set") and node.args \
                    and _is_metagraph_uids(node.args[0]):
                return True
        if isinstance(node, (ast.Assign, ast.AnnAssign)) \
                and _is_metagraph_uids(node.value):
            return True
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)) \
                and any(_is_metagraph_uids(gen.iter)
                        for gen in node.generators):
            return True
    return min_lower and max_upper


def _is_nonnegative_literal_uids(node):
    if not isinstance(node, (ast.List, ast.Tuple, ast.Set)) or not node.elts:
        return False
    values = [_number_literal_value(elt) for elt in node.elts]
    return all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
               for v in values)


_FLOAT_RISK_TOKENS = {"score", "scores", "weight", "weights",
                      "value", "values", "reward", "rewards"}
_INT_DTYPE_NAMES = {"int", "int32", "int64", "intp", "integer",
                    "long", "Integral"}
_FLOAT_DTYPE_NAMES = {"float", "float32", "float64", "double"}
_INT_GUARANTEEING_CALLS = {"range", "enumerate", "argsort",
                           "argpartition", "nonzero", "where",
                           "keys"}


def _name_tokens(name):
    return set(name.lower().split("_"))


def _is_float_risk_name(name):
    return bool(_name_tokens(name) & _FLOAT_RISK_TOKENS)


def _dtype_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return ""


def _call_dtype(call):
    for kw in call.keywords:
        if kw.arg == "dtype":
            return _dtype_name(kw.value)
    return ""


def _assignments(tree):
    """name -> assigned value exprs (one-step local tracking)."""
    result = {}
    for node in ast.walk(tree):
        targets, value = [], None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) \
                and node.value is not None:
            targets, value = [node.target], node.value
        for target in targets:
            if isinstance(target, ast.Name):
                result.setdefault(target.id, []).append(value)
    return result


def _is_float_risk_expr(node, assignments, seen=frozenset()):
    """True when a UID expression provably comes from a float source.

    Narrow on purpose (INC019): topk ``.values`` / score-named
    ``.tolist()``, ``float(...)``, float literals in the UID list,
    true division, explicit float dtype construction, ``linspace``,
    float-step ``arange``, and ``read_csv`` chains. Unknown-origin
    UIDs and integer-guaranteeing sources (``.indices``,
    ``metagraph.uids``, ``argsort``/``argpartition``/``nonzero``/``where`` indices,
    ``range``, ``enumerate``, dict ``keys``) are NOT flagged, so a
    legitimate int UID list with no ``int()`` anywhere stays clean.
    ``round(...)`` over a float source stays float-risk.
    """
    if node is None:
        return False
    if isinstance(node, ast.Name):
        if node.id in seen:
            return False
        if any(_is_float_risk_expr(value, assignments,
                                   seen | {node.id})
               for value in assignments.get(node.id, [])):
            return True
        return _is_float_risk_name(node.id) \
            and node.id not in assignments
    if isinstance(node, ast.Attribute):
        if node.attr == "values":
            return True
        if node.attr in ("indices", "uids"):
            return False
        return _is_float_risk_expr(node.value, assignments, seen)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return any(
            isinstance(_number_literal_value(elt), float)
            or _is_float_risk_expr(elt, assignments, seen)
            for elt in node.elts)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Div):
            return True
        return _is_float_risk_expr(node.left, assignments, seen) \
            or _is_float_risk_expr(node.right, assignments, seen)
    if isinstance(node, ast.IfExp):
        return _is_float_risk_expr(node.body, assignments, seen) \
            or _is_float_risk_expr(node.orelse, assignments, seen)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        if isinstance(node.elt, ast.Call) \
                and _call_name(node.elt) == "int":
            return False
        if _is_float_risk_expr(node.elt, assignments, seen):
            return True
        return any(_is_float_risk_expr(gen.iter, assignments, seen)
                   for gen in node.generators)
    if isinstance(node, ast.Call):
        name = _call_name(node)
        if name in _INT_GUARANTEEING_CALLS:
            return False
        if name == "float":
            return True
        if name == "map" and node.args:
            return _dtype_name(node.args[0]) == "float"
        if name in ("astype", "to"):
            dtype = _dtype_name(node.args[0]) if node.args \
                else _call_dtype(node)
            if dtype in _INT_DTYPE_NAMES:
                return False
            if dtype in _FLOAT_DTYPE_NAMES:
                return True
        if name == "long":
            return False
        if name == "linspace":
            return True
        if name == "arange":
            return any(isinstance(_number_literal_value(arg), float)
                       for arg in node.args)
        if name in ("array", "asarray", "tensor", "from_numpy"):
            dtype = _call_dtype(node)
            if dtype in _FLOAT_DTYPE_NAMES:
                return True
            if dtype in _INT_DTYPE_NAMES:
                return False
        if name == "read_csv":
            return True
        if name in ("tolist", "to_numpy", "numpy"):
            receiver = node.func.value \
                if isinstance(node.func, ast.Attribute) else None
            if receiver is None:
                return False
            if isinstance(receiver, ast.Attribute) \
                    and receiver.attr in ("indices", "uids"):
                return False
            if isinstance(receiver, ast.Call) \
                    and _call_name(receiver) in _INT_GUARANTEEING_CALLS:
                return False
            return _is_float_risk_expr(receiver, assignments, seen)
        if name in ("list", "tuple", "sorted", "set") and node.args:
            return _is_float_risk_expr(node.args[0], assignments, seen)
        if name == "round" and node.args:
            return _is_float_risk_expr(node.args[0], assignments, seen)
        # Any other call chained on a float-risk receiver, e.g.
        # scores.topk(k).values handled above, df["uid"].astype(...)
        # handled above; a plain helper call stays unknown-origin.
        if isinstance(node.func, ast.Attribute):
            return _is_float_risk_expr(node.func.value,
                                       assignments, seen) \
                and name not in ("indices", "uids")
        return False
    if isinstance(node, ast.Subscript):
        return _is_float_risk_expr(node.value, assignments, seen)
    return False


def _is_int_type_expr(node):
    if isinstance(node, ast.Tuple):
        return any(_is_int_type_expr(elt) for elt in node.elts)
    return _dtype_name(node) in _INT_DTYPE_NAMES


def _has_int_uid_guard(tree):
    """True for explicit UID integer conversion/validation (INC019).

    Recognised repo-wide: ``[int(u) for u in ...]`` (any
    comprehension element conversion), ``map(int, ...)``,
    ``int(<uid-named>)``, ``.astype(int)`` / ``.long()`` /
    ``.to(torch.int64)``, integer-dtype ``tensor``/``asarray``
    construction, ``isinstance(u, int)`` / ``numbers.Integral``
    validation, ``np.issubdtype(..., np.integer)``, and
    ``float(u).is_integer()``. ``round(u)`` alone does NOT count
    (round over a float stays float), and neither do range,
    uniqueness, or length checks (INC016-INC018). Comments and
    string literals do not count.
    """
    for node in ast.walk(tree):
        if isinstance(node, (ast.ListComp, ast.SetComp,
                             ast.GeneratorExp)):
            for sub in ast.walk(node.elt):
                if isinstance(sub, ast.Call) \
                        and _call_name(sub) == "int":
                    return True
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name == "map" and node.args \
                and _dtype_name(node.args[0]) == "int":
            return True
        if name == "int" and node.args \
                and isinstance(node.args[0], ast.Name) \
                and "uid" in node.args[0].id.lower():
            return True
        if name in ("astype", "to"):
            dtype = _dtype_name(node.args[0]) if node.args \
                else _call_dtype(node)
            if dtype in _INT_DTYPE_NAMES:
                return True
        if name == "long":
            return True
        if name in ("tensor", "asarray", "array") \
                and _call_dtype(node) in _INT_DTYPE_NAMES:
            return True
        if name == "isinstance" and len(node.args) >= 2 \
                and _is_int_type_expr(node.args[1]):
            return True
        if name == "issubdtype" and len(node.args) >= 2 \
                and _is_int_type_expr(node.args[1]):
            return True
        if name == "is_integer":
            return True
    return False


def _netuid_arg(call):
    for kw in call.keywords:
        if kw.arg == "netuid":
            return kw.value
    return call.args[0] if call.args else None


def _scope_nodes(scope):
    """Nodes in scope, not descending into nested function/class."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _classify_netuid(node, assignments, seen=frozenset()):
    """('literal', value) / ('config', None) / ('unknown', None).

    Config means an attribute ending in ``.netuid``
    (``config.netuid``, ``self.config.netuid``, ``self.netuid``,
    ``args.netuid``) or a ``NETUID``/``SUBNET_ID`` constant name.
    A plain name is resolved one step through local assignments.
    Calls (``int(os.getenv(...))``), subscripts, binops, function
    parameters, and loop variables stay unknown and never fire.
    """
    if node is None:
        return ("unknown", None)
    value = _number_literal_value(node)
    if isinstance(value, int) and not isinstance(value, bool):
        return ("literal", value)
    if isinstance(node, ast.Attribute) and node.attr == "netuid":
        return ("config", None)
    if isinstance(node, ast.Name):
        if node.id in ("NETUID", "SUBNET_ID"):
            return ("config", None)
        if node.id in seen:
            return ("unknown", None)
        kinds = [_classify_netuid(value, assignments,
                                  seen | {node.id})
                 for value in assignments.get(node.id, [])]
        known = [k for k in kinds if k[0] != "unknown"]
        if known and all(k == known[0] for k in known):
            return known[0]
        return ("unknown", None)
    return ("unknown", None)


def _netuid_references(nodes, assignments, attribute_only=False):
    """Classified reference netuids: metagraph(...) calls and
    assignments to a netuid variable/attribute."""
    refs = []
    for node in nodes:
        if isinstance(node, ast.Call) \
                and _call_name(node) == "metagraph":
            kind = _classify_netuid(_netuid_arg(node), assignments)
            if kind[0] != "unknown":
                refs.append(kind)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) \
                and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            if any((getattr(t, "attr", "") if attribute_only
                    else getattr(t, "id", getattr(t, "attr", "")))
                   in ("netuid", "subnet_id") for t in targets):
                kind = _classify_netuid(node.value, assignments)
                if kind[0] != "unknown":
                    refs.append(kind)
    return refs


def _netuid_equality_suppressed(nodes, target_value, assignments):
    """True for an explicit Eq check tying the literal target to
    a config/reference netuid in the same scope, e.g.
    ``assert config.netuid == 7`` before ``set_weights(netuid=7)``.
    An Eq against a different literal proves the mismatch and
    does not suppress."""
    for node in nodes:
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left] + list(node.comparators)
        for op, left, right in zip(node.ops, operands, operands[1:]):
            if not isinstance(op, ast.Eq):
                continue
            for lit_side, other in ((left, right), (right, left)):
                if _classify_netuid(lit_side, assignments) \
                        == ("literal", target_value) \
                        and (_classify_netuid(other, assignments)[0]
                             == "config"
                             or getattr(other, "id",
                                        getattr(other, "attr", ""))
                             in ("netuid", "subnet_id")):
                    return True
    return False


def _inc020_mismatch_lines(tree):
    """Lines of set_weights calls whose literal netuid provably
    differs from the metagraph/config netuid in the same scope.

    Narrow on purpose: only a literal target against a different
    literal reference, or a literal target against a
    config/constant reference, fires. Unknown-origin netuids
    (env, parameter, multi-subnet loop variable), the same
    variable at both sites, and multi-subnet code split per
    class/function are not flagged. References and equality
    checks in an enclosing class count for its methods (e.g.
    ``self.netuid = config.netuid`` in ``__init__``).
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    module_assignments = {}
    for node in _scope_nodes(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    module_assignments.setdefault(
                        target.id, []).append(node.value)
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) \
                or _call_name(node) != "set_weights":
            continue
        scope = None
        enclosing_class = None
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if scope is None and isinstance(
                    ancestor, (ast.FunctionDef,
                               ast.AsyncFunctionDef)):
                scope = ancestor
            if enclosing_class is None \
                    and isinstance(ancestor, ast.ClassDef):
                enclosing_class = ancestor
            if isinstance(ancestor, ast.Module):
                if scope is None:
                    scope = enclosing_class or ancestor
                break
        scope_nodes = list(_scope_nodes(scope))
        assignments = dict(module_assignments)
        for name, values in _assignments_from(scope_nodes).items():
            assignments[name] = values
        target = _classify_netuid(_netuid_arg(node), assignments)
        if target[0] != "literal":
            continue
        refs = _netuid_references(scope_nodes, assignments)
        suppress_nodes = scope_nodes
        if enclosing_class is not None \
                and enclosing_class is not scope:
            class_nodes = []
            stack = list(ast.iter_child_nodes(enclosing_class))
            while stack:
                child = stack.pop()
                if isinstance(child, ast.ClassDef):
                    continue
                class_nodes.append(child)
                stack.extend(ast.iter_child_nodes(child))
            refs += _netuid_references(class_nodes, assignments,
                                       attribute_only=True)
            suppress_nodes = scope_nodes + class_nodes
        mismatch = any(
            ref[0] == "config"
            or (ref[0] == "literal" and ref[1] != target[1])
            for ref in refs)
        if mismatch and not _netuid_equality_suppressed(
                suppress_nodes, target[1], assignments):
            lines.append(node.lineno)
    return lines


_UID_TARGET_RE = re.compile(
    r"^(?:uid|miner|neuron)(?:_?\d+|_.+)?$"
    r"|^(?:.+_)?(?:uid|miner|neuron)(?:_?\d+)?$")


def _target_names(target):
    if isinstance(target, ast.Name):
        return {target.id}
    names = set()
    for child in ast.iter_child_nodes(target):
        names |= _target_names(child)
    return names


def _iterable_is_uid_source(node):
    """True for uids/miner_uids names/attributes, zip(...) or
    .items() over scores/weights/uids, enumerate(...) of those."""
    if isinstance(node, ast.Name):
        return node.id.endswith("uids")
    if isinstance(node, ast.Attribute):
        return node.attr.endswith("uids")
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) \
                and node.func.attr == "items":
            base = node.func.value
            base_name = base.id if isinstance(base, ast.Name) else \
                base.attr if isinstance(base, ast.Attribute) else ""
            return any(k in base_name
                       for k in ("score", "weight", "uid"))
        name = _call_name(node)
        if name in ("zip", "enumerate"):
            return any(_iterable_is_uid_source(arg)
                       or (isinstance(arg, (ast.Name, ast.Attribute))
                           and any(k in (arg.id if isinstance(
                               arg, ast.Name) else arg.attr)
                               for k in ("score", "weight")))
                       for arg in node.args)
    return False


def _inc021_per_uid_lines(tree):
    """Lines of set_weights calls proven per-UID (INC021).

    A call fires only when it sits lexically in a For/AsyncFor over
    UIDs/miners/scores (UID-like target name, or a uids/scores
    iterable) AND its uids argument is a one-element list/tuple
    holding that loop variable (``uids=[uid]``). Epoch ``while``
    loops, retry/multi-subnet/chunking loops with a full-vector or
    slice argument, and one-element literal iterables never fire.
    An unconditional break/return immediately after the statement
    containing the call in the same block suppresses it (the loop
    provably stops on the first iteration); a break only counts
    when it exits the per-UID loop itself, a return always counts.
    Nested function/class bodies start with no enclosing loop.
    """
    lines = []

    def visit(node, loops, exit_after):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef, ast.Lambda)):
            for child in ast.iter_child_nodes(node):
                visit(child, [], None)
            return
        if isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            uids = _uids_arg(node)
            if isinstance(uids, (ast.List, ast.Tuple)) \
                    and len(uids.elts) == 1 \
                    and isinstance(uids.elts[0], ast.Name):
                var = uids.elts[0].id
                for loop_node, names, per_uid in loops:
                    if per_uid and var in names:
                        if exit_after == "return" or (
                                exit_after is not None
                                and exit_after[1] is loop_node):
                            break
                        lines.append(node.lineno)
                        break
        if isinstance(node, (ast.For, ast.AsyncFor)):
            names = _target_names(node.target)
            single = isinstance(node.iter, (ast.List, ast.Tuple)) \
                and len(node.iter.elts) == 1
            per_uid = not single and (
                any(_UID_TARGET_RE.match(n) and not n.endswith("uids")
                    for n in names)
                or _iterable_is_uid_source(node.iter))
            visit(node.iter, loops, None)
            visit_block(node.body, loops + [(node, names, per_uid)])
            visit_block(node.orelse, loops)
            return
        if isinstance(node, ast.While):
            visit(node.test, loops, None)
            visit_block(node.body, loops + [(node, set(), False)])
            visit_block(node.orelse, loops)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                visit(child, loops, exit_after)
            else:
                visit(child, loops, exit_after)

    def visit_block(stmts, loops):
        for idx, stmt in enumerate(stmts):
            exit_after = None
            if idx + 1 < len(stmts):
                nxt = stmts[idx + 1]
                if isinstance(nxt, ast.Return):
                    exit_after = "return"
                elif isinstance(nxt, ast.Break) and loops:
                    exit_after = ("break", loops[-1][0])
            visit(stmt, loops, exit_after)

    visit_block(tree.body, [])
    return lines


_WEIGHT_TOKENS = {"weight", "weights", "score", "scores",
                  "reward", "rewards"}


def _is_weight_name(name):
    return bool(_name_tokens(name) & _WEIGHT_TOKENS)


def _is_weightish_expr(node):
    """Weight/score-named value, incl. scores.tolist() / weights[uid]."""
    if isinstance(node, ast.Name):
        return _is_weight_name(node.id)
    if isinstance(node, ast.Attribute):
        return _is_weight_name(node.attr) \
            or _is_weightish_expr(node.value)
    if isinstance(node, ast.Subscript):
        return _is_weightish_expr(node.value)
    if isinstance(node, ast.Call) \
            and isinstance(node.func, ast.Attribute):
        return _is_weightish_expr(node.func.value)
    return False


def _functional_sort_source(node, pair_names):
    """Source expr of sorted(x)/np.sort(x)/torch.sort(x), else None.

    Sorting uid/weight pairs -- sorted(zip(uids, weights)) or a
    name assigned from zip(...) -- returns None: the permutation
    is applied to both sides, so alignment is preserved.
    In-place x.sort() is not functional and returns None here.
    """
    if not isinstance(node, ast.Call) or not node.args:
        return None
    name = _call_name(node)
    if name == "sorted":
        source = node.args[0]
    elif name == "sort" and isinstance(node.func, ast.Attribute) \
            and isinstance(node.func.value, ast.Name) \
            and node.func.value.id in ("np", "numpy", "torch"):
        source = node.args[0]
    else:
        return None
    if isinstance(source, ast.Call) and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) and source.id in pair_names:
        return None
    return source


def _sorted_value_line(node, pair_names, target_name=None):
    """Line of a sort that produces this value, else None.

    Unwraps normalization/conversion wrappers and descending
    slices (np.sort(weights)[::-1], normalize(sorted(scores))).
    Fires only when the sorted source is weight/score-named or
    the value is assigned to a weight/score-named target, so
    sorting an unknown list for display stays clean.
    """
    if node is None:
        return None
    bin_values = _bin_source(node, pair_names)
    if bin_values is not None:
        # A bin call's reference is sorted by design
        # (np.searchsorted(np.sort(scores), scores) is
        # INC038); only sorted values inside it are
        # INC022 (np.digitize(np.sort(scores), bins)).
        return _sorted_value_line(bin_values, pair_names,
                                  target_name)
    source = _functional_sort_source(node, pair_names)
    if source is not None:
        # sorted(set(scores)) / sorted(dict.fromkeys(scores))
        # is still the sorted weight vector (INC022), deduped
        # or not; INC026 deliberately leaves it to INC022.
        inner = source
        while isinstance(inner, ast.Call) and _call_name(inner) in (
                "set", "frozenset", "fromkeys") and inner.args:
            inner = inner.args[0]
        # sorted(np.concatenate([scores_a, scores_b])) is
        # still the sorted weight vector (INC022), merged or
        # not; INC027 deliberately leaves it to INC022.
        segments = _merge_segments(inner, pair_names)
        merged_weightish = segments is not None and sum(
            1 for segment in segments
            if _is_weightish_expr(segment)) >= 2
        # sorted(np.tile(scores, 2)) is still the sorted
        # weight vector (INC022), repeated or not; INC028
        # deliberately leaves it to INC022.
        repeated = _repeat_source(inner, pair_names)
        repeated_weightish = repeated is not None \
            and _is_weightish_expr(repeated[0])
        # sorted(np.roll(scores, 1)) is still the sorted
        # weight vector (INC022), rolled or not; INC029
        # deliberately leaves it to INC022.
        rolled = _roll_source(inner, pair_names)
        rolled_weightish = rolled is not None \
            and _is_weightish_expr(rolled[0])
        # sorted(np.cumsum/cumprod/diff/gradient(scores)) is still the sorted
        # weight vector (INC022), transformed or not;
        # INC030/INC031/INC032/INC034 deliberately leave it to INC022.
        cumsum_weightish = _cum_weightish(inner, pair_names)
        # sorted(np.argsort(scores)) likewise stays INC022;
        # INC033 deliberately leaves it here. Sorting an
        # argpartition result likewise stays INC022; INC035
        # deliberately leaves it here. Sorting a partition
        # result likewise stays INC022; INC036 leaves it here.
        argsort_weightish = _argsort_weightish(inner, pair_names) \
            or _argpartition_weightish(inner, pair_names) \
            or _partition_weightish(inner, pair_names) \
                or _nonzero_weightish(inner, pair_names) or _bin_weightish(inner, pair_names) or _count_weightish(inner, pair_names) or _conv_weightish(inner, pair_names) or _interp_weightish(inner, pair_names) or _fft_weightish(inner, pair_names) or _dct_weightish(inner, pair_names) or _dst_weightish(inner, pair_names) or _hfft_weightish(inner, pair_names) or _dctn_weightish(inner, pair_names) or _fft2_weightish(inner, pair_names) or _fftn_weightish(inner, pair_names) or _hilbert_weightish(inner, pair_names) or _psd_weightish(inner, pair_names) or _csd_weightish(inner, pair_names) or _spec_weightish(inner, pair_names) or _detrend_weightish(inner, pair_names) or _filter_weightish(inner, pair_names) or _resample_weightish(inner, pair_names) or _decimate_weightish(inner, pair_names)
        if _is_weightish_expr(source) or _is_weightish_expr(inner) \
                or merged_weightish or repeated_weightish \
                or rolled_weightish or cumsum_weightish \
                or argsort_weightish \
                or (target_name and _is_weight_name(target_name)):
            return node.lineno
        return None
    if isinstance(node, ast.Attribute) and node.attr == "values":
        # torch.sort(weights).values is the sorted values.
        return _sorted_value_line(node.value, pair_names,
                                  target_name)
    if isinstance(node, (ast.ListComp, ast.SetComp)):
        # [w for w in sorted(scores) if w > 0] is still the
        # sorted vector (INC022), filtered or not.
        for part in [node.elt] + [g.iter for g in node.generators]:
            line = _sorted_value_line(part, pair_names,
                                      target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.Subscript, ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _sorted_value_line(child, pair_names,
                                          target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        for part in parts:
            line = _sorted_value_line(part, pair_names, target_name)
            if line is not None:
                return line
    return None


def _inc022_sorted_weight_lines(tree):
    """Sort lines whose sorted weights reach set_weights (INC022).

    Sorting the weight/score vector on its own -- weights =
    sorted(weights), np.sort(scores), weights.sort() -- permutes
    the values while the UID list keeps its order, so every
    weight lands on the wrong miner; all value guards
    (INC013-INC019) still pass because the multiset is unchanged.
    Narrow, flow-based trigger per scope, in source order: the
    sorted value must actually reach a set_weights weights
    argument (directly, or through assignments that reference
    the tainted name; reassignment to an unsorted value clears
    it, and sorting only for logging never taints). Sorting
    zip(uids, weights) pairs, applying one argsort permutation
    to both sides, and reordering UIDs by that same argsort
    while weights are sorted are deliberately not flagged.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Expr) and isinstance(
                node.value, ast.Call) \
                and _call_name(node.value) == "sort" \
                and isinstance(node.value.func, ast.Attribute) \
                and isinstance(node.value.func.value, ast.Name):
            events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted):
        pair_names = set()
        argsort_names = set()
        uid_permuted = set()
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                uids = _uids_arg(node)
                if isinstance(uids, ast.Name) \
                        and uids.id in uid_permuted:
                    continue
                if isinstance(uids, ast.Subscript) \
                        and isinstance(uids.slice, ast.Name) \
                        and uids.slice.id in argsort_names:
                    continue
                line = _sorted_value_line(weights, pair_names)
                if line is None and weights is not None:
                    for sub in ast.walk(weights):
                        if isinstance(sub, ast.Name) \
                                and sub.id in tainted:
                            line = tainted[sub.id]
                            break
                if line is not None:
                    lines.append(line)
                continue
            if isinstance(node, ast.Expr):  # in-place x.sort()
                receiver = node.value.func.value
                if _is_weight_name(receiver.id) \
                        and receiver.id not in pair_names:
                    tainted[receiver.id] = node.lineno
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            if isinstance(value, ast.Call) \
                    and _call_name(value) == "zip":
                pair_names.update(names)
            if isinstance(value, ast.Call) \
                    and _call_name(value) == "argsort":
                argsort_names.update(names)
            # Names read only by a reduction (sum/len/min/max)
            # do not carry the permutation into the result; a
            # name also read outside the reduction still does.
            referenced = set()
            stack = [value]
            while stack:
                sub = stack.pop()
                if isinstance(sub, ast.Call) and _call_name(sub) \
                        in ("sum", "len", "min", "max", "any", "all"):
                    continue
                if isinstance(sub, ast.Name):
                    referenced.add(sub.id)
                stack.extend(ast.iter_child_nodes(sub))
            if referenced & argsort_names:
                uid_permuted.update(
                    n for n in names if "uid" in n.lower())
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            for name in names:
                line = _sorted_value_line(value, pair_names, name)
                if line is None and not has_zip:
                    hits = [tainted[r] for r in referenced
                            if r in tainted]
                    line = min(hits) if hits else None
                if line is not None:
                    tainted[name] = line
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
        return lines

    lines = []
    module_tainted = {}
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, module_tainted)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            lines += run_scope(scope_events, dict(module_tainted))
    return lines



def _contains_weight_sort(node):
    return any(isinstance(sub, ast.Call)
               and _functional_sort_source(sub, set()) is not None
               for sub in ast.walk(node))


def _permutation_source(node, pair_names):
    """(source, kind) for a value permuted on its own, else None.

    kind is "reverse" for deterministic reversal (reversed(x),
    x[::-1], np.flip(x)) and "shuffle" for random permutation
    (random.sample(x, k), np.random.permutation(x)). Permuting
    uid/weight pairs -- reversed(zip(uids, weights)) or a name
    assigned from zip(...) -- returns None: both sides move
    together. A sorted source also returns None: descending
    sorted weights (sorted(weights)[::-1]) are INC022, and one
    misalignment should not draw two findings. In-place
    x.reverse()/random.shuffle(x) are not functional and return
    None here.
    """
    if isinstance(node, ast.Subscript) \
            and isinstance(node.slice, ast.Slice) \
            and _number_literal_value(node.slice.step) == -1:
        source, kind = node.value, "reverse"
    elif isinstance(node, ast.Call) and node.args:
        name = _call_name(node)
        module = node.func.value.id if isinstance(
            node.func, ast.Attribute) and isinstance(
            node.func.value, ast.Name) else None
        if name == "reversed" and isinstance(node.func, ast.Name):
            source, kind = node.args[0], "reverse"
        elif name in ("flip", "flipud") and module in (
                "np", "numpy", "torch"):
            source, kind = node.args[0], "reverse"
        elif name in ("sample", "permutation"):
            source, kind = node.args[0], "shuffle"
        else:
            return None
    else:
        return None
    if isinstance(source, ast.Call) and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) and source.id in pair_names:
        return None
    if _contains_weight_sort(source):
        return None
    return source, kind


def _permuted_value_line(node, pair_names, target_name=None):
    """(line, kind) of a shuffle/reverse producing this value.

    Unwraps normalization/conversion wrappers (list(reversed(
    weights)), normalize(weights[::-1])). Fires only when the
    permuted source is weight/score-named or the value is
    assigned to a weight/score-named target, so permuting an
    unknown list for display stays clean. A reduction wrapper
    (sum(reversed(weights))) carries no pairing and is clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all"):
        return None
    found = _permutation_source(node, pair_names)
    if found is not None:
        source, kind = found
        # Reversing np.cumsum/cumprod/diff/gradient(scores) is still the reversed
        # weight vector (INC023), transformed or not;
        # INC030/INC031/INC032/INC034 deliberately leave it to INC023.
        # Reversing np.argsort(scores) likewise stays INC023,
        # and reversing an argpartition result stays INC023;
        # INC035 deliberately leaves it here. Reversing a
        # partition result stays INC023; INC036 leaves it here.
        if _is_weightish_expr(source) \
                or _cum_weightish(source, pair_names) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)):
            return node.lineno, kind
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp)):
        for part in [node.elt] + [g.iter for g in node.generators]:
            hit = _permuted_value_line(part, pair_names,
                                       target_name)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.Subscript, ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                hit = _permuted_value_line(child, pair_names,
                                           target_name)
                if hit is not None:
                    return hit
        return None
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        for part in parts:
            hit = _permuted_value_line(part, pair_names,
                                       target_name)
            if hit is not None:
                return hit
    return None


def _is_uidish_expr(node):
    if isinstance(node, ast.Name):
        return "uid" in node.id.lower()
    if isinstance(node, ast.Attribute):
        return "uid" in node.attr.lower() \
            or _is_uidish_expr(node.value)
    if isinstance(node, ast.Subscript):
        return _is_uidish_expr(node.value)
    return False


def _is_reversed_uid_expr(node, uid_reversed):
    """UID list reversed as a whole (deterministic pairing kept
    only if the weights were reversed the same way)."""
    if node is None:
        return False
    if isinstance(node, ast.Name):
        return node.id in uid_reversed
    if isinstance(node, ast.Subscript) \
            and isinstance(node.slice, ast.Slice) \
            and _number_literal_value(node.slice.step) == -1:
        return _is_uidish_expr(node.value) or (
            isinstance(node.value, ast.Name)
            and node.value.id in uid_reversed)
    if isinstance(node, ast.Call) and node.args:
        if _call_name(node) == "reversed" \
                and isinstance(node.func, ast.Name):
            return _is_uidish_expr(node.args[0]) or (
                isinstance(node.args[0], ast.Name)
                and node.args[0].id in uid_reversed)
        return any(_is_reversed_uid_expr(arg, uid_reversed)
                   for arg in node.args)
    return False


def _inc023_permuted_weight_lines(tree):
    """Shuffle/reverse lines whose weights reach set_weights.

    Shuffling or reversing the weight/score vector on its own --
    random.shuffle(weights), weights.reverse(), weights[::-1],
    np.random.permutation(scores) -- permutes the values while
    the UID list keeps its order, so weights land on the wrong
    miners; like INC022's sort, every value guard still passes
    because the multiset is unchanged. Distinct from INC022
    (ordering by value; a descending sorted vector is that
    rule, not this one). Narrow, flow-based trigger per scope,
    in source order: the permuted value must actually reach a
    set_weights weights argument (reassignment to an unpermuted
    value clears it; permuting only for logging never taints).
    Permuting zip(uids, weights) pairs is not flagged, and a
    deterministic reversal of both sides (uids and weights
    each reversed) keeps the pairing and is not flagged --
    but shuffling both sides separately still is, because two
    independent shuffles do not apply the same permutation.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    def is_inplace_permutation(node):
        if not isinstance(node, ast.Expr) \
                or not isinstance(node.value, ast.Call):
            return False
        call = node.value
        if _call_name(call) == "reverse" \
                and isinstance(call.func, ast.Attribute) \
                and isinstance(call.func.value, ast.Name):
            return True
        return _call_name(call) == "shuffle" and bool(call.args) \
            and isinstance(call.args[0], ast.Name)

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif is_inplace_permutation(node):
            events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def combine(hits):
        """Earliest line; a shuffle anywhere dominates reversal,
        because reversing the UIDs cannot undo a shuffle."""
        if not hits:
            return None
        kind = "shuffle" if any(k == "shuffle" for _, k in hits) \
            else "reverse"
        return min(line for line, _ in hits), kind

    def run_scope(scope_events, tainted, uid_reversed, pair_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                hits = []
                direct = _permuted_value_line(weights, pair_names)
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[sub.id]
                             for sub in ast.walk(weights)
                             if isinstance(sub, ast.Name)
                             and sub.id in tainted]
                hit = combine(hits)
                if hit is None:
                    continue
                line, kind = hit
                if kind == "reverse" and _is_reversed_uid_expr(
                        _uids_arg(node), uid_reversed):
                    continue
                lines.append(line)
                continue
            if isinstance(node, ast.Expr):  # in-place permute
                call = node.value
                if _call_name(call) == "reverse":
                    receiver = call.func.value
                    if "uid" in receiver.id.lower():
                        uid_reversed.add(receiver.id)
                    if _is_weight_name(receiver.id) \
                            and receiver.id not in pair_names:
                        tainted[receiver.id] = (node.lineno,
                                                "reverse")
                else:  # shuffle(x)
                    target = call.args[0]
                    if _is_weight_name(target.id) \
                            and target.id not in pair_names:
                        tainted[target.id] = (node.lineno,
                                              "shuffle")
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            if isinstance(value, ast.Call) \
                    and _call_name(value) == "zip":
                pair_names.update(names)
            referenced = set()
            stack = [value]
            while stack:
                sub = stack.pop()
                if isinstance(sub, ast.Call) and _call_name(sub) \
                        in ("sum", "len", "min", "max", "any", "all"):
                    continue
                if isinstance(sub, ast.Name):
                    referenced.add(sub.id)
                stack.extend(ast.iter_child_nodes(sub))
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            for name in names:
                if _is_reversed_uid_expr(value, uid_reversed) \
                        and "uid" in name.lower():
                    uid_reversed.add(name)
                elif not isinstance(node, ast.AugAssign):
                    uid_reversed.discard(name)
                hits = []
                direct = _permuted_value_line(value, pair_names,
                                              name)
                if direct is not None:
                    hits.append(direct)
                if not has_zip:
                    hits += [tainted[r] for r in referenced
                             if r in tainted]
                hit = combine(hits)
                if hit is not None:
                    tainted[name] = hit
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, uid_reversed, pair_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(uid_reversed), set(pair_names))
    return lines


def _literal_int(node):
    value = _number_literal_value(node) if node is not None else None
    return value if isinstance(value, int) else None


def _slice_signature(slice_node):
    """Resize signature of a provably length-changing slice.

    Only literal bounds prove the resize: weights[1:] drops the
    head (every later weight shifts onto the previous miner),
    weights[:-1] / weights[:10] truncate, weights[::2]
    subsamples. Identity slices ([:], [0:], [::1]) and slices
    bounded by a computed length (weights[:len(uids)], the
    legitimate alignment truncation) return None, as does a
    -1 step (reversal is INC023). Non-literal bounds that do
    not prove a resize become "?" so a matching UID slice with
    the same proven bound still suppresses the finding.
    """
    if not isinstance(slice_node, ast.Slice):
        return None
    lower = _literal_int(slice_node.lower)
    upper = _literal_int(slice_node.upper)
    step = _literal_int(slice_node.step)
    if step == -1:
        return None
    if not ((lower is not None and lower != 0)
            or upper is not None
            or (step is not None and step != 1)):
        return None
    return ("slice",
            lower if lower is not None else
            (0 if slice_node.lower is None else "?"),
            upper if upper is not None else
            (None if slice_node.upper is None else "?"),
            step if step is not None else
            (1 if slice_node.step is None else "?"))


def _contains_sort_or_permutation(node):
    return _contains_weight_sort(node) or any(
        _permutation_source(sub, set()) is not None
        for sub in ast.walk(node))


def _resize_source(node, pair_names):
    """(source, signature) for a value resized on its own.

    Functional forms: a length-changing slice (weights[1:]),
    concatenation with a literal list/tuple ([0.0] + weights
    shifts every weight one miner later; weights + [0.0]
    appends an unpaired tail), np.append / np.delete, and
    np.concatenate with one literal side. Resizing uid/weight
    pairs (pairs[1:] from zip(...)) returns None, and so does
    resizing an already sorted/permuted vector
    (sorted(scores)[1:]): that misalignment is INC022/INC023,
    not a second finding here. In-place del/pop/insert are
    handled as mutation events, not here; list.append is the
    normal construction idiom and is deliberately not a
    resize signal.
    """
    if isinstance(node, ast.Subscript):
        signature = _slice_signature(node.slice)
        if signature is None:
            return None
        source = node.value
    elif isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Add):
        left, right = node.left, node.right
        if isinstance(left, (ast.List, ast.Tuple)) and left.elts \
                and not isinstance(right, (ast.List, ast.Tuple)):
            source, signature = right, ("prepend", len(left.elts))
        elif isinstance(right, (ast.List, ast.Tuple)) \
                and right.elts \
                and not isinstance(left, (ast.List, ast.Tuple)):
            source, signature = left, ("append", len(right.elts))
        else:
            return None
    elif isinstance(node, ast.Call) and node.args \
            and isinstance(node.func, ast.Attribute) \
            and isinstance(node.func.value, ast.Name) \
            and node.func.value.id in ("np", "numpy"):
        name = node.func.attr
        if name == "append":
            extra = node.args[1] if len(node.args) > 1 else None
            if isinstance(extra, (ast.List, ast.Tuple)):
                count = len(extra.elts)
            elif _number_literal_value(extra) is not None:
                count = 1
            else:
                # Appending a whole second vector
                # (np.append(weights, extra_weights)) is a
                # merge of two vectors, not a literal pad:
                # that is INC027, with its paired-UID-merge
                # suppression, not a one-element resize here.
                return None
            source, signature = node.args[0], ("append", count)
        elif name == "delete":
            index = _literal_int(node.args[1]) \
                if len(node.args) > 1 else None
            source = node.args[0]
            signature = ("delete",
                         index if index is not None else "?")
        elif name == "concatenate" and isinstance(
                node.args[0], (ast.List, ast.Tuple)) \
                and len(node.args[0].elts) == 2:
            first, second = node.args[0].elts
            if isinstance(first, (ast.List, ast.Tuple)) \
                    and first.elts and not isinstance(
                        second, (ast.List, ast.Tuple)):
                source = second
                signature = ("prepend", len(first.elts))
            elif isinstance(second, (ast.List, ast.Tuple)) \
                    and second.elts and not isinstance(
                        first, (ast.List, ast.Tuple)):
                source = first
                signature = ("append", len(second.elts))
            else:
                return None
        else:
            return None
    else:
        return None
    if isinstance(source, ast.Call) and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) and source.id in pair_names:
        return None
    if _contains_sort_or_permutation(source):
        return None
    return source, signature


def _resized_value_line(node, pair_names, target_name=None,
                        uid_side=False):
    """(line, signature) of a resize producing this value.

    Unwraps normalization/conversion wrappers
    (list(weights[1:]), normalize([0.0] + weights)). Fires
    only when the resized source is weight/score-named (or
    UID-named with uid_side) or the value is assigned to such
    a target, so resizing an unknown list for display stays
    clean. A reduction wrapper (sum(weights[1:])) carries no
    pairing and is clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all"):
        return None
    found = _resize_source(node, pair_names)
    if found is not None:
        source, signature = found
        if uid_side:
            named = _is_uidish_expr(source) or (
                target_name and "uid" in target_name.lower())
        else:
            # Slicing np.cumsum/cumprod/diff/gradient(scores) is still the resized
            # weight vector (INC024), transformed or not;
            # INC030/INC031/INC032/INC034 deliberately leave it to INC024.
            # Slicing np.argsort(scores) likewise stays INC024,
            # and slicing an argpartition result (the usual
            # top-k tail sent as weights) stays INC024; INC035
            # deliberately leaves it here. Slicing a partition
            # result (the top-k values tail) stays INC024;
            # INC036 deliberately leaves it here.
            named = _is_weightish_expr(source) \
                or _cum_weightish(source, pair_names) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name))
        if named:
            return node.lineno, signature
        return None
    if isinstance(node, ast.Subscript):
        return _resized_value_line(node.value, pair_names,
                                   target_name, uid_side)
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                hit = _resized_value_line(child, pair_names,
                                          target_name, uid_side)
                if hit is not None:
                    return hit
        return None
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        for part in parts:
            hit = _resized_value_line(part, pair_names,
                                      target_name, uid_side)
            if hit is not None:
                return hit
    return None


def _signatures_match(one, other):
    return len(one) == len(other) and one[0] == other[0] and all(
        a == b or a == "?" or b == "?"
        for a, b in zip(one[1:], other[1:]))


def _inc024_resized_weight_lines(tree):
    """Resize lines whose weights reach set_weights (INC024).

    Slicing, padding, or deleting from the weight/score vector
    on its own -- weights[1:], weights + [0.0], del
    weights[0], np.append(weights, 0.0) -- changes its length
    and shifts values against the unchanged UID list, so the
    submission is rejected for length mismatch or weights
    land on the wrong miners. Distinct from INC016 (no length
    guard at all; here a proven one-sided resize fires even
    where a guard exists elsewhere) and from INC022/INC023
    (permutation without length change). Narrow, flow-based
    trigger per scope, in source order: the resized value must
    reach a set_weights weights argument, and the same resize
    signature applied to the submitted UID list (uids[1:] with
    weights[1:], uids + [uid] with weights + [0.0], del on
    both) suppresses it. Resizing zip pairs, truncating to a
    computed length (weights[:len(uids)]), building weights
    inside a for loop, resizing only for logging, and
    reassigning unresized weights are not flagged.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    def in_for_loop(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.For, ast.AsyncFor)):
                return True
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return False
        return False

    def mutation_signature(node):
        """(receiver name, signature) for del/pop/insert."""
        if isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Subscript) \
                        and isinstance(target.value, ast.Name):
                    signature = _slice_signature(target.slice)
                    if signature is None and not isinstance(
                            target.slice, ast.Slice):
                        index = _literal_int(target.slice)
                        signature = ("delete", index
                                     if index is not None else "?")
                    if signature is not None:
                        return target.value.id, signature
            return None
        if isinstance(node, ast.Call) \
                and _call_name(node) in ("pop", "insert") \
                and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name):
            index = _literal_int(node.args[0]) if node.args else -1
            kind = "delete" if _call_name(node) == "pop" \
                else "insert"
            return node.func.value.id, (
                kind, index if index is not None else "?")
        return None

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Delete) \
                and mutation_signature(node) is not None:
            events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and mutation_signature(node) is not None:
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, uid_sigs, pair_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call) \
                    and _call_name(node) == "set_weights":
                weights = _weights_arg(node)
                hits = set()
                direct = _resized_value_line(weights, pair_names)
                if direct is not None:
                    hits.add(direct)
                if weights is not None:
                    # Index-position names carry no pairing:
                    # scores[idx] with idx a sliced argpartition
                    # top-k selection applies the indices to
                    # the values, it does not send the resized
                    # vector as weights.
                    for name in _value_referenced_names(weights):
                        hits |= tainted.get(name, set())
                if not hits:
                    continue
                uids = _uids_arg(node)
                applied = set()
                direct_uid = _resized_value_line(
                    uids, pair_names, uid_side=True)
                if direct_uid is not None:
                    applied.add(direct_uid[1])
                if uids is not None:
                    for sub in ast.walk(uids):
                        if isinstance(sub, ast.Name):
                            applied |= uid_sigs.get(sub.id, set())
                unmatched = [line for line, signature in hits
                             if not any(_signatures_match(
                                 signature, done)
                                 for done in applied)]
                if unmatched:
                    lines.append(min(unmatched))
                continue
            if isinstance(node, (ast.Delete, ast.Call)):
                # In-place del/pop/insert on one side only.
                if in_for_loop(node):
                    continue
                receiver, signature = mutation_signature(node)
                if receiver in pair_names:
                    continue
                if _is_weight_name(receiver):
                    tainted.setdefault(receiver, set()).add(
                        (node.lineno, signature))
                if "uid" in receiver.lower():
                    uid_sigs.setdefault(receiver, set()).add(
                        signature)
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            if isinstance(value, ast.Call) \
                    and _call_name(value) == "zip":
                pair_names.update(names)
            # Value-position names only: weights = scores[idx]
            # with idx a sliced top-k selection does not carry
            # the resize taint into weights.
            referenced = _value_referenced_names(value)
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            building = in_for_loop(node)
            for name in names:
                aug_literal = isinstance(node, ast.AugAssign) \
                    and isinstance(value, (ast.List, ast.Tuple)) \
                    and bool(value.elts)
                if "uid" in name.lower():
                    hit = None if building else (
                        (node.lineno, ("append", len(value.elts)))
                        if aug_literal else _resized_value_line(
                            value, pair_names, name, uid_side=True))
                    kept = uid_sigs.get(name, set()) \
                        if name in referenced or isinstance(
                            node, ast.AugAssign) else set()
                    if hit is not None:
                        uid_sigs[name] = kept | {hit[1]}
                    elif kept:
                        uid_sigs[name] = kept
                    else:
                        uid_sigs.pop(name, None)
                hit = None if building else (
                    (node.lineno, ("append", len(value.elts)))
                    if aug_literal and _is_weight_name(name)
                    else _resized_value_line(value, pair_names,
                                             name))
                carried = set()
                if not has_zip:
                    for ref in referenced:
                        carried |= tainted.get(ref, set())
                if isinstance(node, ast.AugAssign):
                    carried |= tainted.get(name, set())
                if hit is not None:
                    carried.add(hit)
                if carried:
                    tainted[name] = carried
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
        return lines

    lines = []
    module_state = ({}, {}, set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, uid_sigs, pair_names = module_state
            lines += run_scope(
                scope_events,
                {k: set(v) for k, v in tainted.items()},
                {k: set(v) for k, v in uid_sigs.items()},
                set(pair_names))
    return lines


_MASK_TOKENS = {"mask", "keep", "valid", "selected", "eligible"}


def _is_mask_expr(node):
    """Boolean-mask expression: a comparison/boolop, a mask-named
    name/attribute (mask, keep_mask, valid), or ~mask / not mask.
    Index lists (indices, argsort, uid) are deliberately not
    masks: weights[indices] is the paired-permutation idiom."""
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.Invert, ast.Not)):
        return _is_mask_expr(node.operand)
    if isinstance(node, ast.Name):
        return bool(_name_tokens(node.id) & _MASK_TOKENS)
    if isinstance(node, ast.Attribute):
        return bool(_name_tokens(node.attr) & _MASK_TOKENS)
    return False


def _mask_key(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ast.dump(node)


def _topk_signature(node):
    """Signature of a topk(...) call, else None.

    torch.topk(scores, k) / scores.topk(k): the .values side is
    a filtered (and reordered) subset of the scores, so sending
    it with the full UID list misaligns every weight. A k of
    len(...) keeps every element and is not a filter here.
    """
    if not isinstance(node, ast.Call) or _call_name(node) != "topk":
        return None
    if isinstance(node.func, ast.Attribute) and not (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("torch", "np", "numpy")):
        source = node.func.value
        k_arg = node.args[0] if node.args else None
    elif node.args:
        source = node.args[0]
        k_arg = node.args[1] if len(node.args) > 1 else None
    else:
        return None
    for kw in node.keywords:
        if kw.arg == "k":
            k_arg = kw.value
    if isinstance(k_arg, ast.Call) and _call_name(k_arg) == "len":
        return None
    return ("topk", ast.dump(source))


def _normalized_dump(node, role_map):
    """ast.dump with loop-variable names replaced by their role
    (W for the weight variable, U for the UID variable), so
    [w for w in weights if w > 0] and the paired UID extraction
    [u for u, w in pairs if w > 0] share one signature while
    [u for u in uids if u > 0] does not."""
    import copy as _copy

    tree = _copy.deepcopy(node)
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Name) and sub.id in role_map:
            sub.id = role_map[sub.id]
    return ast.dump(tree)


def _loop_target_names(target):
    if isinstance(target, ast.Name):
        return [target.id]
    names = []
    for child in ast.iter_child_nodes(target):
        names.extend(_loop_target_names(child))
    return names


def _comp_filter(node, pair_names, target_name, uid_side):
    """(line, signature, paired) for a filtering comprehension.

    A comprehension with an ``if`` over the weight/score vector
    -- [w for w in weights if w > 0], [w for u, w in pairs
    if w > 0] extracting only weights, [scores[u] for u in uids
    if scores[u] > 0] -- drops elements the UID list still
    carries. Building (uid, weight) pairs is clean, as is a
    comprehension with no ``if`` (normalization preserves
    length) and a conditional element with no ``if``
    ([w if w > 0 else 0.0 for w in weights]). Filtering an
    already sorted/permuted/resized vector is INC022-INC024,
    not a second finding here. On the UID side, paired=True
    when the condition references weights/scores/a mask or the
    comprehension walks zip/pairs, i.e. the UID filter is the
    same selection as the weight filter.
    """
    if not any(gen.ifs for gen in node.generators):
        return None
    gen = node.generators[0]
    iter_node = gen.iter
    if _contains_sort_or_permutation(iter_node):
        return None
    if _resize_source(iter_node, pair_names) is not None:
        return None
    elt = node.elt
    if isinstance(elt, (ast.Tuple, ast.List)) and len(elt.elts) >= 2:
        return None  # building pairs; both sides move together
    target_names = _loop_target_names(gen.target)
    iter_is_zip = isinstance(iter_node, ast.Call) \
        and _call_name(iter_node) == "zip"
    iter_is_pair = isinstance(iter_node, ast.Name) \
        and iter_node.id in pair_names
    # Filtering np.cumsum/cumprod/diff/gradient(scores) is still filtering the
    # weight vector (INC025), transformed or not;
    # INC030/INC031/INC032/INC034 deliberately leave it to INC025.
    # Filtering np.argsort(scores) likewise stays INC025,
    # and filtering an argpartition result stays INC025;
    # INC035 deliberately leaves it here. Filtering a
    # partition result stays INC025; INC036 leaves it here.
    iter_weightish = _is_weightish_expr(iter_node) \
        or _cum_weightish(iter_node, pair_names) \
        or _argsort_weightish(iter_node, pair_names) \
        or _argpartition_weightish(iter_node, pair_names) \
        or _partition_weightish(iter_node, pair_names) \
                or _nonzero_weightish(iter_node, pair_names) or _bin_weightish(iter_node, pair_names) or _count_weightish(iter_node, pair_names) or _conv_weightish(iter_node, pair_names) or _interp_weightish(iter_node, pair_names) or _fft_weightish(iter_node, pair_names) or _dct_weightish(iter_node, pair_names) or _dst_weightish(iter_node, pair_names) or _hfft_weightish(iter_node, pair_names) or _dctn_weightish(iter_node, pair_names) or _fft2_weightish(iter_node, pair_names) or _fftn_weightish(iter_node, pair_names) or _hilbert_weightish(iter_node, pair_names) or _psd_weightish(iter_node, pair_names) or _csd_weightish(iter_node, pair_names) or _spec_weightish(iter_node, pair_names) or _detrend_weightish(iter_node, pair_names) or _filter_weightish(iter_node, pair_names) or _resample_weightish(iter_node, pair_names) or _decimate_weightish(iter_node, pair_names) or (
        isinstance(iter_node, ast.Call)
        and _call_name(iter_node) == "enumerate"
        and bool(iter_node.args)
        and _is_weightish_expr(iter_node.args[0]))
    iter_uidish = _is_uidish_expr(iter_node)
    role_map = {}
    for idx, name in enumerate(target_names):
        if _is_weight_name(name):
            role_map[name] = "W"
        elif "uid" in name.lower() or "miner" in name.lower():
            role_map[name] = "U"
        elif len(target_names) == 1 and iter_weightish:
            role_map[name] = "W"
        elif len(target_names) == 1 and iter_uidish:
            role_map[name] = "U"
    cond_dump = "&".join(
        _normalized_dump(cond, role_map)
        for g in node.generators for cond in g.ifs)
    signature = ("comp", cond_dump)
    if uid_side:
        elt_uidish = _is_uidish_expr(elt) or (
            isinstance(elt, ast.Name)
            and role_map.get(elt.id) == "U")
        if not (iter_uidish or iter_is_zip or iter_is_pair
                or elt_uidish
                or (target_name and "uid" in target_name.lower())):
            return None
        cond_names = {sub.id for g in node.generators
                      for cond in g.ifs
                      for sub in ast.walk(cond)
                      if isinstance(sub, ast.Name)}
        cond_attrs = {sub.attr for g in node.generators
                      for cond in g.ifs
                      for sub in ast.walk(cond)
                      if isinstance(sub, ast.Attribute)}
        paired = iter_is_pair or (
            iter_is_zip and any(
                _is_weightish_expr(arg) for arg in iter_node.args)) \
            or any(_is_weight_name(n) or _name_tokens(n) & _MASK_TOKENS
                   for n in cond_names) \
            or any(_is_weight_name(a) for a in cond_attrs) \
            or any(role_map.get(n) == "W" for n in cond_names)
        return node.lineno, signature, paired
    elt_weightish = _is_weightish_expr(elt) or (
        isinstance(elt, ast.Name) and role_map.get(elt.id) == "W") \
        or any(isinstance(sub, ast.Subscript)
               and _is_weightish_expr(sub.value)
               for sub in ast.walk(elt))
    elt_is_loop_var = isinstance(elt, ast.Name) \
        and elt.id in target_names
    if iter_weightish or elt_weightish or (
            target_name and _is_weight_name(target_name)
            and (elt_is_loop_var or iter_is_pair or iter_is_zip)):
        return node.lineno, signature, False
    return None


def _filtered_value_line(node, pair_names, target_name=None,
                         uid_side=False, topk_results=None,
                         topk_values=None, topk_indices=None):
    """(line, signature, paired) of a filter producing this value.

    Forms: filtering comprehension, boolean-mask subscript
    (weights[mask], weights[scores > 0]), topk .values (or
    [0] of a topk call, or a name unpacked from one), filter(),
    masked_select / np.compress. Unwraps conversion wrappers
    (list(...), normalize(...), .tolist()). A reduction wrapper
    (sum(w for w in weights if w > 0)) carries no pairing.
    On the UID side the mirror forms (uids[mask], topk
    .indices, UID extraction from filtered pairs) return the
    matching signature so a paired filter suppresses the hit.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all"):
        return None
    topk_results = topk_results or {}
    topk_values = topk_values or {}
    topk_indices = topk_indices or {}
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp)):
        return _comp_filter(node, pair_names, target_name, uid_side)
    if isinstance(node, ast.Attribute) \
            and node.attr in ("values", "indices"):
        signature = None
        if isinstance(node.value, ast.Call):
            signature = _topk_signature(node.value)
        elif isinstance(node.value, ast.Name):
            signature = topk_results.get(node.value.id)
        if signature is not None:
            if uid_side and node.attr == "indices":
                return node.lineno, signature, True
            if not uid_side and node.attr == "values":
                return node.lineno, signature, False
            return None
    if isinstance(node, ast.Name):
        if uid_side and node.id in topk_indices:
            return node.lineno, topk_indices[node.id], True
        if not uid_side and node.id in topk_values:
            return node.lineno, topk_values[node.id], False
        return None
    if isinstance(node, ast.Subscript) \
            and not isinstance(node.slice, ast.Slice):
        # torch.topk(scores, k)[0] is values, [1] is indices.
        if isinstance(node.value, ast.Call):
            signature = _topk_signature(node.value)
            index = _literal_int(node.slice)
            if signature is not None and index in (0, 1):
                if uid_side and index == 1:
                    return node.lineno, signature, True
                if not uid_side and index == 0:
                    return node.lineno, signature, False
                return None
        if _is_mask_expr(node.slice):
            signature = ("mask", _mask_key(node.slice))
            if uid_side:
                if _is_uidish_expr(node.value) or (
                        target_name
                        and "uid" in target_name.lower()):
                    return node.lineno, signature, False
                return None
            if _is_weightish_expr(node.value) \
                    or _cum_weightish(node.value, pair_names) \
                    or _argsort_weightish(node.value, pair_names) \
                    or _argpartition_weightish(
                        node.value, pair_names) \
                    or _partition_weightish(
                        node.value, pair_names) \
                or _nonzero_weightish(
                        node.value, pair_names) or _bin_weightish(node.value, pair_names) or _count_weightish(node.value, pair_names) or _conv_weightish(node.value, pair_names) or _interp_weightish(node.value, pair_names) or _fft_weightish(node.value, pair_names) or _dct_weightish(node.value, pair_names) or _dst_weightish(node.value, pair_names) or _hfft_weightish(node.value, pair_names) or _dctn_weightish(node.value, pair_names) or _fft2_weightish(node.value, pair_names) or (
                    target_name and _is_weight_name(target_name)
                    and not _is_uidish_expr(node.value)):
                return node.lineno, signature, False
            return None
        return _filtered_value_line(
            node.value, pair_names, target_name, uid_side,
            topk_results, topk_values, topk_indices)
    if isinstance(node, ast.Call):
        name = _call_name(node)
        if name == "filter" and len(node.args) >= 2:
            source = node.args[1]
            func = node.args[0]
            role_map = {}
            if isinstance(func, ast.Lambda) and func.args.args:
                role_map[func.args.args[0].arg] = \
                    "U" if uid_side else "W"
            signature = ("filter", _normalized_dump(func, role_map))
            if uid_side:
                if _is_uidish_expr(source) or (
                        target_name
                        and "uid" in target_name.lower()):
                    return node.lineno, signature, False
                return None
            if _is_weightish_expr(source) \
                    or _cum_weightish(source, pair_names) \
                    or _argsort_weightish(source, pair_names) \
                    or _argpartition_weightish(
                        source, pair_names) \
                    or _partition_weightish(
                        source, pair_names) \
                or _nonzero_weightish(
                        source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                    target_name and _is_weight_name(target_name)):
                return node.lineno, signature, False
            return None
        if name in ("masked_select", "compress"):
            if name == "compress" and len(node.args) >= 2:
                mask, source = node.args[0], node.args[1]
            elif isinstance(node.func, ast.Attribute) \
                    and isinstance(node.func.value, ast.Name) \
                    and node.func.value.id in ("torch", "np",
                                               "numpy") \
                    and len(node.args) >= 2:
                source, mask = node.args[0], node.args[1]
            elif isinstance(node.func, ast.Attribute) \
                    and node.args:
                source, mask = node.func.value, node.args[0]
            else:
                source = mask = None
            if source is not None:
                signature = ("mask", _mask_key(mask))
                if uid_side:
                    if _is_uidish_expr(source) or (
                            target_name
                            and "uid" in target_name.lower()):
                        return node.lineno, signature, False
                    return None
                if _is_weightish_expr(source) \
                        or _cum_weightish(source, pair_names) \
                        or _argsort_weightish(source, pair_names) \
                        or _argpartition_weightish(
                            source, pair_names) \
                        or _partition_weightish(
                            source, pair_names) \
                or _nonzero_weightish(
                            source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                        target_name
                        and _is_weight_name(target_name)):
                    return node.lineno, signature, False
                return None
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        for part in parts:
            hit = _filtered_value_line(
                part, pair_names, target_name, uid_side,
                topk_results, topk_values, topk_indices)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                hit = _filtered_value_line(
                    child, pair_names, target_name, uid_side,
                    topk_results, topk_values, topk_indices)
                if hit is not None:
                    return hit
    return None


def _inc025_filtered_weight_lines(tree):
    """Filter lines whose weights reach set_weights (INC025).

    Filtering the weight/score vector on its own --
    [w for w in weights if w > 0], weights[mask],
    torch.topk(scores, k).values, filter(...),
    masked_select -- drops elements while the UID list keeps
    every miner, so the submission is rejected for length
    mismatch or the surviving weights shift onto the wrong
    miners (topk values are also reordered). Distinct from
    INC016 (no length guard at all; a proven one-sided filter
    fires even with a guard elsewhere), INC024 (slice/pad/
    delete resize by position, not by value/mask/selection),
    and INC019 (topk .values sent as UIDs, the mirror mistake).
    Narrow, flow-based trigger per scope, in source order:
    the filtered value must reach a set_weights weights
    argument, and the same selection applied to the submitted
    UID list (uids[mask] with weights[mask], UID extraction
    from the same filtered pairs, topk .indices for topk
    .values) suppresses it. Filtering uid/weight pairs and
    unzipping both sides, normalization comprehensions with
    no ``if``, conditional elements that keep length,
    filtering only for logging, and reassigning unfiltered
    weights are not flagged.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, uid_sigs, uid_paired,
                  pair_names, topk_results, topk_values,
                  topk_indices):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                hits = set()
                direct = _filtered_value_line(
                    weights, pair_names, None, False,
                    topk_results, topk_values, topk_indices)
                if direct is not None:
                    hits.add((direct[0], direct[1]))
                if weights is not None:
                    for sub in ast.walk(weights):
                        if isinstance(sub, ast.Name) \
                                and sub.id in tainted:
                            hits |= tainted[sub.id]
                if not hits:
                    continue
                uids = _uids_arg(node)
                applied = set()
                paired = False
                direct_uid = _filtered_value_line(
                    uids, pair_names, None, True,
                    topk_results, topk_values, topk_indices)
                if direct_uid is not None:
                    applied.add(direct_uid[1])
                    paired = paired or direct_uid[2]
                if uids is not None:
                    for sub in ast.walk(uids):
                        if isinstance(sub, ast.Name):
                            applied |= uid_sigs.get(sub.id, set())
                            paired = paired or sub.id in uid_paired
                unmatched = [
                    line for line, signature in hits
                    if signature not in applied
                    and not (paired and signature[0]
                              in ("comp", "mask", "filter"))]
                if unmatched:
                    lines.append(min(unmatched))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            # topk assignment: top = torch.topk(scores, k) keeps
            # the result for .values/.indices; values, indices =
            # torch.topk(...) taints values and pairs indices.
            topk_sig = _topk_signature(value)
            if topk_sig is not None:
                if len(targets) == 1 and isinstance(
                        targets[0], (ast.Tuple, ast.List)) \
                        and len(targets[0].elts) == 2 \
                        and all(isinstance(e, ast.Name)
                                for e in targets[0].elts):
                    vals, idx = (e.id for e in targets[0].elts)
                    tainted[vals] = {(node.lineno, topk_sig)}
                    topk_values[vals] = topk_sig
                    topk_indices[idx] = topk_sig
                    uid_sigs[idx] = {topk_sig}
                    uid_paired.add(idx)
                for name in names:
                    topk_results[name] = topk_sig
                    tainted.pop(name, None)
                    uid_sigs.pop(name, None)
                    uid_paired.discard(name)
                continue
            if isinstance(value, ast.Call) \
                    and _call_name(value) == "zip":
                pair_names.update(names)
            referenced = set()
            stack = [value]
            while stack:
                sub = stack.pop()
                if isinstance(sub, ast.Call) and _call_name(sub) \
                        in ("sum", "len", "min", "max", "any", "all"):
                    continue
                if isinstance(sub, ast.Name):
                    referenced.add(sub.id)
                stack.extend(ast.iter_child_nodes(sub))
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            for name in names:
                if isinstance(value, ast.Name) \
                        and value.id in topk_results:
                    topk_results[name] = topk_results[value.id]
                elif not isinstance(node, ast.AugAssign):
                    topk_results.pop(name, None)
                # UID side: same selection applied to UIDs.
                if "uid" in name.lower():
                    hit_uid = _filtered_value_line(
                        value, pair_names, name, True,
                        topk_results, topk_values, topk_indices)
                    carried_sigs = set()
                    carried_paired = False
                    for ref in referenced:
                        carried_sigs |= uid_sigs.get(ref, set())
                        carried_paired = carried_paired \
                            or ref in uid_paired
                        if ref in topk_indices:
                            carried_sigs.add(topk_indices[ref])
                            topk_indices[name] = topk_indices[ref]
                    if hit_uid is not None:
                        carried_sigs.add(hit_uid[1])
                        carried_paired = carried_paired \
                            or hit_uid[2]
                    if carried_sigs:
                        uid_sigs[name] = carried_sigs
                    elif not isinstance(node, ast.AugAssign):
                        uid_sigs.pop(name, None)
                    if carried_paired:
                        uid_paired.add(name)
                    elif not isinstance(node, ast.AugAssign):
                        uid_paired.discard(name)
                # Weight side.
                hit = _filtered_value_line(
                    value, pair_names, name, False,
                    topk_results, topk_values, topk_indices)
                carried = set()
                if not has_zip or hit is not None:
                    for ref in referenced:
                        carried |= tainted.get(ref, set())
                if isinstance(node, ast.AugAssign):
                    carried |= tainted.get(name, set())
                if hit is not None:
                    carried.add((hit[0], hit[1]))
                if carried:
                    tainted[name] = carried
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                    topk_values.pop(name, None)
        return lines

    lines = []
    module_state = ({}, {}, set(), set(), {}, {}, {})
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            (tainted, uid_sigs, uid_paired, pair_names,
             topk_results, topk_values,
             topk_indices) = module_state
            lines += run_scope(
                scope_events,
                {k: set(v) for k, v in tainted.items()},
                {k: set(v) for k, v in uid_sigs.items()},
                set(uid_paired), set(pair_names),
                dict(topk_results), dict(topk_values),
                dict(topk_indices))
    return lines


def _unique_call(node):
    """(source, return_index) for a unique(...) call, else None.

    np.unique(scores) / torch.unique(scores) / pd.unique(scores)
    and the method form scores.unique() (tensor/Series).
    ``return_index=True`` also yields first-occurrence indices,
    which can keep the UID pairing when applied to the UIDs.
    """
    if not isinstance(node, ast.Call) or _call_name(node) != "unique":
        return None
    if isinstance(node.func, ast.Attribute) and isinstance(
            node.func.value, ast.Name) and node.func.value.id in (
            "np", "numpy", "torch", "pd", "pandas"):
        if not node.args:
            return None
        source = node.args[0]
    elif isinstance(node.func, ast.Attribute):
        source = node.func.value
    else:
        return None
    return_index = any(
        kw.arg == "return_index"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is True
        for kw in node.keywords)
    return source, return_index


def _dedup_source(node, pair_names):
    """(source, signature) if node deduplicates a vector, else None.

    Forms: set(x) / frozenset(x), dict.fromkeys(x),
    np.unique(x) / x.unique(), x.drop_duplicates(), and a set
    display {*x}. Signature is set only for
    unique(..., return_index=True), whose indices can pair the
    UIDs. Deduplicating uid/weight pairs -- set(zip(uids,
    weights)) or a name assigned from zip(...) -- returns None:
    both sides move together.
    """
    if isinstance(node, ast.Set) and len(node.elts) == 1 \
            and isinstance(node.elts[0], ast.Starred):
        source = node.elts[0].value
        signature = None
    elif isinstance(node, ast.Call) and _call_name(node) in (
            "set", "frozenset", "fromkeys") and node.args:
        source = node.args[0]
        signature = None
    elif isinstance(node, ast.Call) \
            and _call_name(node) == "drop_duplicates" \
            and isinstance(node.func, ast.Attribute):
        source = node.func.value
        signature = None
    else:
        unique = _unique_call(node)
        if unique is None:
            return None
        source, return_index = unique
        signature = ("unique", ast.dump(source)) if return_index \
            else None
    if isinstance(source, ast.Call) and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) and source.id in pair_names:
        return None
    return source, signature


def _dedup_value_line(node, pair_names, target_name=None,
                      unique_results=None):
    """(line, signature) of a dedup producing this value, else None.

    Unwraps conversion wrappers (list(set(weights)),
    normalize(np.unique(scores)), .tolist(),
    list(dict.fromkeys(weights).keys()), [w for w in
    set(weights)]). A reduction wrapper (len(set(weights)))
    carries no pairing. Deduplicating an already
    sorted/permuted/resized/filtered vector is INC022-INC025,
    not a second finding here, and sorted(set(weights)) stays
    INC022 only. Fires only when the deduplicated source is
    weight/score-named or the value lands in a weight/score
    target (the set_weights weights argument counts), so
    deduplicating UIDs -- the correct INC017 guard -- and
    deduplicating unknown lists for display stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool"):
        return None
    if _contains_sort_or_permutation(node):
        return None
    unique_results = unique_results or {}
    if isinstance(node, ast.Subscript) \
            and not isinstance(node.slice, ast.Slice):
        # np.unique(scores, return_index=True)[0] is the values;
        # same for a name holding that result. [1] is indices.
        signature = None
        if isinstance(node.value, ast.Call):
            unique = _unique_call(node.value)
            if unique is not None and unique[1]:
                signature = ("unique", ast.dump(unique[0]))
        elif isinstance(node.value, ast.Name):
            signature = unique_results.get(node.value.id)
        if signature is not None:
            if _literal_int(node.slice) == 0:
                return node.lineno, signature
            return None
    if isinstance(node, ast.SetComp):
        gen = node.generators[0] if node.generators else None
        if gen is None or isinstance(node.elt, (ast.Tuple, ast.List)):
            return None
        if isinstance(gen.iter, ast.Name) \
                and gen.iter.id in pair_names:
            return None
        if isinstance(gen.iter, ast.Call) \
                and _call_name(gen.iter) == "zip":
            return None
        if _is_weightish_expr(gen.iter) or _is_weightish_expr(
                node.elt) or (target_name
                              and _is_weight_name(target_name)
                              and not _is_uidish_expr(gen.iter)):
            return node.lineno, None
        return None
    dedup = _dedup_source(node, pair_names)
    if dedup is not None:
        source, signature = dedup
        if _contains_sort_or_permutation(source) \
                or _resize_source(source, pair_names) is not None \
                or _filtered_value_line(
                    source, pair_names) is not None:
            return None
        # list(set(np.tile(scores, 2))) is still the
        # deduplicated weight vector (INC026), repeated or
        # not; INC028 deliberately leaves it to INC026.
        repeated = _repeat_source(source, pair_names)
        repeated_weightish = repeated is not None \
            and _is_weightish_expr(repeated[0])
        # list(set(np.roll(scores, 1))) is still the
        # deduplicated weight vector (INC026), rolled or
        # not; INC029 deliberately leaves it to INC026.
        rolled = _roll_source(source, pair_names)
        rolled_weightish = rolled is not None \
            and _is_weightish_expr(rolled[0])
        # list(set(np.cumsum/cumprod/diff/gradient(scores))) is still the
        # deduplicated weight vector (INC026), transformed
        # or not; INC030/INC031/INC032/INC034 deliberately leave it to INC026.
        cumsum_weightish = _cum_weightish(source, pair_names)
        # list(set(np.argsort(scores))) likewise stays INC026,
        # and deduplicating an argpartition result stays
        # INC026; INC035 deliberately leaves it here.
        # Deduplicating a partition result stays INC026;
        # INC036 deliberately leaves it here.
        argsort_weightish = _argsort_weightish(source, pair_names) \
            or _argpartition_weightish(source, pair_names) \
            or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names)
        if _is_weightish_expr(source) or repeated_weightish \
                or rolled_weightish or cumsum_weightish \
                or argsort_weightish or (
                target_name and _is_weight_name(target_name)
                and not _is_uidish_expr(source)):
            return node.lineno, signature
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        # [w for w in set(weights)] is still the deduped vector;
        # extracting one side of pairs is not.
        for gen in node.generators:
            hit = _dedup_value_line(gen.iter, pair_names,
                                    target_name, unique_results)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.Subscript, ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                hit = _dedup_value_line(child, pair_names,
                                        target_name,
                                        unique_results)
                if hit is not None:
                    return hit
        return None
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        for part in parts:
            hit = _dedup_value_line(part, pair_names, target_name,
                                    unique_results)
            if hit is not None:
                return hit
    return None


def _inc026_deduped_weight_lines(tree):
    """Dedup lines whose weights reach set_weights (INC026).

    Deduplicating the weight/score vector on its own --
    list(set(weights)), np.unique(scores),
    list(dict.fromkeys(weights)), {w for w in weights} --
    drops every repeated value (equal scores are routine:
    failed miners all score 0.0) and set order is arbitrary,
    while the UID list keeps every miner, so the submission
    is rejected for length mismatch or surviving weights land
    on the wrong miners. Distinct from INC017 (deduplicating
    UIDs is the correct guard; deduplicating weights is not
    that guard and no longer counts as one), INC016 (no length
    guard at all; a proven one-sided dedup fires even with a
    guard elsewhere), and INC025 (filtering by value/mask;
    dedup drops duplicates regardless of value). Narrow,
    flow-based trigger per scope, in source order: the
    deduplicated value must reach a set_weights weights
    argument. Deduplicating uid/weight pairs and unzipping,
    unique(..., return_index=True) with its indices applied
    to the submitted UIDs, deduplicating only for logging or
    counting, and reassigning undeduplicated weights are not
    flagged. Deduplicating both sides separately still is:
    duplicate UIDs and duplicate weights are different
    elements.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  unique_results, index_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                hits = set()
                direct = _dedup_value_line(
                    weights, pair_names, "weights", unique_results)
                if direct is not None:
                    hits.add(direct)
                if weights is not None:
                    for sub in ast.walk(weights):
                        if isinstance(sub, ast.Name) \
                                and sub.id in tainted:
                            hits |= tainted[sub.id]
                if not hits:
                    continue
                applied = set()
                uids = _uids_arg(node)
                if uids is not None:
                    for sub in ast.walk(uids):
                        if isinstance(sub, ast.Name) \
                                and sub.id in index_names:
                            applied.add(index_names[sub.id])
                        if isinstance(sub, ast.Subscript) \
                                and _literal_int(sub.slice) == 1:
                            if isinstance(sub.value, ast.Call):
                                unique = _unique_call(sub.value)
                                if unique is not None and unique[1]:
                                    applied.add(
                                        ("unique",
                                         ast.dump(unique[0])))
                            elif isinstance(sub.value, ast.Name) \
                                    and sub.value.id \
                                    in unique_results:
                                applied.add(
                                    unique_results[sub.value.id])
                unmatched = [line for line, signature in hits
                             if signature is None
                             or signature not in applied]
                if unmatched:
                    lines.append(min(unmatched))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            # values, indices = np.unique(scores,
            # return_index=True): values are deduped, indices
            # pair the UIDs. result = np.unique(...) keeps the
            # result for result[0] / result[1].
            unique = _unique_call(value)
            if unique is not None and unique[1]:
                signature = ("unique", ast.dump(unique[0]))
                if len(targets) == 1 and isinstance(
                        targets[0], (ast.Tuple, ast.List)) \
                        and len(targets[0].elts) >= 2 \
                        and all(isinstance(e, ast.Name)
                                for e in targets[0].elts[:2]):
                    vals, idx = (e.id for e in targets[0].elts[:2])
                    tainted[vals] = {(node.lineno, signature)}
                    index_names[idx] = signature
                for name in names:
                    unique_results[name] = signature
                    tainted.pop(name, None)
                continue
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = set()
            stack = [value]
            while stack:
                sub = stack.pop()
                if isinstance(sub, ast.Call) and _call_name(sub) \
                        in ("sum", "len", "min", "max", "any", "all",
                            "bool"):
                    continue
                if isinstance(sub, ast.Name):
                    referenced.add(sub.id)
                stack.extend(ast.iter_child_nodes(sub))
            for name in names:
                if isinstance(value, ast.Name) \
                        and value.id in unique_results:
                    unique_results[name] = unique_results[value.id]
                elif not isinstance(node, ast.AugAssign):
                    unique_results.pop(name, None)
                if isinstance(value, ast.Name) \
                        and value.id in index_names:
                    index_names[name] = index_names[value.id]
                elif not isinstance(node, ast.AugAssign):
                    index_names.pop(name, None)
                hit = _dedup_value_line(value, pair_names, name,
                                        unique_results)
                carried = set()
                if not has_zip or hit is not None:
                    for ref in referenced:
                        carried |= tainted.get(ref, set())
                if isinstance(node, ast.AugAssign):
                    carried |= tainted.get(name, set())
                if hit is not None:
                    carried.add(hit)
                if carried:
                    tainted[name] = carried
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
        return lines

    lines = []
    module_state = ({}, set(), {}, {})
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, unique_results, \
                index_names = module_state
            lines += run_scope(
                scope_events,
                {k: set(v) for k, v in tainted.items()},
                set(pair_names), dict(unique_results),
                dict(index_names))
    return lines


def _merge_segments(node, pair_names):
    """Segment exprs of a provable vector concatenation, else None.

    Forms: np.concatenate / torch.cat / np.hstack over a
    list/tuple of segments, a starred display ([*weights_a,
    *weights_b]), list(x) + list(y) / tuple(x) + tuple(y)
    (provably list concatenation), and np.append(weights,
    extra_weights) with a non-literal second vector. A plain
    weights_a + weights_b is deliberately NOT a merge here:
    for numpy/torch arrays that is elementwise addition, the
    normal score-combination idiom, and only the forms above
    prove concatenation statically. Merging uid/weight pairs
    (a segment assigned from zip(...), or zip(...) itself)
    returns None: both sides move together. A slice segment
    (scores[:k] recombined with scores[k:]) also returns
    None: chunk recombination keeps the original pairing.
    """
    segments = None
    if isinstance(node, ast.Call) and isinstance(
            node.func, ast.Attribute) and isinstance(
            node.func.value, ast.Name) and node.func.value.id in (
            "np", "numpy", "torch"):
        name = node.func.attr
        if name in ("concatenate", "cat", "hstack") and node.args \
                and isinstance(node.args[0], (ast.List, ast.Tuple)) \
                and len(node.args[0].elts) >= 2:
            for kw in node.keywords:
                if kw.arg in ("axis", "dim") \
                        and _literal_int(kw.value) not in (None, 0):
                    return None
            if len(node.args) > 1 \
                    and _literal_int(node.args[1]) not in (None, 0):
                return None
            segments = list(node.args[0].elts)
        elif name == "append" and len(node.args) >= 2 \
                and not isinstance(node.args[1],
                                   (ast.List, ast.Tuple)) \
                and _number_literal_value(node.args[1]) is None:
            segments = [node.args[0], node.args[1]]
        else:
            return None
    elif isinstance(node, (ast.List, ast.Tuple)) \
            and len(node.elts) >= 2 and all(
            isinstance(elt, ast.Starred) for elt in node.elts):
        segments = [elt.value for elt in node.elts]
    elif isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Add):
        def flatten(part):
            if isinstance(part, ast.BinOp) \
                    and isinstance(part.op, ast.Add):
                left = flatten(part.left)
                right = flatten(part.right)
                if left is not None and right is not None:
                    return left + right
                return None
            if isinstance(part, ast.Call) \
                    and _call_name(part) in ("list", "tuple") \
                    and part.args:
                return [part.args[0]]
            return None

        segments = flatten(node)
        if segments is None or len(segments) < 2:
            return None
    else:
        return None
    for segment in segments:
        if isinstance(segment, ast.Call) \
                and _call_name(segment) == "zip":
            return None
        if isinstance(segment, ast.Name) \
                and segment.id in pair_names:
            return None
        if isinstance(segment, ast.Subscript) \
                and isinstance(segment.slice, ast.Slice):
            return None
    return segments


def _merged_value_line(node, pair_names, target_name=None,
                       uid_side=False):
    """(line, signature) of a merge producing this value, else None.

    Unwraps conversion/normalization wrappers
    (list(np.concatenate(...)), normalize(torch.cat(...)),
    .tolist(), [w / total for w in np.concatenate(...)]).
    A reduction wrapper (len(np.concatenate(...))) carries
    no pairing. Merging an already sorted/deduplicated/
    filtered/resized vector, or sorting/deduplicating/
    filtering/resizing the merged result, is INC022-INC026,
    not a second finding here. On the weight side at least
    two segments must be weight/score-named, so merging
    unknown lists or uid/weight pairs for display stays
    clean; on the UID side a UID-named target or two
    UID-named segments marks the paired merge that
    suppresses the weight-side hit. The signature is the
    segment count: a paired UID merge must join the same
    number of segments in the same order.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool"):
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    segments = _merge_segments(node, pair_names)
    if segments is not None:
        if uid_side:
            named = sum(1 for segment in segments
                        if _is_uidish_expr(segment))
            if named >= 2 or (named >= 1 and target_name
                              and "uid" in target_name.lower()):
                return node.lineno, ("merge", len(segments))
            return None
        # Merging np.cumsum/diff/gradient segments is still merging the
        # weight vectors (INC027), transformed or not;
        # INC030/INC031/INC032/INC034 deliberately leave it to INC027.
        # Merging np.argsort segments likewise stays INC027,
        # and merging argpartition segments stays INC027;
        # INC035 deliberately leaves it here. Merging
        # partition segments stays INC027; INC036 leaves
        # it here.
        named = sum(1 for segment in segments
                    if _is_weightish_expr(segment)
                    or _cum_weightish(segment, pair_names)
                    or _argsort_weightish(segment, pair_names)
                    or _argpartition_weightish(segment,
                                               pair_names)
                    or _partition_weightish(segment,
                                            pair_names) \
                or _nonzero_weightish(segment,
                                            pair_names) or _bin_weightish(segment, pair_names) or _count_weightish(segment, pair_names) or _conv_weightish(segment, pair_names) or _interp_weightish(segment, pair_names) or _fft_weightish(segment, pair_names) or _dct_weightish(segment, pair_names) or _dst_weightish(segment, pair_names) or _hfft_weightish(segment, pair_names) or _dctn_weightish(segment, pair_names) or _fft2_weightish(segment, pair_names) or _fftn_weightish(segment, pair_names) or _hilbert_weightish(segment, pair_names) or _psd_weightish(segment, pair_names) or _csd_weightish(segment, pair_names) or _spec_weightish(segment, pair_names) or _detrend_weightish(segment, pair_names) or _filter_weightish(segment, pair_names) or _resample_weightish(segment, pair_names) or _decimate_weightish(segment, pair_names))
        if named >= 2:
            return node.lineno, ("merge", len(segments))
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the merge is INC025
        for gen in node.generators:
            hit = _merged_value_line(gen.iter, pair_names,
                                     target_name, uid_side)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            hit = _merged_value_line(elt, pair_names,
                                     target_name, uid_side)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                hit = _merged_value_line(child, pair_names,
                                         target_name, uid_side)
                if hit is not None:
                    return hit
        return None
    if isinstance(node, ast.Subscript) \
            and ((_literal_int(node.slice) in (1, -1) \
            and (_psd_call_source(node.value, pair_names) or _csd_call_source(node.value, pair_names)) is not None) \
            or (_literal_int(node.slice) in (2, -1) \
            and _spec_call_source(node.value, pair_names) is not None)):
        # welch(...)[1] is the PSD vector: an inner
        # transform of the source stays its own rule.
        return _merged_value_line(node.value, pair_names,
                                     target_name, uid_side)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        for part in parts:
            hit = _merged_value_line(part, pair_names,
                                     target_name, uid_side)
            if hit is not None:
                return hit
    return None


def _inc027_merged_weight_lines(tree):
    """Merge lines whose weights reach set_weights (INC027).

    Concatenating two or more weight/score vectors on their
    own -- np.concatenate([scores_a, scores_b]),
    torch.cat([weights_a, weights_b]), [*weights_a,
    *weights_b], list(weights_a) + list(weights_b),
    np.append(weights, extra_weights), weights.extend(
    extra_weights) -- lengthens the weight vector while the
    submitted UID list still covers only one cohort, so the
    submission is rejected for length mismatch or the extra
    cohort's weights land on the first cohort's miners.
    Distinct from INC024 (padding/slicing by a literal or
    position; here whole named vectors are joined, and
    np.append with a vector argument moved here from
    INC024's one-element pad), INC016 (no length guard at
    all; a proven one-sided merge fires even with a guard
    elsewhere), and INC025/INC026 (elements dropped, not
    added). Narrow, flow-based trigger per scope, in source
    order: the merged value must reach a set_weights
    weights argument, and a paired UID merge joining the
    same number of segments (uids = np.concatenate([uids_a,
    uids_b]), uids.extend(uids_b)) suppresses it. Plain
    weights_a + weights_b and weights += extra_weights are
    deliberately not flagged (elementwise addition for
    arrays), and neither are merging zip pairs and
    unzipping, recombining slices, merging only for
    logging, building with extend inside a for loop, or
    reassigning unmerged weights.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    def in_for_loop(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.For, ast.AsyncFor)):
                return True
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return False
        return False

    def extend_receiver(node):
        if isinstance(node, ast.Call) \
                and _call_name(node) == "extend" \
                and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) \
                and node.args:
            return node.func.value.id, node.args[0]
        return None

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and (_call_name(node) == "set_weights"
                     or extend_receiver(node) is not None):
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, uid_sigs, pair_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call) \
                    and _call_name(node) == "set_weights":
                weights = _weights_arg(node)
                hits = set()
                direct = _merged_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.add(direct)
                if weights is not None:
                    for sub in ast.walk(weights):
                        if isinstance(sub, ast.Name) \
                                and sub.id in tainted:
                            hits |= tainted[sub.id]
                if not hits:
                    continue
                applied = set()
                uids = _uids_arg(node)
                direct_uid = _merged_value_line(
                    uids, pair_names, "uids", uid_side=True)
                if direct_uid is not None:
                    applied.add(direct_uid[1])
                if uids is not None:
                    for sub in ast.walk(uids):
                        if isinstance(sub, ast.Name):
                            applied |= uid_sigs.get(sub.id, set())
                unmatched = [line for line, signature in hits
                             if signature not in applied]
                if unmatched:
                    lines.append(min(unmatched))
                continue
            if isinstance(node, ast.Call):  # extend mutation
                if in_for_loop(node):
                    continue
                receiver, extra = extend_receiver(node)
                if receiver in pair_names \
                        or isinstance(extra, ast.Subscript) \
                        or (isinstance(extra, ast.Call)
                            and _call_name(extra) == "zip") \
                        or (isinstance(extra, ast.Name)
                            and extra.id in pair_names):
                    continue
                if _is_weight_name(receiver) \
                        and _is_weightish_expr(extra):
                    tainted.setdefault(receiver, set()).add(
                        (node.lineno, ("merge", 2)))
                if "uid" in receiver.lower() \
                        and not _is_weightish_expr(extra):
                    uid_sigs.setdefault(receiver, set()).add(
                        ("merge", 2))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = set()
            stack = [value]
            while stack:
                sub = stack.pop()
                if isinstance(sub, ast.Call) and _call_name(sub) \
                        in ("sum", "len", "min", "max", "any", "all",
                            "bool"):
                    continue
                if isinstance(sub, ast.Name):
                    referenced.add(sub.id)
                stack.extend(ast.iter_child_nodes(sub))
            for name in names:
                uid_hit = _merged_value_line(
                    value, pair_names, name, uid_side=True)
                kept = uid_sigs.get(name, set()) \
                    if name in referenced or isinstance(
                        node, ast.AugAssign) else set()
                if uid_hit is not None:
                    uid_sigs[name] = kept | {uid_hit[1]}
                elif kept:
                    uid_sigs[name] = kept
                else:
                    uid_sigs.pop(name, None)
                hit = _merged_value_line(value, pair_names, name)
                carried = set()
                if not has_zip or hit is not None:
                    for ref in referenced:
                        carried |= tainted.get(ref, set())
                if isinstance(node, ast.AugAssign):
                    carried |= tainted.get(name, set())
                if hit is not None:
                    carried.add(hit)
                if carried:
                    tainted[name] = carried
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
        return lines

    lines = []
    module_state = ({}, {}, set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, uid_sigs, pair_names = module_state
            lines += run_scope(
                scope_events,
                {k: set(v) for k, v in tainted.items()},
                {k: set(v) for k, v in uid_sigs.items()},
                set(pair_names))
    return lines


def _repeat_factor(node):
    """Repeat-factor signature, or None if provably not > 1.

    A literal factor must exceed 1 (tile(x, 1) is a no-op and
    tile(x, 0) empties the vector, neither duplicates miners);
    a one-element tuple/list ((2,)) unwraps to its element.
    A non-literal factor (tile(weights, reps)) keeps its
    source dump so a paired UID repeat with the same factor
    expression suppresses the finding.
    """
    if isinstance(node, (ast.List, ast.Tuple)):
        if len(node.elts) == 1:
            return _repeat_factor(node.elts[0])
        return None
    literal = _literal_int(node)
    if literal is not None:
        return ("lit", literal) if literal > 1 else None
    if _number_literal_value(node) is not None:
        return None  # non-integer literal factor: not a repeat
    return ("expr", ast.dump(node))


def _repeat_source(node, pair_names):
    """(source, signature) for a provable vector repetition.

    Forms: np.tile / torch.tile(weights, 2) (whole vector
    repeated), np.repeat / torch.repeat_interleave /
    weights.repeat_interleave(2) (each element repeated),
    weights.repeat(2) (torch repeats the whole vector, numpy
    repeats each element -- ambiguous statically, so its
    signature kind matches either paired form), and
    list(weights) * 2 / tuple(weights) * 2 / [*weights] * 2
    (provably list repetition). A plain weights * 2 is
    deliberately NOT a repeat here: for numpy/torch arrays
    that is elementwise scaling, the normal score-scaling
    idiom, and only the forms above prove repetition
    statically. The signature is (kind, factor): a paired
    UID repeat must repeat the same way (tiling weights
    while interleaving UIDs still mispairs every miner).
    """
    source = factor = kind = None
    if isinstance(node, ast.Call) and isinstance(
            node.func, ast.Attribute):
        receiver = node.func.value
        name = node.func.attr
        if isinstance(receiver, ast.Name) and receiver.id in (
                "np", "numpy", "torch") and node.args:
            factor = node.args[1] if len(node.args) >= 2 else None
            if name == "tile":
                source, kind = node.args[0], "tile"
            elif name == "repeat" and receiver.id in ("np", "numpy"):
                source, kind = node.args[0], "interleave"
            elif name == "repeat_interleave" \
                    and receiver.id == "torch":
                source, kind = node.args[0], "interleave"
            else:
                return None
            for kw in node.keywords:
                if kw.arg in ("axis", "dim") \
                        and _literal_int(kw.value) not in (None, 0):
                    return None
                if kw.arg in ("reps", "repeats") and factor is None:
                    factor = kw.value
        elif name in ("repeat", "repeat_interleave") and node.args:
            source = receiver
            kind = "repeat" if name == "repeat" else "interleave"
            if len(node.args) == 1:
                factor = node.args[0]
            elif all(_literal_int(arg) == 1
                     for arg in node.args[1:]):
                factor = node.args[0]
            else:
                return None
            for kw in node.keywords:
                if kw.arg in ("axis", "dim") \
                        and _literal_int(kw.value) not in (None, 0):
                    return None
        else:
            return None
    elif isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Mult):
        for seq, other in ((node.left, node.right),
                           (node.right, node.left)):
            if isinstance(seq, ast.Call) \
                    and _call_name(seq) in ("list", "tuple") \
                    and seq.args:
                source, factor, kind = seq.args[0], other, "tile"
                break
            if isinstance(seq, (ast.List, ast.Tuple)) \
                    and len(seq.elts) == 1 \
                    and isinstance(seq.elts[0], ast.Starred):
                source, factor, kind = \
                    seq.elts[0].value, other, "tile"
                break
        if source is None:
            return None
    else:
        return None
    factor_sig = _repeat_factor(factor) if factor is not None else None
    if factor_sig is None:
        return None
    return source, ("repeat", kind, factor_sig)


def _repeat_signatures_match(one, other):
    """Same repetition: same factor, and kinds equal or one
    side the ambiguous .repeat() form."""
    return one[2] == other[2] and (
        one[1] == other[1] or "repeat" in (one[1], other[1]))


def _repeated_value_line(node, pair_names, target_name=None,
                         uid_side=False):
    """(line, signature) of a repeat producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.tile(...)), normalize(scores.repeat(2)),
    .tolist(), [w / total for w in np.tile(...)]). A
    reduction wrapper (len(np.tile(...))) carries no
    pairing. Repeating an already sorted/deduplicated/
    filtered/resized/merged vector, or sorting/
    deduplicating/filtering/resizing the repeated result,
    is INC022-INC027, not a second finding here. Repeating
    uid/weight pairs (np.tile(pairs, 2), list(pairs) * 2)
    is clean on the weight side -- both sides move together
    and unzip afterwards -- and counts as the paired repeat
    on the UID side. On the weight side the repeated source
    must be weight/score-named (or land in a weight/score
    target), so repeating unknown lists for display stays
    clean; on the UID side a UID-named source or target
    marks the paired repeat that suppresses the hit.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool"):
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    found = _repeat_source(node, pair_names)
    if found is not None:
        source, signature = found
        is_pairs = (isinstance(source, ast.Call)
                    and _call_name(source) == "zip") or (
            isinstance(source, ast.Name)
            and source.id in pair_names)
        if is_pairs:
            return (node.lineno, signature) if uid_side else None
        if _contains_sort_or_permutation(source) \
                or _dedup_value_line(source, pair_names) is not None \
                or _resize_source(source, pair_names) is not None \
                or _filtered_value_line(
                    source, pair_names) is not None \
                or _merged_value_line(
                    source, pair_names) is not None \
                or _roll_source(source, pair_names) is not None \
                or _cum_source(source, pair_names) is not None:
            # Repeating a rolled/transformed vector stays
            # INC029/INC030/INC031/INC032/INC034, not a second
            # finding here.
            return None
        if uid_side:
            named = _is_uidish_expr(source) or (
                target_name and "uid" in target_name.lower())
        else:
            named = _is_weightish_expr(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _is_uidish_expr(source))
        if named:
            return node.lineno, signature
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the repeat is INC025
        for gen in node.generators:
            hit = _repeated_value_line(gen.iter, pair_names,
                                       target_name, uid_side)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            hit = _repeated_value_line(elt, pair_names,
                                       target_name, uid_side)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                hit = _repeated_value_line(child, pair_names,
                                           target_name, uid_side)
                if hit is not None:
                    return hit
        return None
    if isinstance(node, ast.Subscript) \
            and ((_literal_int(node.slice) in (1, -1) \
            and (_psd_call_source(node.value, pair_names) or _csd_call_source(node.value, pair_names)) is not None) \
            or (_literal_int(node.slice) in (2, -1) \
            and _spec_call_source(node.value, pair_names) is not None)):
        # welch(...)[1] is the PSD vector: an inner
        # transform of the source stays its own rule.
        return _repeated_value_line(node.value, pair_names,
                                       target_name, uid_side)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        for part in parts:
            hit = _repeated_value_line(part, pair_names,
                                       target_name, uid_side)
            if hit is not None:
                return hit
    return None


def _inc028_repeated_weight_lines(tree):
    """Repeat lines whose weights reach set_weights (INC028).

    Repeating the weight/score vector on its own --
    np.tile(scores, 2), np.repeat(weights, 2),
    scores.repeat(2), list(weights) * 2 -- multiplies its
    length while the submitted UID list still covers each
    miner once, so the submission is rejected for length
    mismatch or the repeated copies land on the wrong
    miners. Distinct from INC027 (joining two or more
    distinct vectors; here one vector is duplicated),
    INC024 (literal pad/slice by position), INC016 (no
    length guard at all; a proven one-sided repeat fires
    even with a guard elsewhere), and INC025/INC026
    (elements dropped, not duplicated). Narrow, flow-based
    trigger per scope, in source order: only provable
    repetition forms fire -- plain weights * 2 is
    elementwise scaling for arrays and is not flagged --
    the repeated value must reach a set_weights weights
    argument, and a paired UID repeat of the same kind and
    factor (uids = np.tile(uids, 2) with weights =
    np.tile(weights, 2); tiling one side while interleaving
    the other still mispairs) suppresses it. Repeating
    zip pairs and unzipping, a factor of 1, repeating only
    for logging, and reassigning unrepeated weights are
    not flagged.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, uid_sigs, pair_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                hits = set()
                direct = _repeated_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.add(direct)
                if weights is not None:
                    for sub in ast.walk(weights):
                        if isinstance(sub, ast.Name) \
                                and sub.id in tainted:
                            hits |= tainted[sub.id]
                if not hits:
                    continue
                applied = set()
                uids = _uids_arg(node)
                direct_uid = _repeated_value_line(
                    uids, pair_names, "uids", uid_side=True)
                if direct_uid is not None:
                    applied.add(direct_uid[1])
                if uids is not None:
                    for sub in ast.walk(uids):
                        if isinstance(sub, ast.Name):
                            applied |= uid_sigs.get(sub.id, set())
                unmatched = [
                    line for line, signature in hits
                    if not any(_repeat_signatures_match(
                        signature, other) for other in applied)]
                if unmatched:
                    lines.append(min(unmatched))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = set()
            stack = [value]
            while stack:
                sub = stack.pop()
                if isinstance(sub, ast.Call) and _call_name(sub) \
                        in ("sum", "len", "min", "max", "any", "all",
                            "bool"):
                    continue
                if isinstance(sub, ast.Name):
                    referenced.add(sub.id)
                stack.extend(ast.iter_child_nodes(sub))
            for name in names:
                uid_hit = _repeated_value_line(
                    value, pair_names, name, uid_side=True)
                kept = uid_sigs.get(name, set()) \
                    if name in referenced or isinstance(
                        node, ast.AugAssign) else set()
                if uid_hit is not None:
                    uid_sigs[name] = kept | {uid_hit[1]}
                elif kept:
                    uid_sigs[name] = kept
                else:
                    uid_sigs.pop(name, None)
                hit = _repeated_value_line(value, pair_names, name)
                carried = set()
                if not has_zip or hit is not None:
                    for ref in referenced:
                        carried |= tainted.get(ref, set())
                if isinstance(node, ast.AugAssign):
                    carried |= tainted.get(name, set())
                if hit is not None:
                    carried.add(hit)
                if carried:
                    tainted[name] = carried
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
        return lines

    lines = []
    module_state = ({}, {}, set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, uid_sigs, pair_names = module_state
            lines += run_scope(
                scope_events,
                {k: set(v) for k, v in tainted.items()},
                {k: set(v) for k, v in uid_sigs.items()},
                set(pair_names))
    return lines


def _is_len_of(node, source):
    """True for len(source) / -len(source) / len(source) * k."""
    if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)):
        return _is_len_of(node.operand, source)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return (_is_len_of(node.left, source)
                and _literal_int(node.right) is not None) or (
            _is_len_of(node.right, source)
            and _literal_int(node.left) is not None)
    return isinstance(node, ast.Call) \
        and _call_name(node) == "len" and len(node.args) == 1 \
        and ast.dump(node.args[0]) == ast.dump(source)


def _roll_shift(node, source):
    """Roll-shift signature, or None if provably identity.

    A literal shift of 0 and a shift by len(source) (or a
    literal multiple of it, either sign) rotate the vector
    back onto itself, so neither misaligns miners; a
    one-element tuple/list ((1,)) unwraps to its element.
    Any other literal keeps its value and a non-literal
    shift keeps its source dump, so a paired UID roll with
    the same shift expression suppresses the finding.
    """
    if isinstance(node, (ast.List, ast.Tuple)):
        if len(node.elts) == 1:
            return _roll_shift(node.elts[0], source)
        return None
    if _is_len_of(node, source):
        return None
    literal = _literal_int(node)
    if literal is not None:
        return ("lit", literal) if literal != 0 else None
    if _number_literal_value(node) is not None:
        return None  # non-integer literal shift: not a roll
    return ("expr", ast.dump(node))


def _roll_axis_ok(node):
    """True unless axis/dims provably names a non-zero axis."""
    if node is None:
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return len(node.elts) == 1 and _roll_axis_ok(node.elts[0])
    return _literal_int(node) in (None, 0)


def _roll_source(node, pair_names):
    """(source, signature) for a provable cyclic shift.

    Forms: np.roll(scores, 1) / torch.roll(weights, 1) /
    scores.roll(1), with shift=/shifts= keywords. The
    signature is just the shift: np, torch, and method
    rolls rotate the same direction, so a paired UID roll
    by the same shift in any form suppresses the finding,
    while a different shift (1 vs 2, 1 vs -1) still
    mispairs. A provably non-zero axis/dims is not flagged:
    that rotates a multi-dimensional array, not provably
    the one-dimensional miner vector.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "roll":
        return None
    receiver = node.func.value
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if isinstance(receiver, ast.Name) and receiver.id in (
            "np", "numpy", "torch"):
        source = node.args[0] if node.args else keywords.get(
            "a", keywords.get("input"))
        shift = node.args[1] if len(node.args) >= 2 else keywords.get(
            "shift", keywords.get("shifts"))
        axis = node.args[2] if len(node.args) >= 3 else keywords.get(
            "axis", keywords.get("dims", keywords.get("dim")))
    else:
        source = receiver
        shift = node.args[0] if node.args else keywords.get(
            "shift", keywords.get("shifts"))
        axis = node.args[1] if len(node.args) >= 2 else keywords.get(
            "dims", keywords.get("dim", keywords.get("axis")))
    if source is None or shift is None or not _roll_axis_ok(axis):
        return None
    shift_sig = _roll_shift(shift, source)
    if shift_sig is None:
        return None
    return source, ("roll", shift_sig)


def _rolled_value_line(node, pair_names, target_name=None,
                       uid_side=False):
    """(line, signature) of a roll producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.roll(...)), normalize(scores.roll(1)),
    .tolist(), [w / total for w in np.roll(...)]). A
    reduction wrapper (len(np.roll(...))) carries no
    pairing. Rolling an already sorted/permuted/resized/
    filtered/deduplicated/merged/repeated vector, or
    sorting/deduplicating/filtering the rolled result, is
    INC022-INC028, not a second finding here. Rolling
    uid/weight pairs (np.roll(pairs, 1)) is clean on the
    weight side -- both sides move together and unzip
    afterwards -- and counts as the paired roll on the UID
    side. On the weight side the rolled source must be
    weight/score-named (or land in a weight/score target),
    so rolling unknown lists for display stays clean; on
    the UID side a UID-named source or target marks the
    paired roll that suppresses the hit.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool"):
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    found = _roll_source(node, pair_names)
    if found is not None:
        source, signature = found
        is_pairs = (isinstance(source, ast.Call)
                    and _call_name(source) == "zip") or (
            isinstance(source, ast.Name)
            and source.id in pair_names)
        if is_pairs:
            return (node.lineno, signature) if uid_side else None
        if _contains_sort_or_permutation(source) \
                or _dedup_value_line(source, pair_names) is not None \
                or _resize_source(source, pair_names) is not None \
                or _filtered_value_line(
                    source, pair_names) is not None \
                or _merged_value_line(
                    source, pair_names) is not None \
                or _repeated_value_line(
                    source, pair_names) is not None \
                or _cum_source(source, pair_names) is not None:
            # Rolling a transformed vector stays
            # INC030/INC031/INC032/INC034, not a second finding here.
            return None
        if uid_side:
            named = _is_uidish_expr(source) or (
                target_name and "uid" in target_name.lower())
        else:
            named = _is_weightish_expr(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _is_uidish_expr(source))
        if named:
            return node.lineno, signature
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the roll is INC025
        for gen in node.generators:
            hit = _rolled_value_line(gen.iter, pair_names,
                                     target_name, uid_side)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            hit = _rolled_value_line(elt, pair_names,
                                     target_name, uid_side)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                hit = _rolled_value_line(child, pair_names,
                                         target_name, uid_side)
                if hit is not None:
                    return hit
        return None
    if isinstance(node, ast.Subscript) \
            and ((_literal_int(node.slice) in (1, -1) \
            and (_psd_call_source(node.value, pair_names) or _csd_call_source(node.value, pair_names)) is not None) \
            or (_literal_int(node.slice) in (2, -1) \
            and _spec_call_source(node.value, pair_names) is not None)):
        # welch(...)[1] is the PSD vector: an inner
        # transform of the source stays its own rule.
        return _rolled_value_line(node.value, pair_names,
                                     target_name, uid_side)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        for part in parts:
            hit = _rolled_value_line(part, pair_names,
                                     target_name, uid_side)
            if hit is not None:
                return hit
    return None


def _inc029_rolled_weight_lines(tree):
    """Roll lines whose weights reach set_weights (INC029).

    Cyclically shifting the weight/score vector on its own
    -- np.roll(scores, 1), torch.roll(weights, 1),
    scores.roll(1) -- keeps the length and every value, so
    all value/length guards pass, but each weight lands on
    the neighbouring miner while the submitted UID list is
    unshifted. Distinct from INC022 (sorting by value),
    INC023 (shuffle/reverse permutation), INC028 (one
    vector duplicated; length changes there, not here),
    and INC016 (no length guard at all; a proven one-sided
    roll fires even with a guard elsewhere). Narrow
    flow-based trigger per scope, in source order: only
    provable roll forms fire, the rolled value must reach
    a set_weights weights argument, and a paired UID roll
    by the same shift (uids = np.roll(uids, 1) with
    weights = torch.roll(weights, 1); a different shift
    still mispairs) suppresses it. Rolling zip pairs and
    unzipping, a shift of 0 or len(source), rolling only
    for logging, and reassigning unrolled weights are not
    flagged.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, uid_sigs, pair_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                hits = set()
                direct = _rolled_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.add(direct)
                if weights is not None:
                    for sub in ast.walk(weights):
                        if isinstance(sub, ast.Name) \
                                and sub.id in tainted:
                            hits |= tainted[sub.id]
                if not hits:
                    continue
                applied = set()
                uids = _uids_arg(node)
                direct_uid = _rolled_value_line(
                    uids, pair_names, "uids", uid_side=True)
                if direct_uid is not None:
                    applied.add(direct_uid[1])
                if uids is not None:
                    for sub in ast.walk(uids):
                        if isinstance(sub, ast.Name):
                            applied |= uid_sigs.get(sub.id, set())
                unmatched = [
                    line for line, signature in hits
                    if signature not in applied]
                if unmatched:
                    lines.append(min(unmatched))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = set()
            stack = [value]
            while stack:
                sub = stack.pop()
                if isinstance(sub, ast.Call) and _call_name(sub) \
                        in ("sum", "len", "min", "max", "any", "all",
                            "bool"):
                    continue
                if isinstance(sub, ast.Name):
                    referenced.add(sub.id)
                stack.extend(ast.iter_child_nodes(sub))
            for name in names:
                uid_hit = _rolled_value_line(
                    value, pair_names, name, uid_side=True)
                kept = uid_sigs.get(name, set()) \
                    if name in referenced or isinstance(
                        node, ast.AugAssign) else set()
                if uid_hit is not None:
                    uid_sigs[name] = kept | {uid_hit[1]}
                elif kept:
                    uid_sigs[name] = kept
                else:
                    uid_sigs.pop(name, None)
                hit = _rolled_value_line(value, pair_names, name)
                carried = set()
                if not has_zip or hit is not None:
                    for ref in referenced:
                        carried |= tainted.get(ref, set())
                if isinstance(node, ast.AugAssign):
                    carried |= tainted.get(name, set())
                if hit is not None:
                    carried.add(hit)
                if carried:
                    tainted[name] = carried
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
        return lines

    lines = []
    module_state = ({}, {}, set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, uid_sigs, pair_names = module_state
            lines += run_scope(
                scope_events,
                {k: set(v) for k, v in tainted.items()},
                {k: set(v) for k, v in uid_sigs.items()},
                set(pair_names))
    return lines


def _cumulative_axis_ok(node):
    """True only for no axis, axis=None, or a literal axis 0.

    A literal non-zero axis/dim (or a computed one) accumulates
    a multi-dimensional array along an axis that is not
    provably the one-dimensional miner vector, so it is
    deliberately not flagged.
    """
    if node is None:
        return True
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    return _literal_int(node) == 0


def _diff_axis_ok(node):
    """True only for no axis or a literal axis 0 / -1.

    np.diff/torch.diff default to the last axis (-1), which is
    the miner vector for a one-dimensional score list, and a
    pandas-style scores.diff() defaults to axis 0; both literal
    spellings therefore name the same axis. Any other literal
    or computed axis/dim (and axis=None, which np.diff
    rejects) is not provably the miner vector.
    """
    if node is None:
        return True
    return _literal_int(node) in (0, -1)


def _gradient_axis_ok(node):
    """True only for no axis, axis=None, or a literal axis 0 / -1.

    np.gradient defaults to axis=None (every axis), which for
    a one-dimensional score list is the miner vector, and
    axis 0 / -1 name that same vector. Any other literal or
    computed axis is not provably the miner vector, so it is
    deliberately not flagged.
    """
    if node is None:
        return True
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    return _literal_int(node) in (0, -1)


def _cumulative_source(node, pair_names, op):
    """(source, signature) for a provable sequence op.

    Forms: np.cumsum(scores) / numpy.cumprod(scores, axis=0) /
    torch.cumsum(weights, dim=0) / scores.cumprod(0), with
    a=/input= and axis=/dim= keywords, where op is "cumsum"
    (INC030) or "cumprod" (INC031); and np.diff(scores) /
    torch.diff(weights, dim=0) / scores.diff() for op "diff"
    (INC032), with n=/periods= and prepend=/append= keywords;
    and np.gradient(scores) / numpy.gradient(weights, axis=0)
    for op "gradient" (INC034), with f=/axis= keywords --
    only the numpy form is provable, since torch.gradient
    returns a tuple of per-axis tensors and a scores.gradient()
    method is not a numpy/pandas vector op, so neither is
    flagged. The signature is the op for the cumulative and
    gradient ops: every form of one op transforms along the
    vector in the same way, so a paired UID op of the same
    kind in any form suppresses the finding, while another op
    on the UID side does not. For diff the signature also carries
    the order n and whether prepend/append keep the length,
    because only the same differencing on the UID side pairs:
    np.diff(uids) does not suppress np.diff(weights, n=2) or a
    length-preserving np.diff(weights, prepend=0). A diff of
    order 0 is the identity and a computed order/axis is not
    provable, so neither is flagged.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr != op:
        return None
    receiver = node.func.value
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if op == "gradient":
        # np.gradient(f, *spacing, axis=None, edge_order=1):
        # positional args after f are sample spacings, not an
        # axis, and neither spacing nor edge_order changes the
        # neighbour-slope values into scores.
        if not (isinstance(receiver, ast.Name)
                and receiver.id in ("np", "numpy")):
            return None
        source = node.args[0] if node.args else keywords.get("f")
        if source is None or not _gradient_axis_ok(
                keywords.get("axis")):
            return None
        return source, (op,)
    if op != "diff":
        if isinstance(receiver, ast.Name) and receiver.id in (
                "np", "numpy", "torch"):
            source = node.args[0] if node.args else keywords.get(
                "a", keywords.get("input"))
            axis = node.args[1] if len(node.args) >= 2 \
                else keywords.get("axis", keywords.get("dim"))
        else:
            source = receiver
            axis = node.args[0] if node.args else keywords.get(
                "axis", keywords.get("dim"))
        if source is None or not _cumulative_axis_ok(axis):
            return None
        return source, (op,)
    # diff: np.diff(a, n=1, axis=-1, prepend, append) and
    # torch.diff(input, n=1, dim=-1, prepend, append) share the
    # positional layout; scores.diff(periods=1, axis=0) is the
    # pandas-style method form.
    if isinstance(receiver, ast.Name) and receiver.id in (
            "np", "numpy", "torch"):
        source = node.args[0] if node.args else keywords.get(
            "a", keywords.get("input"))
        order = node.args[1] if len(node.args) >= 2 \
            else keywords.get("n", keywords.get("periods"))
        axis = node.args[2] if len(node.args) >= 3 \
            else keywords.get("axis", keywords.get("dim"))
        prepend = node.args[3] if len(node.args) >= 4 \
            else keywords.get("prepend")
        append = node.args[4] if len(node.args) >= 5 \
            else keywords.get("append")
    else:
        source = receiver
        order = node.args[0] if node.args \
            else keywords.get("periods", keywords.get("n"))
        axis = keywords.get("axis", keywords.get("dim"))
        prepend = keywords.get("prepend")
        append = keywords.get("append")
    order_value = 1 if order is None else _literal_int(order)
    if source is None or order_value is None or order_value < 1 \
            or not _diff_axis_ok(axis):
        return None
    return source, ("diff", order_value, prepend is not None,
                    append is not None)


def _cumsum_source(node, pair_names):
    return _cumulative_source(node, pair_names, "cumsum")


def _cumprod_source(node, pair_names):
    return _cumulative_source(node, pair_names, "cumprod")


def _diff_source(node, pair_names):
    return _cumulative_source(node, pair_names, "diff")


def _gradient_source(node, pair_names):
    return _cumulative_source(node, pair_names, "gradient")


def _cum_source(node, pair_names):
    """Any sequence op (INC030 cumsum / INC031 cumprod /
    INC032 diff / INC034 gradient)."""
    return _cumsum_source(node, pair_names) \
        or _cumprod_source(node, pair_names) \
        or _diff_source(node, pair_names) \
        or _gradient_source(node, pair_names)


def _cumulative_weightish(node, pair_names, op):
    """True for a sequence op on a weight/score vector,
    including one nested inside another sequence op
    (np.diff(np.cumsum(scores)) is still the weight vector)."""
    found = _cumulative_source(node, pair_names, op)
    return found is not None and (
        _is_weightish_expr(found[0])
        or _cum_weightish(found[0], pair_names)
        or _argsort_weightish(found[0], pair_names)
        or _argpartition_weightish(found[0], pair_names)
        or _partition_weightish(found[0], pair_names) \
                or _nonzero_weightish(found[0], pair_names) or _bin_weightish(found[0], pair_names) or _count_weightish(found[0], pair_names) or _conv_weightish(found[0], pair_names) or _interp_weightish(found[0], pair_names) or _fft_weightish(found[0], pair_names) or _dct_weightish(found[0], pair_names) or _dst_weightish(found[0], pair_names) or _hfft_weightish(found[0], pair_names) or _dctn_weightish(found[0], pair_names) or _fft2_weightish(found[0], pair_names))


def _cumsum_weightish(node, pair_names):
    return _cumulative_weightish(node, pair_names, "cumsum")


def _cumprod_weightish(node, pair_names):
    return _cumulative_weightish(node, pair_names, "cumprod")


def _diff_weightish(node, pair_names):
    return _cumulative_weightish(node, pair_names, "diff")


def _gradient_weightish(node, pair_names):
    return _cumulative_weightish(node, pair_names, "gradient")


def _cum_weightish(node, pair_names):
    """Any sequence op on a weight/score vector."""
    return _cumsum_weightish(node, pair_names) \
        or _cumprod_weightish(node, pair_names) \
        or _diff_weightish(node, pair_names) \
        or _gradient_weightish(node, pair_names)


def _cumulative_value_line(node, pair_names, op, target_name=None,
                           uid_side=False):
    """(line, signature) of a sequence op producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.cumsum(...)), normalize(scores.cumprod(0)),
    .tolist(), [w / total for w in np.diff(...)]). A
    reduction wrapper (len(np.cumsum(...)),
    sum(np.diff(...))) carries no pairing. Applying the op to
    an already sorted/permuted/resized/filtered/deduplicated/
    merged/repeated/rolled vector, or sorting/deduplicating/
    filtering/merging the result, is INC022-INC029, not a
    second finding here; repeating or rolling the result stays
    this rule (INC028/INC029 deliberately leave it here).
    Nesting another sequence op inside (np.cumprod(
    np.cumsum(scores)) is INC030 only, np.diff(np.cumsum(
    scores)) is INC030 only, np.cumsum(np.diff(scores)) is
    INC032 only, np.gradient(np.diff(scores)) is INC032 only,
    np.diff(np.gradient(scores)) is INC034 only) likewise
    stays the inner op's rule; nesting the same op
    (np.diff(np.diff(scores))) is still this rule.
    Applying the op to uid/weight pairs (np.diff(pairs,
    axis=0)) is clean on the weight side -- both sides move
    together and unzip afterwards -- and counts as the paired
    transform on the UID side. On the weight side the source
    must be weight/score-named (or land in a weight/score
    target), so transforming unknown lists for display stays
    clean; on the UID side a UID-named source or target marks
    the paired transform that suppresses the hit.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool"):
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    found = _cumulative_source(node, pair_names, op)
    if found is not None:
        source, signature = found
        is_pairs = (isinstance(source, ast.Call)
                    and _call_name(source) == "zip") or (
            isinstance(source, ast.Name)
            and source.id in pair_names)
        if is_pairs:
            return (node.lineno, signature) if uid_side else None
        other_ops = [other for other in ("cumsum", "cumprod",
                                         "diff", "gradient")
                     if other != op]
        if _contains_sort_or_permutation(source) \
                or _dedup_value_line(source, pair_names) is not None \
                or _resize_source(source, pair_names) is not None \
                or _filtered_value_line(
                    source, pair_names) is not None \
                or _merged_value_line(
                    source, pair_names) is not None \
                or _repeated_value_line(
                    source, pair_names) is not None \
                or _rolled_value_line(
                    source, pair_names) is not None \
                or any(_cumulative_value_line(
                    source, pair_names, other, target_name,
                    uid_side) is not None for other in other_ops):
            return None
        same_op = _cumulative_value_line(
            source, pair_names, op, target_name, uid_side)
        if uid_side:
            named = _is_uidish_expr(source) or same_op is not None \
                or (target_name and "uid" in target_name.lower())
        else:
            named = _is_weightish_expr(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) \
                or same_op is not None or (
                target_name and _is_weight_name(target_name)
                and not _is_uidish_expr(source))
        if named:
            return node.lineno, signature
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        for gen in node.generators:
            hit = _cumulative_value_line(gen.iter, pair_names, op,
                                         target_name, uid_side)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            hit = _cumulative_value_line(elt, pair_names, op,
                                         target_name, uid_side)
            if hit is not None:
                return hit
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                hit = _cumulative_value_line(child, pair_names, op,
                                             target_name, uid_side)
                if hit is not None:
                    return hit
        return None
    if isinstance(node, ast.Subscript) \
            and ((_literal_int(node.slice) in (1, -1) \
            and (_psd_call_source(node.value, pair_names) or _csd_call_source(node.value, pair_names)) is not None) \
            or (_literal_int(node.slice) in (2, -1) \
            and _spec_call_source(node.value, pair_names) is not None)):
        # welch(...)[1] is the PSD vector: an inner
        # transform of the source stays its own rule.
        return _cumulative_value_line(node.value, pair_names, op,
                                         target_name, uid_side)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        for part in parts:
            hit = _cumulative_value_line(part, pair_names, op,
                                         target_name, uid_side)
            if hit is not None:
                return hit
    return None


def _cumsum_value_line(node, pair_names, target_name=None,
                       uid_side=False):
    return _cumulative_value_line(node, pair_names, "cumsum",
                                  target_name, uid_side)


def _cumprod_value_line(node, pair_names, target_name=None,
                        uid_side=False):
    return _cumulative_value_line(node, pair_names, "cumprod",
                                  target_name, uid_side)


def _diff_value_line(node, pair_names, target_name=None,
                     uid_side=False):
    return _cumulative_value_line(node, pair_names, "diff",
                                  target_name, uid_side)


def _gradient_value_line(node, pair_names, target_name=None,
                         uid_side=False):
    return _cumulative_value_line(node, pair_names, "gradient",
                                  target_name, uid_side)


def _inc_cumulative_weight_lines(tree, op):
    """Sequence-op lines whose weights reach set_weights.

    Cumulatively summing (INC030, np.cumsum(scores)) or
    cumulatively multiplying (INC031, np.cumprod(scores))
    the weight/score vector on its own keeps the length,
    so every length guard passes, but each submitted
    weight becomes a running total/product of its own and
    every earlier miner's score. Differencing it on its
    own (INC032, np.diff(scores)) shrinks the length by
    the order (unless prepend/append keep it) and each
    submitted weight becomes the gap between two
    neighbouring miners' scores, which can also go
    negative. Taking its gradient on its own (INC034,
    np.gradient(scores)) keeps the length, so length
    guards pass, but each submitted weight becomes the
    slope between the neighbouring miners' scores (central
    differences inside, one-sided at the edges) instead of
    that miner's own score: a plateau of equal top scores
    gets ~0 and a miner below both neighbours goes
    negative. Narrow flow-based trigger per scope, in
    source order: only provable forms fire (cumulative
    ops on axis 0 or no axis; diff of literal order >= 1
    on axis 0/-1 or no axis; numpy gradient on axis
    0/-1/None or no axis), the transformed value must
    reach a set_weights weights argument, and a paired UID
    op with the same signature suppresses it (a UID cumsum
    does not suppress a weight cumprod, diff, or gradient,
    and a UID diff of a different order or length handling
    does not suppress a weight diff). Transforming zip pairs and
    unzipping, a non-vector axis, transforming only for
    logging/a reduction, and reassigning plain weights are
    not flagged.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, uid_sigs, pair_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                hits = set()
                direct = _cumulative_value_line(
                    weights, pair_names, op, "weights")
                if direct is not None:
                    hits.add(direct)
                if weights is not None:
                    for sub in ast.walk(weights):
                        if isinstance(sub, ast.Name) \
                                and sub.id in tainted:
                            hits |= tainted[sub.id]
                if not hits:
                    continue
                applied = set()
                uids = _uids_arg(node)
                direct_uid = _cumulative_value_line(
                    uids, pair_names, op, "uids", uid_side=True)
                if direct_uid is not None:
                    applied.add(direct_uid[1])
                if uids is not None:
                    for sub in ast.walk(uids):
                        if isinstance(sub, ast.Name):
                            applied |= uid_sigs.get(sub.id, set())
                unmatched = [
                    line for line, signature in hits
                    if signature not in applied]
                if unmatched:
                    lines.append(min(unmatched))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = set()
            stack = [value]
            while stack:
                sub = stack.pop()
                if isinstance(sub, ast.Call) and _call_name(sub) \
                        in ("sum", "len", "min", "max", "any", "all",
                            "bool"):
                    continue
                if isinstance(sub, ast.Name):
                    referenced.add(sub.id)
                stack.extend(ast.iter_child_nodes(sub))
            for name in names:
                uid_hit = _cumulative_value_line(
                    value, pair_names, op, name, uid_side=True)
                kept = uid_sigs.get(name, set()) \
                    if name in referenced or isinstance(
                        node, ast.AugAssign) else set()
                if uid_hit is not None:
                    uid_sigs[name] = kept | {uid_hit[1]}
                elif kept:
                    uid_sigs[name] = kept
                else:
                    uid_sigs.pop(name, None)
                hit = _cumulative_value_line(value, pair_names, op, name)
                carried = set()
                if not has_zip or hit is not None:
                    for ref in referenced:
                        carried |= tainted.get(ref, set())
                if isinstance(node, ast.AugAssign):
                    carried |= tainted.get(name, set())
                if hit is not None:
                    carried.add(hit)
                if carried:
                    tainted[name] = carried
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
        return lines

    lines = []
    module_state = ({}, {}, set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, uid_sigs, pair_names = module_state
            lines += run_scope(
                scope_events,
                {k: set(v) for k, v in tainted.items()},
                {k: set(v) for k, v in uid_sigs.items()},
                set(pair_names))
    return lines

def _inc030_cumsum_weight_lines(tree):
    return _inc_cumulative_weight_lines(tree, "cumsum")


def _inc031_cumprod_weight_lines(tree):
    return _inc_cumulative_weight_lines(tree, "cumprod")


def _inc032_diff_weight_lines(tree):
    return _inc_cumulative_weight_lines(tree, "diff")


def _inc034_gradient_weight_lines(tree):
    return _inc_cumulative_weight_lines(tree, "gradient")


def _argsort_axis_ok(node):
    """True only for no axis, axis=None, or a literal axis 0 / -1.

    np.argsort/torch.argsort default to the last axis (-1),
    which is the miner vector for a one-dimensional score
    list, and axis 0 names the same vector; axis=None
    flattens first, which for that vector is identical.
    Any other literal or computed axis/dim is not provably
    the miner vector, so it is deliberately not flagged.
    """
    if node is None:
        return True
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    return _literal_int(node) in (0, -1)


def _argsort_source(node, pair_names):
    """Source expr of a provable argsort, else None.

    Forms: np.argsort(scores) / numpy.argsort(-scores) /
    torch.argsort(weights, descending=True) / scores.argsort()
    / weights.argsort(dim=0), with a=/input= and axis=/dim=
    keywords. argsort returns the permutation indices that
    would sort the source (0..n-1), never the values. A
    nested argsort -- np.argsort(np.argsort(scores)) -- is
    the per-miner rank vector aligned to the UID order, a
    legitimate rank-weighting idiom, so it returns None.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "argsort":
        return None
    receiver = node.func.value
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if isinstance(receiver, ast.Name) and receiver.id in (
            "np", "numpy", "torch"):
        source = node.args[0] if node.args else keywords.get(
            "a", keywords.get("input"))
        axis = node.args[1] if len(node.args) >= 2 \
            else keywords.get("axis", keywords.get("dim"))
    else:
        source = receiver
        axis = node.args[0] if node.args \
            else keywords.get("axis", keywords.get("dim"))
    if source is None or not _argsort_axis_ok(axis):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "argsort":
        return None  # double argsort is ranks, not indices
    return source


def _argsort_source_weightish(node):
    """Weight/score-named argsort source, incl. -scores and
    scaled/shifted scores (np.argsort(-scores) is the usual
    descending-order idiom and still returns indices)."""
    if _is_weightish_expr(node):
        return True
    if isinstance(node, (ast.UnaryOp, ast.BinOp)):
        return any(_argsort_source_weightish(child)
                   for child in ast.iter_child_nodes(node)
                   if isinstance(child, ast.expr))
    return False


def _argsort_weightish(node, pair_names):
    """True for an argsort of a weight/score vector."""
    source = _argsort_source(node, pair_names)
    return source is not None \
        and _argsort_source_weightish(source)


def _comp_index_use(node):
    """True when a comprehension uses its loop variable only
    as an index into another vector ([scores[i] for i in
    order]): the argsort permutation is applied to values,
    which is the correct paired idiom, not sent as weights.
    """
    loop_vars = set()
    for gen in node.generators:
        loop_vars |= set(_loop_target_names(gen.target))
    if not loop_vars:
        return False
    for sub in ast.walk(node.elt):
        if isinstance(sub, ast.Subscript) and any(
                isinstance(part, ast.Name)
                and part.id in loop_vars
                for part in ast.walk(sub.slice)):
            return True
        if isinstance(sub, ast.Call) and _call_name(sub) in (
                "take", "index_select", "gather") and any(
                isinstance(part, ast.Name)
                and part.id in loop_vars
                for arg in sub.args[1:]
                for part in ast.walk(arg)):
            return True
    return False


def _argsort_value_line(node, pair_names, target_name=None):
    """Line of an argsort producing this value, else None.

    Unwraps conversion/normalization wrappers
    (list(np.argsort(scores)), normalize(scores.argsort()),
    .tolist(), np.argsort(scores) / len(scores),
    [float(i) for i in np.argsort(scores)]). A reduction
    wrapper (len(np.argsort(scores))) carries no pairing.
    Sorting/reversing/slicing/filtering/deduplicating/
    merging/repeating/rolling/accumulating/differencing the
    argsort result (or taking its gradient), or argsorting
    an already transformed vector, is INC022-INC032/INC034,
    not a second
    finding here. Applying the permutation to values --
    scores[np.argsort(-scores)], np.take(scores, order),
    [scores[i] for i in order] -- is the correct paired
    idiom and returns None. The source must be
    weight/score-named (or land in a weight/score target
    from a non-UID source), so argsorting unknown lists
    for display, and argsorting the UID list itself,
    stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip"):
        return None
    if isinstance(node, ast.Call) \
            and _call_name(node) == "argpartition":
        # Argpartitioning an argsort result is INC035 (the
        # outer index op), not a second finding here.
        return None
    if _partition_source(node, pair_names) is not None:
        # Partitioning an argsort result is INC036 (the
        # outer partial permutation), not a second finding.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an argsort result are INC037
        # (the outer index op), not a second finding here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of this result are INC038 (the outer
        # index op), not a second finding here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of this result is
        # INC040 (the outer mixing op), not a second
        # finding here; an unproven form (identity
        # kernel, torch.convolve) is not suppressed.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of this result is INC041 (the
        # outer resampling op), not a second finding
        # here; an unproven form (calibration mapping,
        # torch.interp) is not suppressed.
        return None
    if _fft_source(node, pair_names) is not None \
            or _dct_source(node, pair_names) is not None \
            or _dst_source(node, pair_names) is not None \
            or _hfft_source(node, pair_names) is not None \
            or _dctn_source(node, pair_names) is not None \
            or _fft2_source(node, pair_names) is not None \
            or _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFT/DCT/DST/HFFT/DCTN/FFT2/FFTN magnitude of this vector is
        # INC042/INC043/INC044/INC045/INC046/INC047/INC048 (the outer transform),
        # not here.
        return None
    if _count_source(node, pair_names) is not None or (
            isinstance(node, ast.Call) and _call_name(node)
            in ("bincount", "histogram", "histc")):
        # Per-bin counts of this result are INC039 (the
        # outer count op), not a second finding here; an
        # unproven count form (weighted bincount
        # aggregation) is not unwrapped either.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    source = _argsort_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) == "argsort":
        # An argsort this rule deliberately does not prove
        # (double argsort ranks, non-vector axis): do not
        # unwrap into its argument and flag the inner call.
        return None
    if source is not None:
        if _contains_sort_or_permutation(source) \
                or _dedup_value_line(source, pair_names) is not None \
                or _resize_source(source, pair_names) is not None \
                or _filtered_value_line(
                    source, pair_names) is not None \
                or _merged_value_line(
                    source, pair_names) is not None \
                or _repeated_value_line(
                    source, pair_names) is not None \
                or _rolled_value_line(
                    source, pair_names) is not None \
                or _cum_source(source, pair_names) is not None:
            return None
        if _argsort_source_weightish(source) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _is_uidish_expr(source)):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _argsort_value_line(gen.iter, pair_names,
                                       target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # scores[order] applies the permutation (clean);
        # only the subscripted value itself can be indices.
        return _argsort_value_line(node.value, pair_names,
                                   target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _argsort_value_line(value, pair_names,
                                       target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _argsort_value_line(child, pair_names,
                                           target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _argsort_value_line(node.value, pair_names,
                                   target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _argsort_value_line(part, pair_names,
                                       target_name)
            if line is not None:
                return line
    return None


def _value_referenced_names(node):
    """Names read as values, not as indices, in an expr.

    An argsort result is a legitimate index vector until it
    is used as values: scores[order], np.take(scores,
    order), and [scores[i] for i in order] apply the
    permutation and must not carry the INC033 taint, while
    weights = order / list(order) / order / len(order)
    send the indices themselves. Reduction reads
    (len(order), sum(order)) carry no pairing either.
    """
    names = set()

    def visit(part):
        if part is None:
            return
        if isinstance(part, ast.Name):
            names.add(part.id)
            return
        if isinstance(part, ast.Subscript):
            visit(part.value)  # slice is index position
            return
        if isinstance(part, (ast.ListComp, ast.SetComp,
                             ast.GeneratorExp)):
            if not _comp_index_use(part):
                for gen in part.generators:
                    visit(gen.iter)
            visit(part.elt)
            return
        if isinstance(part, ast.Call):
            name = _call_name(part)
            if name in ("sum", "len", "min", "max", "any",
                        "all", "bool"):
                return
            if name in ("take", "index_select", "gather"):
                # First arg / receiver is the value vector;
                # the remaining args are indices.
                if isinstance(part.func, ast.Attribute) \
                        and not (isinstance(part.func.value,
                                            ast.Name)
                                 and part.func.value.id in (
                                     "np", "numpy", "torch")):
                    visit(part.func.value)
                elif part.args:
                    visit(part.args[0])
                return
            if isinstance(part.func, ast.Attribute):
                visit(part.func.value)
            for arg in part.args:
                visit(arg)
            for kw in part.keywords:
                visit(kw.value)
            return
        for child in ast.iter_child_nodes(part):
            if isinstance(child, ast.expr):
                visit(child)

    visit(node)
    return names


def _inc033_argsort_weight_lines(tree):
    """Argsort lines whose indices reach set_weights.

    Sending the argsort permutation itself as weights --
    weights = np.argsort(scores), torch.argsort(weights),
    scores.argsort() -- keeps the length, so every length
    guard passes, and the values are a permutation of
    0..n-1, so value guards pass too; but each submitted
    weight is the position of some miner in sorted order,
    not any miner's score, so reward follows sorted-order
    position instead of measured performance. Distinct
    from INC022 (sorting the values themselves; the
    multiset is the scores there, indices here) and from
    INC019/INC025 (indices/values confusion on the UID
    side; here the indices land in the weights argument).
    Narrow flow-based trigger per scope, in source order:
    only provable argsort forms on axis 0/-1 (or no axis)
    fire, the indices must reach a set_weights weights
    argument as values, and using the permutation as
    indices (order = np.argsort(-scores); uids =
    uids[order]; weights = scores[order]), the double
    argsort rank vector, a non-vector axis, argsorting
    only for logging/a reduction, and reassigning plain
    weights are not flagged.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  argpartition_names, partition_names,
                  transformed_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) == "argpartition":
                    continue  # outer index op is INC035
                if _partition_source(weights, pair_names) \
                        is not None:
                    continue  # outer partition is INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _argsort_value_line(
                    weights, pair_names, "weights")
                # weights = np.argsort(order) with order an
                # argsort result is the rank vector.
                if direct is not None and weights is not None \
                        and _argsort_source(
                            weights, pair_names) is not None \
                        and _value_referenced_names(
                            _argsort_source(weights, pair_names)
                        ) & set(tainted):
                    direct = None
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_argsort = _argsort_source(value, pair_names) \
                is not None
            is_argpartition = _argpartition_source(
                value, pair_names) is not None
            is_partition = _partition_source(
                value, pair_names) is not None
            is_transformed = _nonzero_source(
                value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            if (isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "argpartition", "partition")
                    or _nonzero_source(value, pair_names)
                    is not None
                    or _bin_source(value, pair_names)
                    is not None
                    or _count_source(value, pair_names)
                    is not None
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names) is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # Argpartitioning/partitioning an argsort
                # result into a neutral variable carries the
                # INC035/INC036 taint, not this rule's;
                # reassigning the weight vector itself keeps
                # the earlier taint, as with every other
                # transform in the chain.
                referenced = set()
            for name in names:
                line = _argsort_value_line(value, pair_names, name)
                if is_argsort and _value_referenced_names(
                        _argsort_source(value, pair_names)
                ) & (argpartition_names | partition_names
                     | transformed_names):
                    # Argsorting an argpartition/partition/
                    # nonzero/bin/count/convolution/
                    # interpolation/FFT result held in a
                    # neutral variable is still indices
                    # as values (outer index op).
                    line = value.lineno
                elif is_argsort and _value_referenced_names(
                        _argsort_source(value, pair_names)
                ) & set(tainted):
                    line = None  # rank vector via a variable
                carried = []
                if not has_zip and not is_argsort:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_argpartition:
                    argpartition_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    argpartition_names.discard(name)
                if is_partition:
                    partition_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    partition_names.discard(name)
                if is_transformed:
                    transformed_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    transformed_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set(), set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, argpartition_names, \
                partition_names, transformed_names = \
                module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(argpartition_names),
                               set(partition_names),
                               set(transformed_names))
    return lines


def _argpartition_source(node, pair_names):
    """Source expr of a provable argpartition, else None.

    Forms: np.argpartition(scores, 2) /
    numpy.argpartition(-scores, kth=-2, axis=0) /
    scores.argpartition(2), with a=/kth=/axis= keywords and
    kind=/order= ignored (they do not turn indices into
    values). argpartition returns a partially ordered
    permutation of the indices 0..n-1 -- every element
    before kth sorts before the element at kth -- never
    the values. Only the numpy forms are provable: torch
    has no argpartition, so a torch receiver is not
    flagged, and kth is required (a call without it is
    not a valid argpartition). Unlike the double argsort
    rank vector, a nested argpartition/argsort source is
    still indices, so it is not excluded here; the outer
    index op is this rule.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "argpartition":
        return None
    receiver = node.func.value
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if isinstance(receiver, ast.Name) and receiver.id in (
            "np", "numpy"):
        source = node.args[0] if node.args else keywords.get("a")
        kth = node.args[1] if len(node.args) >= 2 \
            else keywords.get("kth")
        axis = node.args[2] if len(node.args) >= 3 \
            else keywords.get("axis")
    elif isinstance(receiver, ast.Name) \
            and receiver.id == "torch":
        return None  # torch has no argpartition
    else:
        source = receiver
        kth = node.args[0] if node.args \
            else keywords.get("kth")
        axis = node.args[1] if len(node.args) >= 2 \
            else keywords.get("axis")
    if source is None or kth is None \
            or not _argsort_axis_ok(axis):
        return None
    return source


def _argpartition_weightish(node, pair_names):
    """True for an argpartition of a weight/score vector."""
    source = _argpartition_source(node, pair_names)
    return source is not None \
        and _argsort_source_weightish(source)


def _argpartition_value_line(node, pair_names, target_name=None):
    """Line of an argpartition producing this value, else None.

    Unwraps conversion/normalization wrappers
    (list(np.argpartition(scores, 2)),
    normalize(scores.argpartition(2)), .tolist(),
    np.argpartition(scores, 2) / len(scores),
    [float(i) for i in np.argpartition(scores, 2)]). A
    reduction wrapper (len(np.argpartition(scores, 2)))
    carries no pairing. Sorting/reversing/slicing/
    filtering/deduplicating/merging/repeating/rolling/
    accumulating/differencing the argpartition result (or
    taking its gradient or argsorting it), or
    argpartitioning an already transformed vector, is
    INC022-INC034, not a second finding here; slicing
    the top-k tail (np.argpartition(scores, -k)[-k:])
    sent as weights is INC024. Applying the indices to
    values -- scores[idx] with idx the sliced top-k,
    np.take(scores, idx), [scores[i] for i in idx] -- is
    the correct top-k idiom and returns None. The source
    must be weight/score-named (or land in a weight/score
    target from a non-UID source), so argpartitioning
    unknown lists for display, and argpartitioning the
    UID list itself, stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip"):
        return None
    if isinstance(node, ast.Call) \
            and _call_name(node) == "argsort":
        # Argsorting an argpartition result is INC033 (the
        # outer index op), not a second finding here.
        return None
    if _partition_source(node, pair_names) is not None:
        # Partitioning an argpartition result is INC036
        # (the outer partial permutation), not a second
        # finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an argpartition result are
        # INC037 (the outer index op), not a second
        # finding here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of this result are INC038 (the outer
        # index op), not a second finding here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of this result is
        # INC040 (the outer mixing op), not a second
        # finding here; an unproven form (identity
        # kernel, torch.convolve) is not suppressed.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of this result is INC041 (the
        # outer resampling op), not a second finding
        # here; an unproven form (calibration mapping,
        # torch.interp) is not suppressed.
        return None
    if _fft_source(node, pair_names) is not None \
            or _dct_source(node, pair_names) is not None \
            or _dst_source(node, pair_names) is not None \
            or _hfft_source(node, pair_names) is not None \
            or _dctn_source(node, pair_names) is not None \
            or _fft2_source(node, pair_names) is not None \
            or _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFT/DCT/DST/HFFT/DCTN/FFT2/FFTN magnitude of this vector is
        # INC042/INC043/INC044/INC045/INC046/INC047/INC048 (the outer transform),
        # not here.
        return None
    if _count_source(node, pair_names) is not None or (
            isinstance(node, ast.Call) and _call_name(node)
            in ("bincount", "histogram", "histc")):
        # Per-bin counts of this result are INC039 (the
        # outer count op), not a second finding here; an
        # unproven count form (weighted bincount
        # aggregation) is not unwrapped either.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    source = _argpartition_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) == "argpartition":
        # An argpartition this rule deliberately does not
        # prove (non-vector axis, torch receiver, missing
        # kth): do not unwrap into its argument and flag
        # an inner call.
        return None
    if source is not None:
        if _contains_sort_or_permutation(source) \
                or _dedup_value_line(source, pair_names) is not None \
                or _resize_source(source, pair_names) is not None \
                or _filtered_value_line(
                    source, pair_names) is not None \
                or _merged_value_line(
                    source, pair_names) is not None \
                or _repeated_value_line(
                    source, pair_names) is not None \
                or _rolled_value_line(
                    source, pair_names) is not None \
                or _cum_source(source, pair_names) is not None:
            return None
        if _argsort_source_weightish(source) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _is_uidish_expr(source)):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _argpartition_value_line(gen.iter, pair_names,
                                           target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # scores[idx] applies the indices (clean); only
        # the subscripted value itself can be indices.
        return _argpartition_value_line(node.value, pair_names,
                                       target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _argpartition_value_line(value, pair_names,
                                           target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _argpartition_value_line(child, pair_names,
                                               target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _argpartition_value_line(node.value, pair_names,
                                       target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _argpartition_value_line(part, pair_names,
                                           target_name)
            if line is not None:
                return line
    return None


def _inc035_argpartition_weight_lines(tree):
    """Argpartition lines whose indices reach set_weights.

    Sending the argpartition permutation itself as
    weights -- weights = np.argpartition(scores, 2),
    scores.argpartition(2) -- keeps the length, so every
    length guard passes, and the values are a permutation
    of 0..n-1, so value guards pass too; but the order is
    only partial (elements before kth sort before the
    element at kth, the rest is unspecified), so each
    submitted weight is an arbitrary miner index, not any
    miner's score. Distinct from INC033 (the full argsort
    permutation; here the order around kth is the only
    guarantee) and INC024 (slicing the top-k tail
    np.argpartition(scores, -k)[-k:] and sending that is
    the resize rule; sending the whole permutation is
    this rule). Narrow flow-based trigger per scope, in
    source order: only provable numpy argpartition forms
    with a kth on axis 0/-1/None (or no axis) fire, the
    indices must reach a set_weights weights argument as
    values, and selecting top-k then applying the indices
    to both sides (idx = np.argpartition(scores, -k)[-k:];
    uids = uids[idx]; weights = scores[idx]), a
    non-vector axis, argpartitioning only for logging/a
    reduction, and reassigning plain weights are not
    flagged.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  argsort_names, partition_names,
                  transformed_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) == "argsort":
                    continue  # outer index op is INC033
                if _partition_source(weights, pair_names) \
                        is not None:
                    continue  # outer partition is INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _argpartition_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_argsort = _argsort_source(value, pair_names) \
                is not None
            is_argpartition = _argpartition_source(
                value, pair_names) is not None
            is_partition = _partition_source(
                value, pair_names) is not None
            is_transformed = _nonzero_source(
                value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            if (isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "argsort", "partition")
                    or _nonzero_source(value, pair_names)
                    is not None
                    or _bin_source(value, pair_names)
                    is not None
                    or _count_source(value, pair_names)
                    is not None
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names) is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # Argsorting/partitioning an argpartition
                # result into a neutral variable carries the
                # INC033/INC036 taint, not this rule's;
                # reassigning the weight vector itself keeps
                # the earlier taint, as with every other
                # transform in the chain.
                referenced = set()
            for name in names:
                line = _argpartition_value_line(value, pair_names,
                                               name)
                if is_argpartition and _value_referenced_names(
                        _argpartition_source(value, pair_names)
                ) & (argsort_names | partition_names
                     | transformed_names):
                    # Argpartitioning an argsort/partition/
                    # nonzero/bin/count/convolution/
                    # interpolation/FFT result held in a
                    # neutral variable is still indices
                    # as values (outer index op).
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_argsort:
                    argsort_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    argsort_names.discard(name)
                if is_partition:
                    partition_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    partition_names.discard(name)
                if is_transformed:
                    transformed_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    transformed_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set(), set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, argsort_names, \
                partition_names, transformed_names = \
                module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(argsort_names),
                               set(partition_names),
                               set(transformed_names))
    return lines



def _partition_source(node, pair_names):
    """Source expr of a provable np.partition, else None.

    Forms: np.partition(scores, 2) /
    numpy.partition(-scores, kth=-2, axis=0), with a=/kth=/
    axis= keywords and kind=/order= ignored (they do not
    restore the pairing). partition returns the values
    themselves partially permuted -- every element before
    kth is <= the element at kth, the rest unspecified --
    so the multiset and length are unchanged but each
    position holds another miner's score. Only the numpy
    functional form is provable: torch has no partition,
    and the ndarray method scores.partition(2) rearranges
    in place and returns None, so neither is flagged, and
    kth is required (a call without it is not a valid
    partition). Partitioning uid/weight pairs returns
    None: both sides move together. A nested argsort/
    argpartition/partition source is still the outer
    partial permutation, so it is not excluded here.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "partition":
        return None
    receiver = node.func.value
    if not (isinstance(receiver, ast.Name)
            and receiver.id in ("np", "numpy")):
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    source = node.args[0] if node.args else keywords.get("a")
    kth = node.args[1] if len(node.args) >= 2 \
        else keywords.get("kth")
    axis = node.args[2] if len(node.args) >= 3 \
        else keywords.get("axis")
    if source is None or kth is None \
            or not _argsort_axis_ok(axis):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _partition_weightish(node, pair_names):
    """True for a partition of a weight/score vector."""
    source = _partition_source(node, pair_names)
    return source is not None \
        and _argsort_source_weightish(source)


def _partition_value_line(node, pair_names, target_name=None):
    """Line of a partition producing this value, else None.

    Unwraps conversion/normalization wrappers
    (list(np.partition(scores, 2)),
    normalize(np.partition(scores, -2)), .tolist(),
    np.partition(scores, 2) / len(scores),
    [float(w) for w in np.partition(scores, 2)]). A
    reduction wrapper (len(np.partition(scores, 2)))
    carries no pairing. Sorting/reversing/slicing/
    filtering/deduplicating/merging/repeating/rolling/
    accumulating/differencing the partition result (or
    taking its gradient or argsorting/argpartitioning
    it), or partitioning an already transformed vector,
    is INC022-INC035, not a second finding here; slicing
    the top-k values tail (np.partition(scores, -k)[-k:])
    sent as weights is INC024, while reading one element
    as a threshold (np.partition(scores, -k)[-k]) and
    then selecting both sides by mask never sends the
    partitioned vector. The source must be
    weight/score-named (or land in a weight/score target
    from a non-UID source), so partitioning unknown
    lists for display, and partitioning the UID list
    itself, stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition"):
        # Argsorting/argpartitioning a partition result is
        # INC033/INC035 (the outer index op), not a second
        # finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a partition result are INC037
        # (the outer index op), not a second finding here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of this result are INC038 (the outer
        # index op), not a second finding here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of this result is
        # INC040 (the outer mixing op), not a second
        # finding here; an unproven form (identity
        # kernel, torch.convolve) is not suppressed.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of this result is INC041 (the
        # outer resampling op), not a second finding
        # here; an unproven form (calibration mapping,
        # torch.interp) is not suppressed.
        return None
    if _fft_source(node, pair_names) is not None \
            or _dct_source(node, pair_names) is not None \
            or _dst_source(node, pair_names) is not None \
            or _hfft_source(node, pair_names) is not None \
            or _dctn_source(node, pair_names) is not None \
            or _fft2_source(node, pair_names) is not None \
            or _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFT/DCT/DST/HFFT/DCTN/FFT2/FFTN magnitude of this vector is
        # INC042/INC043/INC044/INC045/INC046/INC047/INC048 (the outer transform),
        # not here.
        return None
    if _count_source(node, pair_names) is not None or (
            isinstance(node, ast.Call) and _call_name(node)
            in ("bincount", "histogram", "histc")):
        # Per-bin counts of this result are INC039 (the
        # outer count op), not a second finding here; an
        # unproven count form (weighted bincount
        # aggregation) is not unwrapped either.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    source = _partition_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) == "partition":
        # A partition this rule deliberately does not
        # prove (non-vector axis, torch/method receiver,
        # missing kth): do not unwrap into its argument
        # and flag an inner call.
        return None
    if source is not None:
        if _contains_sort_or_permutation(source) \
                or _dedup_value_line(source, pair_names) is not None \
                or _resize_source(source, pair_names) is not None \
                or _filtered_value_line(
                    source, pair_names) is not None \
                or _merged_value_line(
                    source, pair_names) is not None \
                or _repeated_value_line(
                    source, pair_names) is not None \
                or _rolled_value_line(
                    source, pair_names) is not None \
                or _cum_source(source, pair_names) is not None:
            return None
        if _argsort_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _is_uidish_expr(source)):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _partition_value_line(gen.iter, pair_names,
                                         target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # scores[idx] applies indices (clean); only the
        # subscripted value itself can be partitioned.
        return _partition_value_line(node.value, pair_names,
                                     target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _partition_value_line(value, pair_names,
                                         target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _partition_value_line(child, pair_names,
                                             target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _partition_value_line(node.value, pair_names,
                                     target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _partition_value_line(part, pair_names,
                                         target_name)
            if line is not None:
                return line
    return None


def _inc036_partition_weight_lines(tree):
    """Partition lines whose values reach set_weights.

    Sending the partitioned values themselves as weights
    -- weights = np.partition(scores, kth) -- keeps the
    length and the exact multiset of scores, so every
    length/value guard passes, but the order is only
    partial (elements before kth are <= the element at
    kth, the rest unspecified), so each submitted weight
    is some other miner's score and reward follows the
    partial permutation instead of measured performance.
    Distinct from INC022 (full sort of the values; the
    partial order here is not even sorted), INC035
    (argpartition indices; the values themselves here),
    and INC024 (slicing the top-k values tail
    np.partition(scores, -k)[-k:] and sending that is
    the resize rule; sending the whole partitioned
    vector is this rule). Narrow flow-based trigger per
    scope, in source order: only provable numpy
    partition forms with a kth on axis 0/-1/None (or no
    axis) fire, the values must reach a set_weights
    weights argument, and reading a threshold from the
    partition then selecting both sides by mask, a
    non-vector axis, partitioning only for logging/a
    reduction, and reassigning plain weights are not
    flagged. Partitioning the UID side does not
    suppress it: the two partial orders are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition"):
                    continue  # outer index op INC033/INC035
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _partition_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_partition = _partition_source(
                value, pair_names) is not None
            if (isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "argsort", "argpartition")
                    or _nonzero_source(value, pair_names)
                    is not None
                    or _bin_source(value, pair_names)
                    is not None
                    or _count_source(value, pair_names)
                    is not None
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names) is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # Argsorting/argpartitioning a partition
                # result into a neutral variable carries
                # the INC033/INC035 taint, not this rule's;
                # reassigning the weight vector itself
                # keeps the earlier taint, as with every
                # other transform in the chain.
                referenced = set()
            for name in names:
                line = _partition_value_line(value, pair_names,
                                             name)
                if is_partition and _value_referenced_names(
                        _partition_source(value, pair_names)
                ) & permuted_names:
                    # Partitioning an argsort/argpartition/
                    # partition/nonzero/bin/count/
                    # convolution/interpolation/FFT result
                    # held in a neutral variable is still
                    # the outer partial permutation.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines


def _nonzero_core(node, pair_names):
    """(source, kind) of a provable nonzero-index call.

    Forms: np.flatnonzero(scores > 0) (kind flatnonzero),
    np.nonzero(scores) (nonzero_np, a tuple of index
    arrays), torch.nonzero(scores) / scores.nonzero() /
    (scores > 0).nonzero() (nonzero_torch, an N x 1 index
    matrix), np.argwhere(scores > 0) (argwhere, also
    N x 1). Every form returns the positions of the
    qualifying miners, never their scores. Extra
    positional arguments are not a valid call in any of
    these APIs, so they are not provable. Indexing
    uid/weight pairs returns None: both sides move
    together.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in (
                "nonzero", "flatnonzero", "argwhere"):
        return None
    name = node.func.attr
    receiver = node.func.value
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if isinstance(receiver, ast.Name) and receiver.id in (
            "np", "numpy"):
        if len(node.args) > 1:
            return None
        source = node.args[0] if node.args \
            else keywords.get("a")
        kind = {"flatnonzero": "flatnonzero",
                "nonzero": "nonzero_np",
                "argwhere": "argwhere"}[name]
    elif isinstance(receiver, ast.Name) \
            and receiver.id == "torch" and name == "nonzero":
        if len(node.args) > 1:
            return None
        source = node.args[0] if node.args \
            else keywords.get("input")
        kind = "nonzero_torch"
    elif name == "nonzero" and not node.args:
        source = receiver
        kind = "nonzero_torch"
    else:
        return None
    if source is None:
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source, kind


def _nonzero_source(node, pair_names):
    """Source expr of provable nonzero indices, else None.

    The core call itself, plus the unwrappings that turn
    it into a plain index vector: np.nonzero(scores)[0],
    np.argwhere(scores > 0).flatten() / .ravel() /
    .squeeze() / [:, 0], torch.nonzero(scores).flatten(),
    scores.nonzero().squeeze(1). A squeeze of axis 0 on an
    N x 1 matrix is not that vector, so it is not
    provable here.
    """
    core = _nonzero_core(node, pair_names)
    if core is not None:
        return core[0]
    if isinstance(node, ast.Subscript):
        inner = _nonzero_core(node.value, pair_names)
        if inner is None:
            return None
        source, kind = inner
        if kind == "nonzero_np" \
                and _literal_int(node.slice) in (0, -1):
            return source
        if kind in ("argwhere", "nonzero_torch") \
                and isinstance(node.slice, ast.Tuple) \
                and len(node.slice.elts) == 2 \
                and isinstance(node.slice.elts[0], ast.Slice) \
                and _literal_int(node.slice.elts[1]) in (0, -1):
            return source
        return None
    if isinstance(node, ast.Call) \
            and isinstance(node.func, ast.Attribute) \
            and node.func.attr in ("flatten", "ravel",
                                   "squeeze"):
        inner = _nonzero_core(node.func.value, pair_names)
        if inner is None or inner[1] == "nonzero_np":
            return None
        if node.func.attr == "squeeze":
            axis = node.args[0] if node.args else {
                kw.arg: kw.value for kw in node.keywords
            }.get("dim")
            if axis is not None \
                    and _literal_int(axis) not in (1, -1):
                return None
        elif node.args:
            return None
        return inner[0]
    return None


def _nonzero_source_weightish(node):
    """Weight/score named anywhere in a nonzero condition
    (scores, scores > 0, mask built from scores[mask])."""
    if isinstance(node, ast.Name):
        return _is_weight_name(node.id)
    if isinstance(node, ast.Attribute) \
            and _is_weight_name(node.attr):
        return True
    return any(_nonzero_source_weightish(child)
               for child in ast.iter_child_nodes(node)
               if isinstance(child, ast.expr))


def _nonzero_source_uidish(node):
    """UID named anywhere in a nonzero condition."""
    if isinstance(node, ast.Name):
        return "uid" in node.id.lower()
    if isinstance(node, ast.Attribute) \
            and "uid" in node.attr.lower():
        return True
    return any(_nonzero_source_uidish(child)
               for child in ast.iter_child_nodes(node)
               if isinstance(child, ast.expr))


def _nonzero_weightish(node, pair_names):
    """True for nonzero indices of a weight/score vector."""
    source = _nonzero_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _nonzero_value_line(node, pair_names, target_name=None):
    """Line of nonzero indices producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.flatnonzero(scores > 0)),
    normalize(np.nonzero(scores)[0]), .tolist(),
    np.flatnonzero(scores > 0) / len(scores),
    [float(i) for i in np.flatnonzero(scores > 0)]). A
    reduction wrapper (len(np.flatnonzero(scores > 0)))
    carries no pairing. Sorting/reversing/slicing/
    filtering/deduplicating/merging/repeating/rolling/
    accumulating/differencing the index vector (or taking
    its gradient or argsorting/argpartitioning/
    partitioning it) is INC022-INC036, not a second
    finding here; a bare already-transformed vector
    inside the nonzero (np.flatnonzero(np.cumsum(scores)))
    likewise stays the inner transform's rule, while a
    condition built from transformed scores
    (np.flatnonzero(np.sort(scores) > 0)) sends indices
    and is this rule. Nonzero over an argsort/
    argpartition/partition result is this rule (the outer
    index op). Applying the indices to values --
    scores[np.flatnonzero(scores > 0)], np.take(scores,
    idx), [scores[i] for i in idx] -- is the correct
    paired idiom and returns None. The condition must
    name weights/scores (or land in a weight/score target
    from a non-UID condition), so indexing unknown lists
    for display, and indexing the UID list itself, stay
    clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning an index
        # vector is INC033/INC035/INC036 (the outer op),
        # not a second finding here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of an index vector are INC038 (the
        # outer index op), not a second finding here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of this result is
        # INC040 (the outer mixing op), not a second
        # finding here; an unproven form (identity
        # kernel, torch.convolve) is not suppressed.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of this result is INC041 (the
        # outer resampling op), not a second finding
        # here; an unproven form (calibration mapping,
        # torch.interp) is not suppressed.
        return None
    if _fft_source(node, pair_names) is not None \
            or _dct_source(node, pair_names) is not None \
            or _dst_source(node, pair_names) is not None \
            or _hfft_source(node, pair_names) is not None \
            or _dctn_source(node, pair_names) is not None \
            or _fft2_source(node, pair_names) is not None \
            or _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFT/DCT/DST/HFFT/DCTN/FFT2/FFTN magnitude of this vector is
        # INC042/INC043/INC044/INC045/INC046/INC047/INC048 (the outer transform),
        # not here.
        return None
    if _count_source(node, pair_names) is not None or (
            isinstance(node, ast.Call) and _call_name(node)
            in ("bincount", "histogram", "histc")):
        # Per-bin counts of this result are INC039 (the
        # outer count op), not a second finding here; an
        # unproven count form (weighted bincount
        # aggregation) is not unwrapped either.
        return None
    source = _nonzero_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in (
                "nonzero", "flatnonzero", "argwhere",
                "flatten", "ravel", "squeeze"):
        # A nonzero form this rule deliberately does not
        # prove (torch.flatnonzero, extra arguments,
        # squeeze of the wrong axis): do not unwrap into
        # its argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _nonzero_value_line(gen.iter, pair_names,
                                       target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # scores[idx] applies indices (clean); only the
        # subscripted value itself can be indices.
        return _nonzero_value_line(node.value, pair_names,
                                   target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _nonzero_value_line(value, pair_names,
                                       target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _nonzero_value_line(child, pair_names,
                                           target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _nonzero_value_line(node.value, pair_names,
                                   target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _nonzero_value_line(part, pair_names,
                                       target_name)
            if line is not None:
                return line
    return None


def _inc037_nonzero_weight_lines(tree):
    """Nonzero lines whose indices reach set_weights.

    Sending qualifying-miner indices themselves as
    weights -- weights = np.flatnonzero(scores > 0),
    np.nonzero(scores)[0], np.argwhere(scores > 0)
    .flatten(), torch.nonzero(scores).flatten() -- makes
    each submitted weight a miner position (and the
    length the count of qualifying miners, not the UID
    count), so reward follows position instead of
    measured performance. Distinct from INC033/INC035
    (full/partial permutation indices of every miner;
    here only the qualifying subset) and INC025
    (filtering the values by mask; here the mask's
    indices are sent instead of the filtered values).
    Narrow flow-based trigger per scope, in source
    order: only provable numpy/torch nonzero forms fire,
    the indices must reach a set_weights weights
    argument as values, and selecting with the indices
    on both sides (idx = np.flatnonzero(scores > 0);
    uids = uids[idx]; weights = scores[idx]), indexing
    only for logging/a reduction, and reassigning plain
    weights are not flagged. Nonzero on the UID side
    does not suppress it: those indices are unrelated
    positions.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _nonzero_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_nonzero = _nonzero_source(
                value, pair_names) is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "searchsorted",
                        "digitize", "bucketize",
                        "bincount", "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names) is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # Argsorting/argpartitioning/partitioning
                # an index vector into a neutral variable
                # carries the INC033/INC035/INC036 taint,
                # not this rule's; reassigning the weight
                # vector itself keeps the earlier taint,
                # as with every other transform in the
                # chain.
                referenced = set()
            for name in names:
                line = _nonzero_value_line(value, pair_names,
                                           name)
                if is_nonzero and _value_referenced_names(
                        _nonzero_source(value, pair_names)
                ) & permuted_names:
                    # Nonzero indices of an argsort/
                    # argpartition/partition/nonzero result
                    # held in a neutral variable are still
                    # the outer index op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines


def _bin_source(node, pair_names):
    """Values expr of a provable bin-index call, else None.

    Forms: np.digitize(scores, bins) / np.searchsorted(
    sorted_scores, scores) / torch.bucketize(scores,
    boundaries) / torch.searchsorted(sorted_scores,
    scores) / sorted_scores.searchsorted(scores), with
    x=/bins=, a=/v=, input=/boundaries=, and
    sorted_sequence=/input= keywords. Every form returns
    the bin/rank index each value falls into (0..len of
    the reference), never the value itself. Only the
    values argument is returned: the reference is sorted
    by design (np.searchsorted(np.sort(scores), scores)
    is still bin indices), so it is never the source.
    torch.digitize and np.bucketize do not exist, and
    extra positional arguments beyond each API's real
    signature are not a valid call, so neither is
    provable. Binning uid/weight pairs returns None:
    both sides move together.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in (
                "searchsorted", "digitize", "bucketize"):
        return None
    name = node.func.attr
    receiver = node.func.value
    keywords = {kw.arg: kw.value for kw in node.keywords}

    def pick(index, *keys):
        if len(node.args) > index:
            return node.args[index]
        for key in keys:
            if key in keywords:
                return keywords[key]
        return None

    if isinstance(receiver, ast.Name) and receiver.id in (
            "np", "numpy"):
        if name == "digitize":
            if len(node.args) > 3:
                return None
            values, reference = pick(0, "x"), pick(1, "bins")
        elif name == "searchsorted":
            if len(node.args) > 4:
                return None
            reference, values = pick(0, "a"), pick(1, "v")
        else:
            return None  # numpy has no bucketize
    elif isinstance(receiver, ast.Name) \
            and receiver.id == "torch":
        if name == "bucketize":
            if len(node.args) > 4:
                return None
            values = pick(0, "input")
            reference = pick(1, "boundaries")
        elif name == "searchsorted":
            if len(node.args) > 4:
                return None
            reference = pick(0, "sorted_sequence")
            values = pick(1, "input")
        else:
            return None  # torch has no digitize
    elif name == "searchsorted":
        if len(node.args) > 3:
            return None
        reference = receiver
        values = pick(0, "v", "input")
    else:
        return None
    if values is None or reference is None:
        return None
    if isinstance(values, ast.Call) \
            and _call_name(values) == "zip":
        return None
    if isinstance(values, ast.Name) \
            and values.id in pair_names:
        return None
    return values


def _bin_weightish(node, pair_names):
    """True for bin indices of a weight/score vector."""
    source = _bin_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _bin_value_line(node, pair_names, target_name=None):
    """Line of bin indices producing this value, else None.

    Unwraps conversion/normalization wrappers
    (list(np.digitize(scores, bins)),
    normalize(np.searchsorted(sorted_scores, scores)),
    .tolist(), np.digitize(scores, bins) / len(bins),
    [float(i) for i in np.digitize(scores, bins)]). A
    reduction wrapper (len(np.digitize(scores, bins)))
    carries no pairing. Sorting/reversing/slicing/
    filtering/deduplicating/merging/repeating/rolling/
    accumulating/differencing the bin vector (or taking
    its gradient or argsorting/argpartitioning/
    partitioning/nonzero-ing it) is INC022-INC037, not
    a second finding here; a bare already-transformed
    values vector inside the binning
    (np.digitize(np.cumsum(scores), bins)) likewise
    stays the inner transform's rule. Binning an
    argsort/argpartition/partition/nonzero result is
    this rule (the outer index op). Mapping bins to
    tier weights -- tier_weights[np.digitize(scores,
    bins)], np.take(tier_weights, idx),
    [tier_weights[i] for i in idx] -- is the correct
    idiom and returns None. The values must name
    weights/scores (or land in a weight/score target
    from non-UID values), so binning unknown lists for
    display, and binning the UID list itself, stay
    clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a bin
        # vector is INC033/INC035/INC036 (the outer op),
        # not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a bin vector are INC037 (the
        # outer index op), not a second finding here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of this result is
        # INC040 (the outer mixing op), not a second
        # finding here; an unproven form (identity
        # kernel, torch.convolve) is not suppressed.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of this result is INC041 (the
        # outer resampling op), not a second finding
        # here; an unproven form (calibration mapping,
        # torch.interp) is not suppressed.
        return None
    if _fft_source(node, pair_names) is not None \
            or _dct_source(node, pair_names) is not None \
            or _dst_source(node, pair_names) is not None \
            or _hfft_source(node, pair_names) is not None \
            or _dctn_source(node, pair_names) is not None \
            or _fft2_source(node, pair_names) is not None \
            or _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFT/DCT/DST/HFFT/DCTN/FFT2/FFTN magnitude of this vector is
        # INC042/INC043/INC044/INC045/INC046/INC047/INC048 (the outer transform),
        # not here.
        return None
    if _count_source(node, pair_names) is not None or (
            isinstance(node, ast.Call) and _call_name(node)
            in ("bincount", "histogram", "histc")):
        # Per-bin counts of a bin vector are INC039 (the
        # outer count op), not a second finding here; an
        # unproven count form (weighted bincount
        # aggregation) is not unwrapped either.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    source = _bin_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in (
                "searchsorted", "digitize", "bucketize"):
        # A bin form this rule deliberately does not
        # prove (torch.digitize, np.bucketize, extra
        # arguments, missing reference): do not unwrap
        # into its argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _bin_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps bins to weights (clean);
        # only the subscripted value itself can be bins.
        return _bin_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _bin_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _bin_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _bin_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _bin_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc038_bin_weight_lines(tree):
    """Bin lines whose indices reach set_weights.

    Sending bin/rank indices themselves as weights --
    weights = np.digitize(scores, bins),
    np.searchsorted(sorted_scores, scores),
    torch.bucketize(scores, boundaries) -- makes each
    submitted weight the tier a miner's score falls
    into, so magnitude within a tier is lost and the
    top tier outweighs the bottom by the bin count
    alone, not by measured performance. Distinct from
    INC033/INC035 (permutation indices of every miner;
    here a tier per miner, ties sharing one index) and
    INC037 (qualifying-miner positions; here every
    miner keeps its slot but only its bin survives).
    Narrow flow-based trigger per scope, in source
    order: only provable numpy/torch bin forms fire,
    the indices must reach a set_weights weights
    argument as values, and mapping bins to tier
    weights (idx = np.digitize(scores, bins); weights
    = tier_weights[idx]), binning only for logging/a
    reduction, and reassigning plain weights are not
    flagged. Binning on the UID side does not suppress
    it: those indices are unrelated tiers.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _bin_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_bin = _bin_source(value, pair_names) is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "bincount", "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names) is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # Argsorting/argpartitioning/partitioning/
                # nonzero-ing a bin vector into a neutral
                # variable carries the INC033/INC035/
                # INC036/INC037 taint, not this rule's;
                # reassigning the weight vector itself
                # keeps the earlier taint, as with every
                # other transform in the chain.
                referenced = set()
            for name in names:
                line = _bin_value_line(value, pair_names, name)
                if is_bin and _value_referenced_names(
                        _bin_source(value, pair_names)
                ) & permuted_names:
                    # Bin indices of an argsort/
                    # argpartition/partition/nonzero/bin
                    # result held in a neutral variable
                    # are still the outer index op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines

def _count_core(node, pair_names):
    """(source, kind) of a provable per-bin count call.

    Forms: np.bincount(tiers) / torch.bincount(tiers) /
    tiers.bincount() and torch.histc(scores, bins=10) /
    scores.histc(10) (kind vector, counts directly), and
    np.histogram(scores, bins=10) / torch.histogram(
    scores, bins=10) (kind tuple, (counts, bin_edges)).
    Every form returns how many values fall in each
    bin/value, so its length is the bin/value count,
    never the miner count, and no entry is any miner's
    score. A weighted bincount -- np.bincount(uids,
    weights=scores, minlength=n) -- is the per-UID
    aggregation idiom, so it is not provable here.
    numpy has no histc, extra positional arguments
    beyond each API's real signature are not a valid
    call, and counting uid/weight pairs returns None:
    both sides move together.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in (
                "bincount", "histogram", "histc"):
        return None
    name = node.func.attr
    receiver = node.func.value
    keywords = {kw.arg: kw.value for kw in node.keywords}

    def pick(index, *keys):
        if len(node.args) > index:
            return node.args[index]
        for key in keys:
            if key in keywords:
                return keywords[key]
        return None

    def weighted(index):
        value = pick(index, "weights")
        return value is not None and not (
            isinstance(value, ast.Constant)
            and value.value is None)

    if isinstance(receiver, ast.Name) and receiver.id in (
            "np", "numpy"):
        if name == "bincount":
            if len(node.args) > 3 or weighted(1):
                return None
            source, kind = pick(0, "x"), "vector"
        elif name == "histogram":
            if len(node.args) > 6:
                return None
            source, kind = pick(0, "a"), "tuple"
        else:
            return None  # numpy has no histc
    elif isinstance(receiver, ast.Name) \
            and receiver.id == "torch":
        if name == "bincount":
            if len(node.args) > 3 or weighted(1):
                return None
            source, kind = pick(0, "input"), "vector"
        elif name == "histogram":
            if len(node.args) > 5:
                return None
            source, kind = pick(0, "input"), "tuple"
        else:  # histc
            if len(node.args) > 4:
                return None
            source, kind = pick(0, "input"), "vector"
    elif name == "bincount":
        if len(node.args) > 2 or weighted(0):
            return None
        source, kind = receiver, "vector"
    elif name == "histc":
        if len(node.args) > 3:
            return None
        source, kind = receiver, "vector"
    else:
        return None
    if source is None:
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source, kind


def _count_source(node, pair_names):
    """Source expr of provable per-bin counts, else None.

    The vector call itself, a bare histogram tuple, and
    np.histogram(scores, bins=10)[0] (the counts half;
    [1] is the bin edges, not counts).
    """
    core = _count_core(node, pair_names)
    if core is not None:
        return core[0]
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) == 0:
        inner = _count_core(node.value, pair_names)
        if inner is not None and inner[1] == "tuple":
            return inner[0]
    return None


def _count_weightish(node, pair_names):
    """True for per-bin counts of a weight/score vector."""
    source = _count_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _count_value_line(node, pair_names, target_name=None):
    """Line of per-bin counts producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.bincount(tiers)),
    normalize(np.histogram(scores, bins=10)[0]),
    .tolist(), np.bincount(tiers) / len(tiers),
    [float(c) for c in torch.histc(scores, bins=10)]).
    A reduction wrapper (len(np.bincount(tiers)))
    carries no pairing. Sorting/reversing/slicing/
    filtering/deduplicating/merging/repeating/rolling/
    accumulating/differencing the count vector (or
    taking its gradient or argsorting/argpartitioning/
    partitioning/nonzero-ing/binning it) is
    INC022-INC038, not a second finding here; a bare
    already-transformed source inside the count
    (np.bincount(np.cumsum(scores))) likewise stays
    the inner transform's rule. Counting an
    argsort/argpartition/partition/nonzero/bin result
    is this rule (the outer count op): counts per tier
    are still not per-miner weights. Aggregating with
    np.bincount(uids, weights=scores), counting only
    for logging/a reduction, and reading the histogram
    bin edges are not flagged. The source must name
    weights/scores (or land in a weight/score target
    from a non-UID source), so counting unknown lists
    for display, and counting the UID list itself,
    stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a count
        # vector is INC033/INC035/INC036 (the outer op),
        # not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a count vector are INC037
        # (the outer index op), not a second finding.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of this result is
        # INC040 (the outer mixing op), not a second
        # finding here; an unproven form (identity
        # kernel, torch.convolve) is not suppressed.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of this result is INC041 (the
        # outer resampling op), not a second finding
        # here; an unproven form (calibration mapping,
        # torch.interp) is not suppressed.
        return None
    if _fft_source(node, pair_names) is not None \
            or _dct_source(node, pair_names) is not None \
            or _dst_source(node, pair_names) is not None \
            or _hfft_source(node, pair_names) is not None \
            or _dctn_source(node, pair_names) is not None \
            or _fft2_source(node, pair_names) is not None \
            or _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFT/DCT/DST/HFFT/DCTN/FFT2/FFTN magnitude of this vector is
        # INC042/INC043/INC044/INC045/INC046/INC047/INC048 (the outer transform),
        # not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a count vector are INC038 (the
        # outer index op), not a second finding here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript):
        inner = _count_core(node.value, pair_names)
        if inner is not None and inner[1] == "tuple" \
                and _literal_int(node.slice) != 0:
            # np.histogram(...)[1] is the bin edges (or
            # an unproven index), not the counts.
            return None
    source = _count_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in (
                "bincount", "histogram", "histc"):
        # A count form this rule deliberately does not
        # prove (weighted bincount aggregation,
        # np.histc, extra arguments, missing source):
        # do not unwrap into its argument and flag an
        # inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _count_value_line(gen.iter, pair_names,
                                     target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be counts.
        return _count_value_line(node.value, pair_names,
                                 target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _count_value_line(value, pair_names,
                                     target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _count_value_line(child, pair_names,
                                         target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _count_value_line(node.value, pair_names,
                                 target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _count_value_line(part, pair_names,
                                     target_name)
            if line is not None:
                return line
    return None


def _inc039_count_weight_lines(tree):
    """Count lines whose counts reach set_weights.

    Sending per-bin/per-value counts themselves as
    weights -- weights = np.bincount(tiers),
    np.histogram(scores, bins=10)[0],
    torch.histc(scores, bins=10) -- makes each
    submitted weight how many miners fell in a bin, so
    the length is the bin/value count, not the miner
    count, and reward follows bin population instead
    of measured performance. Distinct from INC038
    (a tier index per miner, length unchanged; here
    the vector collapses to one entry per bin) and
    INC037 (qualifying-miner positions). Narrow
    flow-based trigger per scope, in source order:
    only provable numpy/torch count forms fire
    (including counts, edges = np.histogram(...)),
    the counts must reach a set_weights weights
    argument as values, and aggregating per UID
    (weights = np.bincount(uids, weights=scores,
    minlength=n)), counting only for logging/a
    reduction, and reassigning plain weights are not
    flagged. Counting on the UID side does not
    suppress it: those counts are unrelated bins.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _count_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            # counts, edges = np.histogram(...): only the
            # first unpacked name holds the counts.
            unpack_names = []
            core = _count_core(node.value, pair_names)
            if core is not None and core[1] == "tuple":
                for target in targets:
                    if isinstance(target, (ast.Tuple, ast.List)) \
                            and target.elts:
                        unpack_names = [
                            elt.id for elt in target.elts
                            if isinstance(elt, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_count = _count_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names) is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names + unpack_names):
                # Argsorting/argpartitioning/partitioning/
                # nonzero-ing/binning a count vector into
                # a neutral variable carries the
                # INC033/INC035/INC036/INC037/INC038
                # taint, not this rule's; reassigning
                # the weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                referenced = set()
            for name in names + unpack_names:
                if unpack_names and name != unpack_names[0]:
                    # The bin-edges half of a histogram
                    # unpack is not counts.
                    if not isinstance(node, ast.AugAssign):
                        tainted.pop(name, None)
                        permuted_names.discard(name)
                    continue
                line = _count_value_line(value, pair_names, name)
                if is_count and _value_referenced_names(
                        _count_source(value, pair_names)
                ) & permuted_names:
                    # Counts of an argsort/argpartition/
                    # partition/nonzero/bin/count result
                    # held in a neutral variable are still
                    # the outer count op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines



def _is_identity_kernel(node):
    """True for a provably identity kernel: [1] / (1.0,) /
    np.array([1]). Convolving/correlating with it returns
    the vector unchanged, so it mixes no neighbours."""
    if isinstance(node, ast.Call) and _call_name(node) in (
            "array", "list", "tuple") and len(node.args) == 1:
        node = node.args[0]
    return isinstance(node, (ast.List, ast.Tuple)) \
        and len(node.elts) == 1 \
        and _number_literal_value(node.elts[0]) == 1


def _is_kernel_like(node):
    """True for the kernel side of a convolution: a literal
    tap list, a kernel/filter/window-named value, or a
    window constructor (np.ones(3) / 3, np.hanning(5))."""
    if isinstance(node, (ast.List, ast.Tuple)):
        return True
    if isinstance(node, ast.Name):
        return bool(_name_tokens(node.id) & {
            "kernel", "filter", "window", "taps", "coeff",
            "coeffs"})
    if isinstance(node, ast.Call) and _call_name(node) in (
            "ones", "hanning", "hamming", "bartlett",
            "blackman", "kaiser", "array"):
        return True
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        return any(_is_kernel_like(child)
                   for child in ast.iter_child_nodes(node)
                   if isinstance(child, ast.expr))
    return False


def _conv_source(node, pair_names):
    """Source expr of a provable convolution/correlation.

    Forms: np.convolve(scores, kernel, mode="same") /
    numpy.correlate(scores, kernel, mode="valid") and
    signal.convolve(scores, kernel) /
    scipy.signal.correlate(scores, kernel), with a=/v=
    (numpy) or in1=/in2= (scipy.signal) keywords. Every
    form mixes each entry with its neighbours in UID
    order -- an order with no meaning between miners --
    and the length changes with the mode (full/valid),
    so no entry is any one miner's score. The kernel
    may come first (np.convolve(kernel, scores)); the
    non-kernel side is the source. An identity kernel
    ([1]) mixes nothing and is not provable here.
    torch.convolve and scores.convolve(kernel) do not
    exist, extra positional arguments beyond each
    API's real signature are not a valid call, and
    convolving uid/weight pairs returns None.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in ("convolve", "correlate"):
        return None
    receiver = node.func.value
    keywords = {kw.arg: kw.value for kw in node.keywords}

    def pick(index, *keys):
        if len(node.args) > index:
            return node.args[index]
        for key in keys:
            if key in keywords:
                return keywords[key]
        return None

    if isinstance(receiver, ast.Name) and receiver.id in (
            "np", "numpy"):
        if len(node.args) > 3:
            return None
        first, second = pick(0, "a"), pick(1, "v")
    elif (isinstance(receiver, ast.Name)
            and receiver.id == "signal") or (
            isinstance(receiver, ast.Attribute)
            and receiver.attr == "signal"):
        if len(node.args) > 4:
            return None
        first, second = pick(0, "in1"), pick(1, "in2")
    else:
        return None
    if first is None or second is None:
        return None
    if _is_kernel_like(first) \
            and not _is_kernel_like(second):
        source, kernel = second, first
    elif _is_kernel_like(second) \
            and not _is_kernel_like(first):
        source, kernel = first, second
    elif _nonzero_source_weightish(second) \
            and not _nonzero_source_weightish(first):
        source, kernel = second, first
    else:
        source, kernel = first, second
    if _is_identity_kernel(kernel):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _conv_weightish(node, pair_names):
    """True for a convolution/correlation of weights/scores."""
    source = _conv_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _conv_value_line(node, pair_names, target_name=None):
    """Line of a convolution/correlation producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.convolve(scores, kernel, mode="same")),
    normalize(np.correlate(scores, kernel)), .tolist(),
    np.convolve(scores, kernel) / len(scores),
    [float(w) for w in np.convolve(scores, kernel)]).
    A reduction/extraction wrapper carries no pairing:
    len(...), sum(...), np.argmax(np.correlate(...))
    (the lag, for analysis), and one element
    (np.convolve(history, kernel)[-1], the per-miner
    temporal-smoothing extraction) are clean, as is
    smoothing only for logging -- it never reaches
    set_weights as values. Sorting/reversing/slicing/
    filtering/deduplicating/merging/repeating/rolling/
    accumulating/differencing the convolved vector (or
    taking its gradient or argsorting/argpartitioning/
    partitioning/nonzero-ing/binning/counting it) is
    INC022-INC039, not a second finding here; a bare
    already-transformed source inside the convolution
    (np.convolve(np.cumsum(scores), kernel)) likewise
    stays the inner transform's rule. Convolving an
    argsort/argpartition/partition/nonzero/bin/count
    result is this rule (the outer mixing op). The
    source must name weights/scores (or land in a
    weight/score target from a non-UID source), so
    smoothing unknown series for display, and
    convolving the UID list itself, stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # convolved vector is INC033/INC035/INC036 (the
        # outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a convolved vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a convolved vector are INC038
        # (the outer index op), not a second finding.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of a convolved vector are
        # INC039 (the outer count op), not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of a convolved vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None \
            or _dct_source(node, pair_names) is not None \
            or _dst_source(node, pair_names) is not None \
            or _hfft_source(node, pair_names) is not None \
            or _dctn_source(node, pair_names) is not None \
            or _fft2_source(node, pair_names) is not None \
            or _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFT/DCT/DST/HFFT/DCTN/FFT2/FFTN magnitude of this vector is
        # INC042/INC043/INC044/INC045/INC046/INC047/INC048 (the outer transform),
        # not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _conv_source(node.value, pair_names) \
            is not None:
        # One element of a convolution is a scalar
        # extraction (per-miner temporal smoothing),
        # not the mixed vector.
        return None
    source = _conv_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("convolve", "correlate"):
        # A convolution form this rule deliberately does
        # not prove (identity kernel, torch.convolve,
        # extra arguments, missing kernel): do not
        # unwrap into its argument and flag an inner
        # call as a convolution.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _conv_value_line(gen.iter, pair_names,
                                    target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be a convolution.
        return _conv_value_line(node.value, pair_names,
                                target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _conv_value_line(value, pair_names,
                                    target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _conv_value_line(child, pair_names,
                                        target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _conv_value_line(node.value, pair_names,
                                target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _conv_value_line(part, pair_names,
                                    target_name)
            if line is not None:
                return line
    return None


def _inc040_conv_weight_lines(tree):
    """Convolution lines whose result reaches set_weights.

    Sending a convolution/correlation of the scores
    themselves as weights -- weights = np.convolve(
    scores, kernel, mode="same"), np.correlate(scores,
    kernel, mode="valid") -- mixes each miner's weight
    with its neighbours in UID order, an order with no
    meaning between miners, and the length changes
    with the mode, so reward follows neighbouring
    miners instead of measured performance. Distinct
    from INC030-INC034 (running totals/products, diffs
    and gradients along the vector; here an explicit
    kernel mixes neighbours) and INC039 (the vector
    collapses to per-bin counts). Narrow flow-based
    trigger per scope, in source order: only provable
    numpy/scipy.signal forms fire, the mixed vector
    must reach a set_weights weights argument as
    values, and smoothing only for logging/analysis
    (including an argmax lag), extracting one smoothed
    value per miner from that miner's own history, an
    identity kernel, and reassigning plain weights are
    not flagged. Convolving on the UID side does not
    suppress it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _conv_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_conv = _conv_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names) is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count op on a convolved
                # vector into a neutral variable carries
                # that op's taint, not this rule's;
                # convolving into a neutral variable is
                # this rule's own taint (is_conv below).
                # Reassigning the weight vector itself
                # keeps the earlier taint, as with every
                # other transform in the chain.
                if not is_conv:
                    referenced = set()
            for name in names:
                line = _conv_value_line(value, pair_names, name)
                if is_conv and _value_referenced_names(
                        _conv_source(value, pair_names)
                ) & permuted_names:
                    # Convolution of an argsort/
                    # argpartition/partition/nonzero/bin/
                    # count/convolution result held in a
                    # neutral variable is still the outer
                    # mixing op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines


def _interp_parts(node, pair_names):
    """(x, xp, fp) of a provable np.interp resampling.

    Form: np.interp(x, xp, fp, left=..., right=...,
    period=...) / numpy.interp with x=/xp=/fp=
    keywords, at most the API's six positional
    arguments. The result holds one interpolated
    value per query point x, taken from the fp series
    -- its length is len(x), not the miner count, and
    no entry is any one miner's score. Not provable
    here: mapping each miner's own score through a
    calibration curve (np.interp(scores, knots,
    curve), x is the scores themselves, one value
    per miner), looking values up at the miners' own
    UIDs (np.interp(uids, known_uids, values)), a
    scalar query (np.interp(0.5, xp, scores), one
    analysis value), the identity resampling
    np.interp(grid, grid, scores), torch.interp /
    scores.interp (no such API), extra positional
    arguments beyond the real signature, a missing
    x/xp/fp, and fp holding uid/weight pairs.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "interp" \
            or not isinstance(node.func.value, ast.Name) \
            or node.func.value.id not in ("np", "numpy"):
        return None
    if len(node.args) > 6:
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}

    def pick(index, key):
        if len(node.args) > index:
            return node.args[index]
        return keywords.get(key)

    query, xp, fp = pick(0, "x"), pick(1, "xp"), pick(2, "fp")
    if query is None or xp is None or fp is None:
        return None
    if _number_literal_value(query) is not None:
        return None  # one scalar analysis value
    if isinstance(query, (ast.Name, ast.Attribute)) \
            and ast.dump(query) == ast.dump(xp):
        return None  # identity resampling returns fp
    if _interp_query_is_score(query) \
            or _interp_query_is_uid(query):
        return None  # calibration mapping / UID lookup
    if isinstance(fp, ast.Call) \
            and _call_name(fp) == "zip":
        return None
    if isinstance(fp, ast.Name) and fp.id in pair_names:
        return None
    return query, xp, fp


def _interp_query_is_score(node):
    """True when the interp query points are the scores
    themselves (scores, scores * 2, scores[:n]): each
    miner's score mapped through a calibration curve,
    one value per miner. A grid constructor over the
    scores (np.arange(len(scores))) is not this."""
    if isinstance(node, ast.Call) and _call_name(node) in (
            "arange", "linspace", "logspace", "geomspace",
            "len"):
        return False
    if _is_weightish_expr(node):
        return True
    return any(_interp_query_is_score(child)
               for child in ast.iter_child_nodes(node)
               if isinstance(child, ast.expr))


def _interp_query_is_uid(node):
    """True when the interp query points are the miners'
    own UIDs (uids, uids[:n]): a per-UID lookup. A grid
    constructor over the UIDs (np.arange(len(uids)))
    is not this."""
    if isinstance(node, ast.Call) and _call_name(node) in (
            "arange", "linspace", "logspace", "geomspace",
            "len"):
        return False
    if _is_uidish_expr(node):
        return True
    return any(_interp_query_is_uid(child)
               for child in ast.iter_child_nodes(node)
               if isinstance(child, ast.expr))


def _interp_query_is_grid(node):
    """True for provable query-grid points: a grid /
    points / samples named value, a literal point
    list, or an arange/linspace constructor."""
    if isinstance(node, (ast.List, ast.Tuple)):
        return True
    if isinstance(node, ast.Name):
        return bool(_name_tokens(node.id) & {
            "grid", "x", "xs", "points", "point", "query",
            "queries", "sample", "samples", "position",
            "positions", "axis", "times", "steps"})
    if isinstance(node, ast.Call) and _call_name(node) in (
            "arange", "linspace", "logspace", "geomspace"):
        return True
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        return any(_interp_query_is_grid(child)
                   for child in ast.iter_child_nodes(node)
                   if isinstance(child, ast.expr))
    return False


def _interp_source(node, pair_names):
    """fp series of a provable np.interp resampling."""
    parts = _interp_parts(node, pair_names)
    return parts[2] if parts is not None else None


def _interp_weightish(node, pair_names):
    """True for an interpolation of weights/scores."""
    source = _interp_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _interp_value_line(node, pair_names, target_name=None):
    """Line of an interpolation producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.interp(grid, xp, scores)),
    normalize(np.interp(grid, xp, scores)), .tolist(),
    np.interp(grid, xp, scores) / len(scores),
    [float(w) for w in np.interp(grid, xp, scores)]).
    A reduction/extraction wrapper carries no
    pairing: len(...), sum(...), and one element
    (np.interp(grid, xp, scores)[-1]) are clean, as
    is interpolation only for logging -- it never
    reaches set_weights as values. Sorting/reversing/
    slicing/filtering/deduplicating/merging/
    repeating/rolling/accumulating/differencing the
    interpolated vector (or taking its gradient or
    argsorting/argpartitioning/partitioning/
    nonzero-ing/binning/counting/convolving it) is
    INC022-INC040, not a second finding here; a bare
    already-transformed fp series inside the
    interpolation (np.interp(grid, xp,
    np.cumsum(scores))) likewise stays the inner
    transform's rule. Interpolating an argsort/
    argpartition/partition/nonzero/bin/count/
    convolution/interpolation result is this rule
    (the outer resampling op). The fp series must
    name weights/scores (or land in a weight/score
    target from a provable query grid), so
    resampling an unknown series through a neutral
    variable, mapping each miner's own score through
    a calibration curve, and looking values up at
    the miners' own UIDs stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning an
        # interpolated vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an interpolated vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of an interpolated vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of an interpolated vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of an interpolated
        # vector is INC040 (the outer mixing op), not
        # here.
        return None
    if _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # PSD of an interpolated vector is INC050
        # (the outer spectral-density op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _interp_source(node.value, pair_names) \
            is not None:
        # One element of an interpolation is a scalar
        # extraction, not the resampled vector.
        return None
    parts = _interp_parts(node, pair_names)
    if parts is None and isinstance(node, ast.Call) \
            and _call_name(node) == "interp":
        # An interpolation form this rule deliberately
        # does not prove (calibration mapping, UID
        # lookup, identity, scalar query, torch.interp,
        # extra arguments, missing fp): do not unwrap
        # into its arguments and flag an inner call.
        return None
    if parts is not None:
        query, _xp, source = parts
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and _interp_query_is_grid(query)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _interp_value_line(gen.iter, pair_names,
                                      target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an interpolation.
        return _interp_value_line(node.value, pair_names,
                                  target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _interp_value_line(value, pair_names,
                                      target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _interp_value_line(child, pair_names,
                                          target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _interp_value_line(node.value, pair_names,
                                  target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _interp_value_line(part, pair_names,
                                      target_name)
            if line is not None:
                return line
    return None


def _inc041_interp_weight_lines(tree):
    """Interpolation lines whose result reaches set_weights.

    Sending an interpolation of the scores themselves
    as weights -- weights = np.interp(grid, xp,
    scores), np.interp(np.arange(n), xp, scores) --
    resamples the score series at the query points,
    so the length is the number of query points and
    each weight is a value interpolated between
    miners, not any one miner's measured score.
    Distinct from INC040 (a kernel mixes neighbouring
    miners; here the series is resampled at query
    points) and INC038 (a tier index per miner,
    length unchanged). Narrow flow-based trigger per
    scope, in source order: only the provable
    np/numpy.interp form fires, the resampled vector
    must reach a set_weights weights argument as
    values, and mapping each miner's own score
    through a calibration curve (np.interp(scores,
    knots, curve)), looking values up at the miners'
    own UIDs, interpolation only for logging/
    analysis, one value extracted per miner from
    that miner's own history, the identity
    resampling, and reassigning plain weights are
    not flagged. Interpolating on the UID side does
    not suppress it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _interp_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_interp = _interp_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names) is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution op on
                # an interpolated vector into a neutral
                # variable carries that op's taint, not
                # this rule's; interpolating into a
                # neutral variable is this rule's own
                # taint (is_interp below). Reassigning
                # the weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_interp:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and isinstance(value.func, ast.Attribute) \
                    and value.func.attr == "interp" \
                    and isinstance(value.func.value, ast.Name) \
                    and value.func.value.id in ("np", "numpy") \
                    and value.args \
                    and (_interp_query_is_score(value.args[0])
                         or _interp_query_is_uid(value.args[0])) \
                    and not is_interp:
                # A calibration mapping / UID lookup
                # (np.interp(scores, knots, curve),
                # np.interp(uids, known, values)) breaks
                # the resampling taint: one value per
                # miner again, even when the curve came
                # from an interpolated vector.
                referenced = set()
            for name in names:
                line = _interp_value_line(value, pair_names, name)
                if is_interp and _value_referenced_names(
                        _interp_source(value, pair_names)
                ) & permuted_names:
                    # Interpolation of an argsort/
                    # argpartition/partition/nonzero/bin/
                    # count/convolution/interpolation
                    # result held in a neutral variable
                    # is still the outer resampling op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines


def _fft_source(node, pair_names):
    """Source expr of a provable FFT magnitude/component.

    Forms: np.abs(np.fft.rfft(scores)) /
    numpy.absolute(numpy.fft.fft(scores)) /
    scipy.fft.rfft(scores) / fft.rfft(scores) /
    torch.fft.rfft(scores), with a=/x=/input=
    keywords, plus the magnitude spellings
    abs(...), np.square(np.abs(...)),
    np.abs(...) ** 2, np.power(np.abs(...), 2),
    np.sqrt(np.abs(...)), np.hypot(spec.real,
    spec.imag), the real/imaginary components
    (spec.real, np.imag(spec)), and an fftshift /
    ifftshift of any of those. Every form holds one
    frequency-bin value per bin -- for rfft the
    length is n/2+1, not the miner count -- and no
    entry is any one miner's score: each bin mixes
    every miner in UID order. Not provable here:
    the inverse transform (np.fft.irfft /
    np.fft.ifft returns to the miner domain),
    scores.rfft() / foo.fft.rfft (no such API),
    extra positional arguments beyond each API's
    real signature, a missing source, a literal
    axis/dim other than 0/-1 (not provably the
    one-dimensional miner vector), and uid/weight
    pairs as the source.
    """
    if isinstance(node, ast.Attribute) and node.attr in (
            "real", "imag"):
        return _fft_source(node.value, pair_names)
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _fft_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt",
                "real", "imag", "fftshift", "ifftshift"):
        if len(node.args) != 1:
            return None
        return _fft_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _fft_source(node.args[0], pair_names)
    if name == "hypot":
        for arg in node.args:
            source = _fft_source(arg, pair_names)
            if source is not None:
                return source
        return None
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in ("rfft", "fft"):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "fft":
        max_args = 5  # scipy.fft spelling
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id in (
                "np", "numpy", "torch"):
        max_args = 4
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        max_args = 5
    else:
        return None
    if len(node.args) > max_args:
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    source = node.args[0] if node.args else keywords.get(
        "a", keywords.get("x", keywords.get("input")))
    if source is None:
        return None
    axis = node.args[2] if len(node.args) >= 3 \
        else keywords.get("axis", keywords.get("dim"))
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _fft_weightish(node, pair_names):
    """True for an FFT magnitude/component of weights/scores."""
    source = _fft_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _fft_value_line(node, pair_names, target_name=None):
    """Line of an FFT magnitude producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.abs(np.fft.rfft(scores))),
    normalize(np.abs(np.fft.rfft(scores))),
    .tolist(), np.abs(np.fft.rfft(scores)) /
    len(scores), [float(w) for w in
    np.abs(np.fft.rfft(scores))]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(np.abs(np.fft.rfft(scores))) (the
    dominant frequency, for analysis), and one
    element (np.abs(np.fft.rfft(scores))[-1]) are
    clean, as is an FFT only for logging -- it
    never reaches set_weights as values. The
    inverse transform (np.fft.irfft(np.fft.rfft(
    scores)), frequency filtering then irfft back)
    returns to the miner domain and is clean.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the magnitude vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating/
    DCT/DST-transforming it) is
    INC022-INC041/INC043/INC044/INC045,
    not a second finding here; a
    bare already-transformed source inside the FFT
    (np.abs(np.fft.rfft(np.cumsum(scores))))
    likewise stays the inner transform's rule. An
    FFT of an argsort/argpartition/partition/
    nonzero/bin/count/convolution/interpolation/
    FFT/DCT/DST result is this rule (the outer frequency
    op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst", "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / frequency filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # magnitude vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a magnitude vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a magnitude vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of a magnitude vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of a magnitude vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _fft_source(node.value, pair_names) \
            is not None:
        # One element of a magnitude vector is a
        # scalar extraction, not the bin vector.
        return None
    source = _fft_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("rfft", "fft", "dct", "dst", "hfft", "dctn", "dstn", "fft2", "rfft2", "fftn", "rfftn", "hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "spectrogram", "detrend"):
        # An FFT form this rule deliberately does
        # not prove (scores.rfft, foo.fft.rfft,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _fft_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an FFT magnitude.
        return _fft_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _fft_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _fft_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _fft_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _fft_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc042_fft_weight_lines(tree):
    """FFT magnitude lines whose result reaches set_weights.

    Sending the FFT magnitude of the scores
    themselves as weights -- weights = np.abs(
    np.fft.rfft(scores)) -- replaces each miner's
    weight with a frequency-bin magnitude: for
    rfft the length is n/2+1, not the miner count,
    and every bin mixes every miner in UID order,
    an order with no meaning between miners.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    collapses into frequency bins) and INC041
    (the series resampled at query points).
    Narrow flow-based trigger per scope, in
    source order: only provable numpy/scipy/
    torch FFT forms fire, the magnitude vector
    must reach a set_weights weights argument as
    values, and an FFT only for logging/analysis
    (including a dominant-frequency argmax or a
    mean magnitude), one value extracted per
    miner from that miner's own history, the
    inverse transform back to the miner domain,
    and reassigning plain weights are not
    flagged. Transforming on the UID side does
    not suppress it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _fft_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_fft = _fft_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/DCT op on a magnitude
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_fft below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_fft:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst", "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the magnitude taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted bin is a scalar, not
                # the magnitude vector.
                referenced = set()
            for name in names:
                line = _fft_value_line(value, pair_names, name)
                if is_fft and _value_referenced_names(
                        _fft_source(value, pair_names)
                ) & permuted_names:
                    # An FFT of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/FFT result held in
                    # a neutral variable is still the
                    # outer frequency op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines


def _dct_source(node, pair_names):
    """Source expr of a provable DCT coefficient vector.

    Forms: scipy.fft.dct(scores) / fft.dct(scores) /
    scipy.fftpack.dct(scores) / fftpack.dct(scores),
    with an x= keyword, plus the magnitude spellings
    abs(...), np.square(...), np.abs(...) ** 2,
    np.power(..., 2), and np.sqrt(np.abs(...)). Every
    entry is one cosine coefficient mixing every
    miner in UID order -- an order with no meaning
    between miners -- and no entry is any one miner's
    score; coefficients can also be negative. Not
    provable here: the inverse transform
    (scipy.fft.idct returns to the miner domain),
    scores.dct() / foo.dct / np.dct / torch.dct (no
    such API), extra positional arguments beyond
    scipy's real signature (x, type, n, axis, norm,
    overwrite_x), a missing source, a literal axis
    other than 0/-1 (axis is the fourth positional;
    not provably the one-dimensional miner vector),
    and uid/weight pairs as the source.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _dct_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt"):
        if len(node.args) != 1:
            return None
        return _dct_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _dct_source(node.args[0], pair_names)
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "dct":
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id in ("fft", "fftpack"):
        pass  # from scipy import fft / fftpack
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr in ("fft", "fftpack") \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    if len(node.args) > 6:
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    source = node.args[0] if node.args else keywords.get("x")
    if source is None:
        return None
    axis = node.args[3] if len(node.args) >= 4 \
        else keywords.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _dct_weightish(node, pair_names):
    """True for a DCT coefficient vector of weights/scores."""
    source = _dct_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _dct_value_line(node, pair_names, target_name=None):
    """Line of a DCT coefficient vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.abs(scipy.fft.dct(scores))),
    normalize(np.abs(scipy.fft.dct(scores))),
    .tolist(), np.abs(scipy.fft.dct(scores)) /
    len(scores), [float(w) for w in
    np.abs(scipy.fft.dct(scores))]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(np.abs(scipy.fft.dct(scores))) (the
    dominant coefficient, for analysis), and one
    element (np.abs(scipy.fft.dct(scores))[-1]) are
    clean, as is a DCT only for logging -- it
    never reaches set_weights as values. The
    inverse transform (scipy.fft.idct(scipy.fft.dct(
    scores)), cosine filtering then idct back)
    returns to the miner domain and is clean.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the coefficient vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating it)
    is INC022-INC042/INC044/INC045, not a second finding here; a
    bare already-transformed source inside the DCT
    (np.abs(scipy.fft.dct(np.cumsum(scores))))
    likewise stays the inner transform's rule. An
    DCT of an argsort/argpartition/partition/
    nonzero/bin/count/convolution/interpolation/
    FFT/DCT/DST result is this rule (the outer cosine
    op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst", "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / cosine filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # coefficient vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a coefficient vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a coefficient vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of a coefficient vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of a coefficient vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _dct_source(node.value, pair_names) \
            is not None:
        # One element of a coefficient vector is a
        # scalar extraction, not the coefficient vector.
        return None
    source = _dct_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("dct", "dst", "rfft", "fft", "hfft", "dctn", "dstn", "fft2", "rfft2", "fftn", "rfftn", "hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "spectrogram", "detrend"):
        # A DCT/FFT form this rule deliberately
        # does not prove (scores.dct, foo.dct,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _dct_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be a DCT coefficient vector.
        return _dct_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _dct_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _dct_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _dct_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _dct_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc043_dct_weight_lines(tree):
    """DCT coefficient lines whose result reaches set_weights.

    Sending the DCT of the scores themselves as
    weights -- weights = np.abs(scipy.fft.dct(scores))
    -- replaces each miner's weight with a cosine
    coefficient: every coefficient mixes every miner
    in UID order, an order with no meaning between
    miners, and coefficients can be negative.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    collapses into cosine coefficients), INC041
    (the series resampled at query points), and
    INC042 (frequency-bin magnitudes; here real
    cosine coefficients from scipy). Narrow
    flow-based trigger per scope, in source order:
    only provable scipy DCT forms fire, the
    coefficient vector must reach a set_weights
    weights argument as values, and a DCT only for
    logging/analysis (including a
    dominant-coefficient argmax or a mean
    coefficient), one value extracted per miner
    from that miner's own history, the inverse
    transform back to the miner domain, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _dct_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_dct = _dct_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/FFT op on a coefficient
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_dct below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_dct:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst", "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the coefficient taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted coefficient is a scalar, not
                # the coefficient vector.
                referenced = set()
            for name in names:
                line = _dct_value_line(value, pair_names, name)
                if is_dct and _value_referenced_names(
                        _dct_source(value, pair_names)
                ) & permuted_names:
                    # An DCT of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/DCT result held in
                    # a neutral variable is still the
                    # outer cosine op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines


def _dst_source(node, pair_names):
    """Source expr of a provable DST coefficient vector.

    Forms: scipy.fft.dst(scores) / fft.dst(scores) /
    scipy.fftpack.dst(scores) / fftpack.dst(scores),
    with an x= keyword, plus the magnitude spellings
    abs(...), np.square(...), np.abs(...) ** 2,
    np.power(..., 2), and np.sqrt(np.abs(...)). Every
    entry is one sine coefficient mixing every
    miner in UID order -- an order with no meaning
    between miners -- and no entry is any one miner's
    score; coefficients can also be negative. Not
    provable here: the inverse transform
    (scipy.fft.idst returns to the miner domain),
    scores.dst() / foo.dst / np.dst / torch.dst (no
    such API), extra positional arguments beyond
    scipy's real signature (x, type, n, axis, norm,
    overwrite_x), a missing source, a literal axis
    other than 0/-1 (axis is the fourth positional;
    not provably the one-dimensional miner vector),
    and uid/weight pairs as the source.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _dst_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt"):
        if len(node.args) != 1:
            return None
        return _dst_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _dst_source(node.args[0], pair_names)
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "dst":
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id in ("fft", "fftpack"):
        pass  # from scipy import fft / fftpack
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr in ("fft", "fftpack") \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    if len(node.args) > 6:
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    source = node.args[0] if node.args else keywords.get("x")
    if source is None:
        return None
    axis = node.args[3] if len(node.args) >= 4 \
        else keywords.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _dst_weightish(node, pair_names):
    """True for a DST coefficient vector of weights/scores."""
    source = _dst_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _dst_value_line(node, pair_names, target_name=None):
    """Line of a DST coefficient vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.abs(scipy.fft.dst(scores))),
    normalize(np.abs(scipy.fft.dst(scores))),
    .tolist(), np.abs(scipy.fft.dst(scores)) /
    len(scores), [float(w) for w in
    np.abs(scipy.fft.dst(scores))]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(np.abs(scipy.fft.dst(scores))) (the
    dominant coefficient, for analysis), and one
    element (np.abs(scipy.fft.dst(scores))[-1]) are
    clean, as is a DST only for logging -- it
    never reaches set_weights as values. The
    inverse transform (scipy.fft.idst(scipy.fft.dst(
    scores)), sine filtering then idst back)
    returns to the miner domain and is clean.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the coefficient vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating it)
    is INC022-INC044, not a second finding here; a
    bare already-transformed source inside the DST
    (np.abs(scipy.fft.dst(np.cumsum(scores))))
    likewise stays the inner transform's rule. An
    DST of an argsort/argpartition/partition/
    nonzero/bin/count/convolution/interpolation/
    FFT/DCT/DST result is this rule (the outer sine
    op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idst", "idct", "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / sine filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # coefficient vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a coefficient vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a coefficient vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of a coefficient vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of a coefficient vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None or _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _dst_source(node.value, pair_names) \
            is not None:
        # One element of a coefficient vector is a
        # scalar extraction, not the coefficient vector.
        return None
    source = _dst_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("dst", "dct", "rfft", "fft", "hfft", "dctn", "dstn", "fft2", "rfft2", "fftn", "rfftn", "hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "spectrogram", "detrend"):
        # A DST/FFT form this rule deliberately
        # does not prove (scores.dst, foo.dst,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _dct_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _dst_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be a DST coefficient vector.
        return _dst_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _dst_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _dst_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _dst_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _dst_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc044_dst_weight_lines(tree):
    """DST coefficient lines whose result reaches set_weights.

    Sending the DST of the scores themselves as
    weights -- weights = np.abs(scipy.fft.dst(scores))
    -- replaces each miner's weight with a sine
    coefficient: every coefficient mixes every miner
    in UID order, an order with no meaning between
    miners, and coefficients can be negative.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    collapses into sine coefficients), INC041
    (the series resampled at query points),
    INC042 (frequency-bin magnitudes), and
    INC043 (cosine coefficients; here real sine
    coefficients from scipy). Narrow
    flow-based trigger per scope, in source order:
    only provable scipy DST forms fire, the
    coefficient vector must reach a set_weights
    weights argument as values, and a DST only for
    logging/analysis (including a
    dominant-coefficient argmax or a mean
    coefficient), one value extracted per miner
    from that miner's own history, the inverse
    transform back to the miner domain, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _dst_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_dst = _dst_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/FFT op on a coefficient
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_dst below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_dst:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idst", "idct", "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the coefficient taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted coefficient is a scalar, not
                # the coefficient vector.
                referenced = set()
            for name in names:
                line = _dst_value_line(value, pair_names, name)
                if is_dst and _value_referenced_names(
                        _dst_source(value, pair_names)
                ) & permuted_names:
                    # A DST of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/DST result held in
                    # a neutral variable is still the
                    # outer sine op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines



def _hfft_source(node, pair_names):
    """Source expr of a provable HFFT spectrum vector.

    Forms: np.fft.hfft(scores) /
    numpy.fft.hfft(scores) / scipy.fft.hfft(scores) /
    fft.hfft(scores), with an a=/x= keyword, plus the
    magnitude spellings abs(...), np.square(...),
    np.abs(...) ** 2, np.power(..., 2), and
    np.sqrt(np.abs(...)). The Hermitian FFT treats
    the input as the Hermitian spectrum of a real
    signal and returns a real vector whose entries
    mix every miner in UID order -- an order with no
    meaning between miners -- and no entry is any
    one miner's score; entries can also be negative.
    Not provable here: the inverse transform
    (np.fft.ihfft returns to the miner domain),
    scores.hfft() / foo.hfft / np.hfft /
    torch.fft.hfft (no such API), extra positional
    arguments beyond each API's real signature
    (numpy a, n, axis, norm; scipy x, n, axis, norm,
    overwrite_x), a missing source, a literal axis
    other than 0/-1 (axis is the third positional;
    not provably the one-dimensional miner vector),
    and uid/weight pairs as the source.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _hfft_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt"):
        if len(node.args) != 1:
            return None
        return _hfft_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _hfft_source(node.args[0], pair_names)
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "hfft":
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "fft":
        max_args = 5  # scipy.fft spelling
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id in ("np", "numpy"):
        max_args = 4
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        max_args = 5
    else:
        return None
    if len(node.args) > max_args:
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    source = node.args[0] if node.args else keywords.get(
        "a", keywords.get("x"))
    if source is None:
        return None
    axis = node.args[2] if len(node.args) >= 3 \
        else keywords.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _hfft_weightish(node, pair_names):
    """True for an HFFT spectrum vector of weights/scores."""
    source = _hfft_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _hfft_value_line(node, pair_names, target_name=None):
    """Line of an HFFT spectrum vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.abs(np.fft.hfft(scores))),
    normalize(np.abs(np.fft.hfft(scores))),
    .tolist(), np.abs(np.fft.hfft(scores)) /
    len(scores), [float(w) for w in
    np.abs(np.fft.hfft(scores))]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(np.abs(np.fft.hfft(scores))) (the
    dominant entry, for analysis), and one
    element (np.abs(np.fft.hfft(scores))[-1]) are
    clean, as is an HFFT only for logging -- it
    never reaches set_weights as values. The
    inverse transform (np.fft.ihfft(np.fft.hfft(
    scores)), Hermitian filtering then ihfft back)
    returns to the miner domain and is clean.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the spectrum vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating it)
    is INC022-INC044, not a second finding here; a
    bare already-transformed source inside the HFFT
    (np.abs(np.fft.hfft(np.cumsum(scores))))
    likewise stays the inner transform's rule. An
    HFFT of an argsort/argpartition/partition/
    nonzero/bin/count/convolution/interpolation/
    FFT/DCT/DST/HFFT result is this rule (the outer Hermitian
    op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "ihfft", "idct", "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / Hermitian filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # spectrum vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a spectrum vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a spectrum vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of a spectrum vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of a spectrum vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _hfft_source(node.value, pair_names) \
            is not None:
        # One element of a spectrum vector is a
        # scalar extraction, not the spectrum vector.
        return None
    source = _hfft_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("hfft", "dct", "dst", "rfft", "fft", "dctn", "dstn", "fft2", "rfft2", "fftn", "rfftn", "hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "spectrogram", "detrend"):
        # A HFFT/FFT form this rule deliberately
        # does not prove (scores.hfft, foo.hfft,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _hfft_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an HFFT spectrum vector.
        return _hfft_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _hfft_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _hfft_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _hfft_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _hfft_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc045_hfft_weight_lines(tree):
    """HFFT spectrum lines whose result reaches set_weights.

    Sending the HFFT of the scores themselves as
    weights -- weights = np.abs(np.fft.hfft(scores))
    -- replaces each miner's weight with a Hermitian
    spectrum value: every entry mixes every miner
    in UID order, an order with no meaning between
    miners, and entries can be negative.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    collapses into a Hermitian spectrum), INC041
    (the series resampled at query points),
    INC042 (frequency-bin magnitudes), and
    INC043 (cosine coefficients), and
    INC044 (sine coefficients; here real Hermitian
    spectrum values). Narrow
    flow-based trigger per scope, in source order:
    only provable numpy/scipy HFFT forms fire, the
    spectrum vector must reach a set_weights
    weights argument as values, and an HFFT only for
    logging/analysis (including a
    dominant-entry argmax or a mean
    entry), one value extracted per miner
    from that miner's own history, the inverse
    transform back to the miner domain, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _hfft_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None
            is_hfft = _hfft_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/FFT op on a spectrum
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_hfft below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_hfft:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "ihfft", "idct", "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the spectrum taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted entry is a scalar, not
                # the spectrum vector.
                referenced = set()
            for name in names:
                line = _hfft_value_line(value, pair_names, name)
                if is_hfft and _value_referenced_names(
                        _hfft_source(value, pair_names)
                ) & permuted_names:
                    # A HFFT of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/HFFT/DST result held in
                    # a neutral variable is still the
                    # outer Hermitian op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines


def _dctn_source(node, pair_names):
    """Source expr of a provable DCTN/DSTN coefficient vector.

    Forms: scipy.fft.dctn(scores) / scipy.fft.dstn(scores) /
    fft.dctn(scores) / fft.dstn(scores) /
    scipy.fftpack.dctn(scores) / fftpack.dstn(scores),
    with an x= keyword, plus the magnitude spellings
    abs(...), np.square(...), np.abs(...) ** 2,
    np.power(..., 2), and np.sqrt(np.abs(...)). The
    n-dimensional cosine/sine transform treats the
    score vector as a signal in UID order -- an order
    with no meaning between miners -- and returns
    coefficients that each mix every miner; no entry
    is any one miner's score and entries can be
    negative. Distinct from INC043/INC044 (the
    one-dimensional scipy.fft.dct/dst spellings; this
    is the n-dimensional dctn/dstn API). Not provable
    here: the inverse transforms (scipy.fft.idctn /
    idstn return to the miner domain), scores.dctn() /
    foo.dctn / np.fft.dctn / torch.fft.dctn (no such
    API), extra positional arguments beyond each
    API's real signature (scipy.fft x, type, s, axes,
    norm, overwrite_x, workers; fftpack without
    workers), a missing source, an axis=/a= keyword
    (not in the signature), axes other than a
    provable single miner axis (None, 0, -1, (0,),
    (-1,); axes is the fourth positional), and
    uid/weight pairs as the source.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _dctn_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt"):
        if len(node.args) != 1:
            return None
        return _dctn_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _dctn_source(node.args[0], pair_names)
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in ("dctn", "dstn"):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id in ("fft", "fftpack"):
        max_args = 7 if receiver.id == "fft" else 6
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr in ("fft", "fftpack") \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        max_args = 7 if receiver.attr == "fft" else 6
    else:
        return None
    if len(node.args) > max_args:
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if "axis" in keywords or "a" in keywords:
        return None
    source = node.args[0] if node.args else keywords.get("x")
    if source is None:
        return None
    axes = node.args[3] if len(node.args) >= 4 \
        else keywords.get("axes")
    if axes is not None:
        if isinstance(axes, ast.Constant) \
                and axes.value is None:
            pass
        elif _literal_int(axes) in (0, -1):
            pass
        elif isinstance(axes, (ast.Tuple, ast.List)) \
                and len(axes.elts) == 1 \
                and _literal_int(axes.elts[0]) in (0, -1):
            pass
        else:
            return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _dctn_weightish(node, pair_names):
    """True for an DCTN/DSTN coefficient vector of weights/scores."""
    source = _dctn_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _dctn_value_line(node, pair_names, target_name=None):
    """Line of an DCTN/DSTN coefficient vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.abs(scipy.fft.dctn(scores))),
    normalize(np.abs(scipy.fft.dctn(scores))),
    .tolist(), np.abs(scipy.fft.dctn(scores)) /
    len(scores), [float(w) for w in
    np.abs(scipy.fft.dctn(scores))]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(np.abs(scipy.fft.dctn(scores))) (the
    dominant entry, for analysis), and one
    element (np.abs(scipy.fft.dctn(scores))[-1]) are
    clean, as is an DCTN/DSTN only for logging -- it
    never reaches set_weights as values. The
    inverse transform (scipy.fft.idctn(scipy.fft.dctn(
    scores)), coefficient filtering then idctn back)
    returns to the miner domain and is clean.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the coefficient vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating it)
    is INC022-INC044, not a second finding here; a
    bare already-transformed source inside the DCTN/DSTN
    (np.abs(np.fft.dctn(np.cumsum(scores))))
    likewise stays the inner transform's rule. An
    DCTN/DSTN of an argsort/argpartition/partition/
    nonzero/bin/count/convolution/interpolation/
    FFT/DCT/DST/DCTN/DSTN result is this rule (the outer n-dimensional
    op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # coefficient vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a coefficient vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a coefficient vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of a coefficient vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of a coefficient vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _dctn_source(node.value, pair_names) \
            is not None:
        # One element of a coefficient vector is a
        # scalar extraction, not the coefficient vector.
        return None
    source = _dctn_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft", "fft2", "rfft2", "fftn", "rfftn", "hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "spectrogram", "detrend"):
        # A DCTN/DSTN/FFT form this rule deliberately
        # does not prove (scores.dctn, foo.dctn,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _dctn_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an DCTN/DSTN coefficient vector.
        return _dctn_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _dctn_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _dctn_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _dctn_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _dctn_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc046_dctn_weight_lines(tree):
    """DCTN/DSTN coefficient lines whose result reaches set_weights.

    Sending the DCTN/DSTN of the scores themselves as
    weights -- weights = np.abs(scipy.fft.dctn(scores))
    -- replaces each miner's weight with a n-dimensional
    coefficient value: every entry mixes every miner
    in UID order, an order with no meaning between
    miners, and entries can be negative.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    collapses into a n-dimensional cosine/sine coefficient), INC041
    (the series resampled at query points),
    INC042 (frequency-bin magnitudes), and
    INC043 (cosine coefficients), and
    INC044 (sine coefficients; here real n-dimensional
    coefficient values). Narrow
    flow-based trigger per scope, in source order:
    only provable numpy/scipy DCTN/DSTN forms fire, the
    coefficient vector must reach a set_weights
    weights argument as values, and an DCTN/DSTN only for
    logging/analysis (including a
    dominant-entry argmax or a mean
    entry), one value extracted per miner
    from that miner's own history, the inverse
    transform back to the miner domain, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _dctn_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_dctn = _dctn_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _dctn_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/FFT op on a coefficient vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_dctn below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_dctn:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the coefficient taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted entry is a scalar, not
                # the coefficient vector.
                referenced = set()
            for name in names:
                line = _dctn_value_line(value, pair_names, name)
                if is_dctn and _value_referenced_names(
                        _dctn_source(value, pair_names)
                ) & permuted_names:
                    # A DCTN/DSTN of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/DCTN/DSTN/DST result held in
                    # a neutral variable is still the
                    # outer n-dimensional op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines



def _fft2_source(node, pair_names):
    """Source expr of a provable FFT2/RFFT2 coefficient vector.

    Forms: np.fft.fft2(scores) / np.fft.rfft2(scores) /
    numpy.fft.fft2(scores) / scipy.fft.fft2(scores) /
    torch.fft.rfft2(scores) / fft.fft2(scores), with an
    a=/x=/input= keyword, plus the magnitude spellings
    abs(...), np.square(...), np.abs(...) ** 2,
    np.power(..., 2), np.sqrt(np.abs(...)), the
    real/imaginary components (spec.real, np.imag(spec),
    np.hypot(spec.real, spec.imag)), and an fftshift /
    ifftshift of any of those. The two-dimensional FFT
    treats the score vector as a signal in UID order --
    an order with no meaning between miners -- and
    returns coefficients that each mix every miner; no
    entry is any one miner's score and entries are
    complex. Distinct from INC042 (the one-dimensional
    fft/rfft spellings; this is the two-dimensional
    fft2/rfft2 API) and INC046 (n-dimensional DCT/DST
    coefficients). Not provable here: the inverse
    transforms (np.fft.ifft2 / irfft2 return to the
    miner domain), scores.fft2() / foo.fft2 /
    scipy.fftpack.fft2 (no such API), extra positional
    arguments beyond each API's real signature (numpy
    a, s, axes, norm; scipy x, s, axes, norm,
    overwrite_x, workers; torch input, s, dim, norm),
    a missing source, an axis= keyword (not in any
    signature), dim= outside torch / axes= on torch,
    axes/dim other than a provable miner-axis form
    (None, 0, -1, (0,), (-1,), (-2, -1), (0, 1); axes
    is the third positional), and uid/weight pairs as
    the source.
    """
    if isinstance(node, ast.Attribute) and node.attr in (
            "real", "imag"):
        return _fft2_source(node.value, pair_names)
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _fft2_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt",
                "real", "imag", "fftshift", "ifftshift"):
        if len(node.args) != 1:
            return None
        return _fft2_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _fft2_source(node.args[0], pair_names)
    if name == "hypot":
        for arg in node.args:
            source = _fft2_source(arg, pair_names)
            if source is not None:
                return source
        return None
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in ("fft2", "rfft2"):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "fft":
        max_args = 6  # scipy.fft spelling
        kind = "scipy"
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id in ("np", "numpy"):
        max_args = 4
        kind = "numpy"
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "torch":
        max_args = 4
        kind = "torch"
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        max_args = 6
        kind = "scipy"
    else:
        return None
    if len(node.args) > max_args:
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if "axis" in keywords:
        return None
    if kind == "torch" and "axes" in keywords:
        return None
    if kind != "torch" and "dim" in keywords:
        return None
    source = node.args[0] if node.args else keywords.get(
        "a", keywords.get("x", keywords.get("input")))
    if source is None:
        return None
    axes = node.args[2] if len(node.args) >= 3 \
        else keywords.get("axes", keywords.get("dim"))
    if axes is not None:
        if isinstance(axes, ast.Constant) \
                and axes.value is None:
            pass
        elif _literal_int(axes) in (0, -1):
            pass
        elif isinstance(axes, (ast.Tuple, ast.List)) and (
                (len(axes.elts) == 1
                 and _literal_int(axes.elts[0]) in (0, -1))
                or (len(axes.elts) == 2
                    and tuple(_literal_int(elt)
                              for elt in axes.elts)
                    in ((-2, -1), (0, 1)))):
            pass
        else:
            return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _fft2_weightish(node, pair_names):
    """True for an FFT2/RFFT2 coefficient vector of weights/scores."""
    source = _fft2_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _fft2_value_line(node, pair_names, target_name=None):
    """Line of an FFT2/RFFT2 coefficient vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.abs(np.fft.fft2(scores))),
    normalize(np.abs(np.fft.fft2(scores))),
    .tolist(), np.abs(np.fft.fft2(scores)) /
    len(scores), [float(w) for w in
    np.abs(scipy.fft.dctn(scores))]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(np.abs(np.fft.fft2(scores))) (the
    dominant entry, for analysis), and one
    element (np.abs(np.fft.fft2(scores))[-1]) are
    clean, as is an FFT2/RFFT2 only for logging -- it
    never reaches set_weights as values. The
    inverse transform (np.fft.ifft2(np.fft.fft2(
    scores)), coefficient filtering then ifft2 back)
    returns to the miner domain and is clean.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the coefficient vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating/
    transforming it) is INC022-INC046, not a second
    finding here; a bare already-transformed source
    inside the FFT2/RFFT2
    (np.abs(np.fft.fft2(np.cumsum(scores))))
    likewise stays the inner transform's rule. An
    FFT2/RFFT2 of an argsort/argpartition/partition/
    nonzero/bin/count/convolution/interpolation/
    FFT/DCT/DST/HFFT/DCTN/DSTN result is this rule
    (the outer two-dimensional op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # coefficient vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a coefficient vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a coefficient vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of a coefficient vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of a coefficient vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _fft2_source(node.value, pair_names) \
            is not None:
        # One element of a coefficient vector is a
        # scalar extraction, not the coefficient vector.
        return None
    source = _fft2_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("fft2", "rfft2", "fftn", "rfftn", "hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # An FFT2/RFFT2/transform form this rule deliberately
        # does not prove (scores.fft2, foo.fft2,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _fft2_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an FFT2/RFFT2 coefficient vector.
        return _fft2_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _fft2_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _fft2_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _fft2_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _fft2_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc047_fft2_weight_lines(tree):
    """FFT2/RFFT2 coefficient lines whose result reaches set_weights.

    Sending the FFT2/RFFT2 of the scores themselves as
    weights -- weights = np.abs(np.fft.fft2(scores))
    -- replaces each miner's weight with a
    two-dimensional coefficient value: every entry
    mixes every miner in UID order, an order with no
    meaning between miners, and entries are complex.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    collapses into two-dimensional coefficients), INC041
    (the series resampled at query points),
    INC042 (one-dimensional frequency-bin magnitudes),
    INC043 (cosine coefficients), INC044 (sine
    coefficients), INC045 (Hermitian spectrum), and
    INC046 (n-dimensional DCT/DST coefficients; here
    two-dimensional FFT coefficients). Narrow
    flow-based trigger per scope, in source order:
    only provable numpy/scipy/torch FFT2/RFFT2 forms
    fire, the coefficient vector must reach a
    set_weights weights argument as values, and an
    FFT2/RFFT2 only for
    logging/analysis (including a
    dominant-entry argmax or a mean
    entry), one value extracted per miner
    from that miner's own history, the inverse
    transform back to the miner domain, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fftn_source(weights, pair_names) is not None or _hilbert_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _fft2_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_fft2 = _fft2_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fft2_source(value, pair_names) is not None or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/FFT op on a coefficient vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_fft2 below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_fft2:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the coefficient taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted entry is a scalar, not
                # the coefficient vector.
                referenced = set()
            for name in names:
                line = _fft2_value_line(value, pair_names, name)
                if is_fft2 and _value_referenced_names(
                        _fft2_source(value, pair_names)
                ) & permuted_names:
                    # An FFT2/RFFT2 of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer two-dimensional op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines


def _fftn_source(node, pair_names):
    """Source expr of a provable FFTN/RFFTN coefficient vector.

    Forms: np.fft.fftn(scores) / np.fft.rfftn(scores) /
    numpy.fft.fftn(scores) / scipy.fft.fftn(scores) /
    torch.fft.rfftn(scores) / fft.fftn(scores), with an
    a=/x=/input= keyword, plus the magnitude spellings
    abs(...), np.square(...), np.abs(...) ** 2,
    np.power(..., 2), np.sqrt(np.abs(...)), the
    real/imaginary components (spec.real, np.imag(spec),
    np.hypot(spec.real, spec.imag)), and an fftshift /
    ifftshift of any of those. The n-dimensional FFT
    treats the score vector as a signal in UID order --
    an order with no meaning between miners -- and
    returns coefficients that each mix every miner; no
    entry is any one miner's score and entries are
    complex. Distinct from INC042 (the one-dimensional
    fft/rfft spellings; this is the n-dimensional
    fftn/rfftn API), INC046 (n-dimensional DCT/DST
    coefficients), and INC047 (two-dimensional FFT
    coefficients). Not provable here: the inverse
    transforms (np.fft.ifftn / irfftn return to the
    miner domain), scores.fftn() / foo.fftn /
    scipy.fftpack.fftn (no such API), extra positional
    arguments beyond each API's real signature (numpy
    a, s, axes, norm; scipy x, s, axes, norm,
    overwrite_x, workers; torch input, s, dim, norm),
    a missing source, an axis= keyword (not in any
    signature), dim= outside torch / axes= on torch,
    axes/dim other than a provable miner-axis form
    (None, 0, -1, (0,), (-1,), (-2, -1), (0, 1),
    (-3, -2, -1), (0, 1, 2); axes
    is the third positional), and uid/weight pairs as
    the source.
    """
    if isinstance(node, ast.Attribute) and node.attr in (
            "real", "imag"):
        return _fftn_source(node.value, pair_names)
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _fftn_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt",
                "real", "imag", "fftshift", "ifftshift"):
        if len(node.args) != 1:
            return None
        return _fftn_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _fftn_source(node.args[0], pair_names)
    if name == "hypot":
        for arg in node.args:
            source = _fftn_source(arg, pair_names)
            if source is not None:
                return source
        return None
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in ("fftn", "rfftn"):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "fft":
        max_args = 6  # scipy.fft spelling
        kind = "scipy"
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id in ("np", "numpy"):
        max_args = 4
        kind = "numpy"
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "torch":
        max_args = 4
        kind = "torch"
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "fft" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        max_args = 6
        kind = "scipy"
    else:
        return None
    if len(node.args) > max_args:
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if "axis" in keywords:
        return None
    if kind == "torch" and "axes" in keywords:
        return None
    if kind != "torch" and "dim" in keywords:
        return None
    source = node.args[0] if node.args else keywords.get(
        "a", keywords.get("x", keywords.get("input")))
    if source is None:
        return None
    axes = node.args[2] if len(node.args) >= 3 \
        else keywords.get("axes", keywords.get("dim"))
    if axes is not None:
        if isinstance(axes, ast.Constant) \
                and axes.value is None:
            pass
        elif _literal_int(axes) in (0, -1):
            pass
        elif isinstance(axes, (ast.Tuple, ast.List)) and (
                (len(axes.elts) == 1
                 and _literal_int(axes.elts[0]) in (0, -1))
                or (len(axes.elts) == 2
                    and tuple(_literal_int(elt)
                              for elt in axes.elts)
                    in ((-2, -1), (0, 1)))
                or (len(axes.elts) == 3
                    and tuple(_literal_int(elt)
                              for elt in axes.elts)
                    in ((-3, -2, -1), (0, 1, 2)))):
            pass
        else:
            return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _fftn_weightish(node, pair_names):
    """True for an FFTN/RFFTN coefficient vector of weights/scores."""
    source = _fftn_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _fftn_value_line(node, pair_names, target_name=None):
    """Line of an FFTN/RFFTN coefficient vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.abs(np.fft.fftn(scores))),
    normalize(np.abs(np.fft.fftn(scores))),
    .tolist(), np.abs(np.fft.fftn(scores)) /
    len(scores), [float(w) for w in
    np.abs(scipy.fft.dctn(scores))]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(np.abs(np.fft.fftn(scores))) (the
    dominant entry, for analysis), and one
    element (np.abs(np.fft.fftn(scores))[-1]) are
    clean, as is an FFTN/RFFTN only for logging -- it
    never reaches set_weights as values. The
    inverse transform (np.fft.ifftn(np.fft.fftn(
    scores)), coefficient filtering then ifftn back)
    returns to the miner domain and is clean.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the coefficient vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating/
    transforming it) is INC022-INC047, not a second
    finding here; a bare already-transformed source
    inside the FFTN/RFFTN
    (np.abs(np.fft.fftn(np.cumsum(scores))))
    likewise stays the inner transform's rule. An
    FFTN/RFFTN of an argsort/argpartition/partition/
    nonzero/bin/count/convolution/interpolation/
    FFT/DCT/DST/HFFT/DCTN/DSTN/FFT2/RFFT2 result is
    this rule (the outer n-dimensional op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # coefficient vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a coefficient vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a coefficient vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of a coefficient vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of a coefficient vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # Hilbert envelope of this vector is INC049
        # (the outer analytic-signal op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _fftn_source(node.value, pair_names) \
            is not None:
        # One element of a coefficient vector is a
        # scalar extraction, not the coefficient vector.
        return None
    source = _fftn_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "fftn", "rfftn", "fft2", "rfft2", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # An FFTN/RFFTN/transform form this rule deliberately
        # does not prove (scores.fftn, foo.fftn,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _fftn_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an FFTN/RFFTN coefficient vector.
        return _fftn_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _fftn_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _fftn_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _fftn_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _fftn_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc048_fftn_weight_lines(tree):
    """FFTN/RFFTN coefficient lines whose result reaches set_weights.

    Sending the FFTN/RFFTN of the scores themselves as
    weights -- weights = np.abs(np.fft.fftn(scores))
    -- replaces each miner's weight with a
    n-dimensional coefficient value: every entry
    mixes every miner in UID order, an order with no
    meaning between miners, and entries are complex.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    collapses into n-dimensional coefficients), INC041
    (the series resampled at query points),
    INC042 (one-dimensional frequency-bin magnitudes),
    INC043 (cosine coefficients), INC044 (sine
    coefficients), INC045 (Hermitian spectrum), and
    INC046 (n-dimensional DCT/DST coefficients), and
    INC047 (two-dimensional FFT coefficients; here
    n-dimensional FFT coefficients). Narrow
    flow-based trigger per scope, in source order:
    only provable numpy/scipy/torch FFTN/RFFTN forms
    fire, the coefficient vector must reach a
    set_weights weights argument as values, and an
    FFTN/RFFTN only for
    logging/analysis (including a
    dominant-entry argmax or a mean
    entry), one value extracted per miner
    from that miner's own history, the inverse
    transform back to the miner domain, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _hilbert_source(weights, pair_names) or _psd_source(weights, pair_names) or _csd_source(weights, pair_names) \
                        is not None:
                    continue  # outer Hilbert envelope is INC049
                hits = []
                direct = _fftn_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_fftn = _fftn_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/FFT op on a coefficient vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_fftn below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_fftn:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the coefficient taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted entry is a scalar, not
                # the coefficient vector.
                referenced = set()
            for name in names:
                line = _fftn_value_line(value, pair_names, name)
                if is_fftn and _value_referenced_names(
                        _fftn_source(value, pair_names)
                ) & permuted_names:
                    # An FFTN/RFFTN of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer n-dimensional op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines

def _hilbert_source(node, pair_names):
    """Source expr of a provable Hilbert analytic-signal vector.

    Forms: scipy.signal.hilbert(scores) /
    signal.hilbert(scores) / scipy.signal.hilbert2(scores),
    with an x= keyword, plus the envelope/phase spellings
    abs(...), np.square(...), np.abs(...) ** 2,
    np.power(..., 2), np.sqrt(np.abs(...)), the
    imaginary (quadrature) component (spec.imag,
    np.imag(spec)), the phase np.angle(spec), and
    np.hypot(spec.real, spec.imag). The Hilbert
    transform treats the score vector as a signal in
    UID order -- an order with no meaning between
    miners -- and returns a complex analytic signal
    whose every entry mixes every miner; the envelope
    magnitude is not any one miner's score. Distinct
    from INC040 (a kernel mixes neighbouring miners),
    INC041 (resampling), and INC042-INC048 (frequency
    coefficients; here the analytic-signal envelope in
    the miner positions). Not provable here: the real
    component (hilbert(scores).real / np.real(...) is
    the original signal itself, an identity), scores
    .hilbert() / foo.hilbert / np.hilbert /
    torch.hilbert / scipy.fft.hilbert (no such APIs),
    extra positional arguments beyond the real
    signatures (hilbert x, N, axis; hilbert2 x, N), an
    axis= keyword on hilbert2, an axis other than the
    provable miner axis (0 or -1; axis is the third
    positional), unknown keywords, a missing source,
    and uid/weight pairs as the source.
    """
    if isinstance(node, ast.Attribute) and node.attr == "imag":
        return _hilbert_source(node.value, pair_names)
    if isinstance(node, ast.Attribute) and node.attr == "real":
        # The real part of the analytic signal is the
        # original signal itself: an identity, clean.
        return None
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _hilbert_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt",
                "imag", "angle"):
        if len(node.args) != 1:
            return None
        return _hilbert_source(node.args[0], pair_names)
    if name == "real":
        return None
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _hilbert_source(node.args[0], pair_names)
    if name == "hypot":
        for arg in node.args:
            source = _hilbert_source(arg, pair_names)
            if source is not None:
                return source
        return None
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in ("hilbert", "hilbert2"):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "signal":
        pass
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "signal" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    two_d = node.func.attr == "hilbert2"
    if len(node.args) > (2 if two_d else 3):
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if set(keywords) - ({"x", "N"} if two_d
                        else {"x", "N", "axis"}):
        return None
    if node.args and "x" in keywords:
        return None
    source = node.args[0] if node.args else keywords.get("x")
    if source is None:
        return None
    if not two_d:
        axis = node.args[2] if len(node.args) >= 3 \
            else keywords.get("axis")
        if axis is not None and _literal_int(axis) not in (0, -1):
            return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _hilbert_weightish(node, pair_names):
    """True for a Hilbert analytic-signal vector of weights/scores."""
    source = _hilbert_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _hilbert_value_line(node, pair_names, target_name=None):
    """Line of an Hilbert analytic-signal vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(np.abs(scipy.signal.hilbert(scores))),
    normalize(np.abs(scipy.signal.hilbert(scores))),
    .tolist(), np.abs(scipy.signal.hilbert(scores)) /
    len(scores), [float(w) for w in
    np.abs(scipy.signal.hilbert(scores))]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(np.abs(scipy.signal.hilbert(scores))) (the
    dominant entry, for analysis), and one
    element (np.abs(scipy.signal.hilbert(scores))[-1]) are
    clean, as is a Hilbert transform only for logging -- it
    never reaches set_weights as values. The real
    component (scipy.signal.hilbert(scores).real) is
    the original signal itself and is clean, as is
    an inverse transform back to the miner domain.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the analytic-signal vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating/
    transforming it) is INC022-INC048, not a second
    finding here; a bare already-transformed source
    inside the Hilbert transform
    (np.abs(scipy.signal.hilbert(np.cumsum(scores))))
    likewise stays the inner transform's rule. A
    Hilbert transform of an argsort/argpartition/
    partition/nonzero/bin/count/convolution/
    interpolation/FFT/DCT/DST/HFFT/DCTN/DSTN/FFT2/
    RFFT2/FFTN/RFFTN result is this rule (the outer
    analytic-signal op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional filtering).
        return None
    if isinstance(node, ast.Attribute) and node.attr == "real" \
            and _hilbert_source(node.value, pair_names) \
            is not None:
        # hilbert(scores).real is the original signal
        # itself: an identity, not the envelope.
        return None
    if isinstance(node, ast.Call) and _call_name(node) == "real" \
            and len(node.args) == 1 \
            and isinstance(node.args[0], ast.Call) \
            and isinstance(node.args[0].func, ast.Attribute) \
            and node.args[0].func.attr in ("hilbert", "hilbert2") \
            and _hilbert_source(node.args[0], pair_names) \
            is not None:
        # np.real(hilbert(scores)) is likewise the
        # original signal itself.
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # analytic-signal vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an analytic-signal vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of an analytic-signal vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of an analytic-signal vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of an analytic-signal vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # PSD of this vector is INC050 (the outer
        # spectral-density op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _hilbert_source(node.value, pair_names) \
            is not None:
        # One element of an analytic-signal vector is a
        # scalar extraction, not the whole vector.
        return None
    source = _hilbert_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "fftn", "rfftn", "fft2", "rfft2", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # A Hilbert/transform form this rule deliberately
        # does not prove (scores.hilbert, foo.hilbert,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _hilbert_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an Hilbert analytic-signal vector.
        return _hilbert_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _hilbert_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _hilbert_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _hilbert_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _hilbert_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc049_hilbert_weight_lines(tree):
    """Hilbert analytic-signal lines whose result reaches set_weights.

    Sending the Hilbert transform of the scores themselves as
    weights -- weights = np.abs(scipy.signal.hilbert(scores))
    -- replaces each miner's weight with an
    analytic-signal envelope value: every entry
    mixes every miner in UID order, an order with no
    meaning between miners, and entries are complex.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    becomes an analytic signal), INC041
    (the series resampled at query points),
    INC042 (one-dimensional frequency-bin magnitudes),
    INC043 (cosine coefficients), INC044 (sine
    coefficients), INC045 (Hermitian spectrum), and
    INC046 (n-dimensional DCT/DST coefficients),
    INC047 (two-dimensional FFT coefficients), and
    INC048 (n-dimensional FFT coefficients; here the
    analytic-signal envelope). Narrow
    flow-based trigger per scope, in source order:
    only provable scipy.signal hilbert/hilbert2 forms
    fire, the analytic-signal vector must reach a
    set_weights weights argument as values, and a
    Hilbert transform only for
    logging/analysis (including a
    dominant-entry argmax or a mean
    entry), one value extracted per miner
    from that miner's own history, the real
    component back to the original signal, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer PSD is INC050
                hits = []
                direct = _hilbert_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_hilbert = _hilbert_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fftn_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/transform op on an
                # analytic-signal vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_hilbert below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_hilbert:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the analytic-signal taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted entry is a scalar, not
                # the analytic-signal vector.
                referenced = set()
            if isinstance(value, ast.Attribute) \
                    and value.attr == "real" \
                    and isinstance(value.value, ast.Name):
                # analytic.real is the original signal
                # itself: it does not carry the taint.
                referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) == "real" \
                    and len(value.args) == 1 \
                    and isinstance(value.args[0], ast.Name):
                # np.real(analytic) likewise.
                referenced = set()
            for name in names:
                line = _hilbert_value_line(value, pair_names, name)
                if is_hilbert and _value_referenced_names(
                        _hilbert_source(value, pair_names)
                ) & permuted_names:
                    # A Hilbert transform of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer analytic-signal op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines



def _psd_call_source(node, pair_names):
    """Source expr of a provable scipy.signal welch/periodogram call.

    Only scipy.signal.welch / signal.welch /
    scipy.signal.periodogram / signal.periodogram with
    the real signatures (welch x, fs, window, nperseg,
    noverlap, nfft, detrend, return_onesided, scaling,
    axis, average; periodogram x, fs, window, nfft,
    detrend, return_onesided, scaling, axis), an x=
    keyword, and a provable miner axis (0 or -1) count.
    scores.welch / foo.welch / np.welch / torch.welch /
    scipy.fft.welch (no such APIs), a bare welch, extra
    positional arguments, unknown keywords, a missing
    source, and uid/weight pairs do not prove the call.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in ("welch", "periodogram"):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "signal":
        pass
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "signal" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    if node.func.attr == "welch":
        params = ("x", "fs", "window", "nperseg", "noverlap",
                  "nfft", "detrend", "return_onesided",
                  "scaling", "axis", "average")
    else:
        params = ("x", "fs", "window", "nfft", "detrend",
                  "return_onesided", "scaling", "axis")
    if len(node.args) > len(params):
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if set(keywords) - set(params):
        return None
    if node.args and "x" in keywords:
        return None
    source = node.args[0] if node.args else keywords.get("x")
    if source is None:
        return None
    axis_index = params.index("axis")
    axis = node.args[axis_index] if len(node.args) > axis_index \
        else keywords.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _psd_source(node, pair_names):
    """Source expr of a provable PSD vector.

    Forms: scipy.signal.welch(scores)[1] /
    signal.periodogram(scores)[1] (the second element
    of the (freqs, Pxx) tuple; [-1] likewise), plus
    the amplitude/power spellings sqrt(...), abs(...),
    square(...), power(..., 2), and ** 2. Welch and
    periodogram treat the score vector as a signal in
    UID order -- an order with no meaning between
    miners -- and return power per frequency bin, so
    each entry is a spectral-density value mixing
    every miner, not any one miner's score, and the
    vector length is the number of frequency bins, not
    the number of miners. Distinct from INC040 (a
    kernel mixes neighbouring miners), INC041
    (resampling), INC042-INC048 (frequency
    coefficients), and INC049 (analytic-signal
    envelope in the miner positions; here power per
    frequency bin). Not provable here: the frequency
    axis itself (welch(scores)[0] is not the PSD
    vector), the bare (freqs, Pxx) tuple, and any
    call _psd_call_source does not prove.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _psd_source(node.left, pair_names)
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) in (1, -1):
        return _psd_call_source(node.value, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt"):
        if len(node.args) != 1:
            return None
        return _psd_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _psd_source(node.args[0], pair_names)
    return None

def _psd_weightish(node, pair_names):
    """True for a power-spectral-density vector of weights/scores."""
    source = _psd_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _psd_value_line(node, pair_names, target_name=None):
    """Line of a Welch/periodogram PSD vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(scipy.signal.welch(scores)[1]),
    normalize(signal.periodogram(scores)[1]),
    .tolist(), scipy.signal.welch(scores)[1] /
    len(scores), [float(w) for w in
    scipy.signal.welch(scores)[1]]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(scipy.signal.welch(scores)[1]) (the
    dominant frequency bin, for analysis), and one
    element (scipy.signal.welch(scores)[1][-1]) are
    clean, as is a PSD only for logging -- it never
    reaches set_weights as values. The frequency
    axis (scipy.signal.welch(scores)[0]) is not the
    PSD vector and is clean here. Sorting/reversing/
    slicing/filtering/deduplicating/merging/
    repeating/rolling/accumulating/differencing the
    PSD vector (or taking its gradient or
    argsorting/argpartitioning/partitioning/
    nonzero-ing/binning/counting/convolving/
    interpolating/transforming it) is INC022-INC049,
    not a second finding here; a bare
    already-transformed source inside the PSD
    (scipy.signal.welch(np.cumsum(scores))[1])
    likewise stays the inner transform's rule. A PSD
    of an argsort/argpartition/partition/nonzero/
    bin/count/convolution/interpolation/FFT/DCT/
    DST/HFFT/DCTN/DSTN/FFT2/RFFT2/FFTN/RFFTN/Hilbert
    result is this rule (the outer spectral-density
    op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an unknown
    series through a neutral variable, one value
    extracted per miner from that miner's own
    history, and transforming the UID list itself
    stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # PSD vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an PSD vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of an PSD vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of an PSD vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of an PSD vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _hilbert_source(node, pair_names) is not None:
        # Hilbert envelope of this vector is INC049
        # (the outer PSD op), not here.
        return None
    if _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # Cross-spectrum/coherence of this vector is
        # INC051 (the outer cross-spectral op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _psd_source(node.value, pair_names) \
            is not None:
        # One element of an PSD vector is a
        # scalar extraction, not the whole vector.
        return None
    source = _psd_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "hilbert", "hilbert2", "fftn", "rfftn", "fft2", "rfft2", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # A PSD/transform form this rule deliberately
        # does not prove (scores.psd, foo.psd,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _psd_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an power-spectral-density vector.
        return _psd_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _psd_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _psd_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _psd_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _psd_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc050_psd_weight_lines(tree):
    """Welch/periodogram PSD lines whose result reaches set_weights.

    Sending the power spectral density of the scores
    themselves as weights -- weights =
    scipy.signal.welch(scores)[1], or freqs, weights
    = scipy.signal.welch(scores) -- replaces each
    miner's weight with power in a frequency bin:
    every entry mixes every miner in UID order, an
    order with no meaning between miners, and the
    vector length is the number of frequency bins,
    not the number of miners. Distinct from INC040
    (a kernel mixes neighbouring miners; here the
    whole vector becomes a spectrum), INC041 (the
    series resampled at query points), INC042
    (one-dimensional frequency-bin magnitudes),
    INC043 (cosine coefficients), INC044 (sine
    coefficients), INC045 (Hermitian spectrum),
    INC046 (n-dimensional DCT/DST coefficients),
    INC047 (two-dimensional FFT coefficients),
    INC048 (n-dimensional FFT coefficients), and
    INC049 (analytic-signal envelope in the miner
    positions; here power per frequency bin).
    Narrow flow-based trigger per scope, in source
    order: only provable scipy.signal
    welch/periodogram forms fire (the [1] PSD
    element, the second element of an unpacked
    (freqs, Pxx) tuple, or [1] of a variable holding
    that tuple), the PSD vector must reach a
    set_weights weights argument as values, and a
    PSD only for logging/analysis (including a
    dominant-bin argmax or a mean entry), one value
    extracted per miner from that miner's own
    history, the frequency axis element [0], and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names, psd_tuples):

        def tuple_psd_line(node, target_name=None, direct=False):
            """Line of a PSD held in a (freqs, Pxx) tuple variable.

            result = scipy.signal.welch(scores) then
            result[1] (also under normalize/list/sqrt
            wrappers) is the PSD vector; result[0] is
            the frequency axis, a reduction/extraction
            is one analysis value, and an outer
            sort/slice/filter/dedup/merge/repeat/roll/
            sequence/index/count/convolution/
            interpolation/transform op on it is that
            op's rule (INC022-INC049), not this one.
            """
            if node is None:
                return None
            if isinstance(node, ast.Subscript) \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id in psd_tuples \
                    and _literal_int(node.slice) in (1, -1):
                return psd_tuples[node.value.id]
            if isinstance(node, ast.Call) and _call_name(node) in (
                    "sum", "len", "min", "max", "any", "all",
                    "bool", "take", "index_select", "gather",
                    "zip", "argmax", "argmin", "mean",
                    "median", "std", "var", "average", "norm",
                    "argsort", "argpartition", "partition",
                    "irfft", "ifft", "ihfft", "idct", "idst",
                    "idctn", "idstn", "ifft2", "irfft2",
                    "ifftn", "irfftn"):
                return None
            # Suppress only when an inner rule provably
            # fires on this same node (its value-line
            # with the target its own flow would use:
            # sorted/permuted/resized/filtered direct
            # checks pass no target, the rest pass
            # "weights"); otherwise this outer op
            # reports it instead of staying silent.
            plain_target = None if direct else target_name
            rest_target = "weights" if direct else target_name
            if _sorted_value_line(node, pair_names,
                                  plain_target) is not None \
                    or _permuted_value_line(
                        node, pair_names, plain_target) \
                    is not None \
                    or _resized_value_line(
                        node, pair_names, plain_target) \
                    is not None \
                    or _filtered_value_line(
                        node, pair_names, plain_target) \
                    is not None \
                    or _dedup_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _merged_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _repeated_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _rolled_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _cumsum_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _cumprod_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _diff_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _gradient_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _argsort_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _argpartition_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _partition_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _nonzero_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _bin_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _count_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _conv_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _interp_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _fft_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _dct_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _dst_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _hfft_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _dctn_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _fft2_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _fftn_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _hilbert_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _csd_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _spec_value_line(
                        node, pair_names, rest_target) \
                    is not None:
                return None
            if isinstance(node, (ast.ListComp, ast.SetComp,
                                 ast.GeneratorExp)):
                if any(gen.ifs for gen in node.generators) \
                        and _filtered_value_line(
                            node, pair_names,
                            None if direct else target_name) \
                        is not None:
                    return None  # filtering is INC025
                if _comp_index_use(node):
                    return None
                for gen in node.generators:
                    line = tuple_psd_line(gen.iter, target_name, direct)
                    if line is not None:
                        return line
                return None
            if isinstance(node, ast.Subscript):
                if _literal_int(node.slice) is not None:
                    return None  # one extracted entry
                return tuple_psd_line(node.value, target_name, direct)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.expr):
                    line = tuple_psd_line(child, target_name, direct)
                    if line is not None:
                        return line
            return None

        def psd_call_line(value, target_name, unpack=False):
            """Line if a bare welch/periodogram tuple is PSD taint.

            Mirrors _psd_value_line's source test for
            the unpacked/tuple-variable forms: a bare
            already-transformed source stays the inner
            rule, an index/count/convolution/
            interpolation/transform source is this
            outer op, and the source must name
            weights/scores (or land in a weight/score
            target from a non-UID, non-literal source,
            or reference a permuted/transformed
            neutral variable).
            """
            source = _psd_call_source(value, pair_names)
            if source is None:
                return None
            if _sorted_value_line(source, pair_names,
                                  target_name) is not None \
                    or _permuted_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _resized_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _filtered_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _dedup_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _merged_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _repeated_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _rolled_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _cumsum_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _cumprod_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _diff_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _gradient_value_line(
                        source, pair_names, target_name) \
                    is not None:
                # A bare already-transformed source stays
                # the inner rule -- except in the unpacked
                # form, where the inner flow cannot see
                # the tuple target and would stay silent,
                # so this outer op reports it instead.
                return value.lineno if unpack else None
            if _nonzero_source_weightish(source) \
                    or _argsort_weightish(source, pair_names) \
                    or _argpartition_weightish(source, pair_names) \
                    or _partition_weightish(source, pair_names) \
                    or _nonzero_weightish(source, pair_names) \
                    or _bin_weightish(source, pair_names) \
                    or _count_weightish(source, pair_names) \
                    or _conv_weightish(source, pair_names) \
                    or _interp_weightish(source, pair_names) \
                    or _fft_weightish(source, pair_names) \
                    or _fftn_weightish(source, pair_names) \
                    or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) \
                    or _hilbert_weightish(source, pair_names) \
                    or _fft2_weightish(source, pair_names) \
                    or _dctn_weightish(source, pair_names) \
                    or _dct_weightish(source, pair_names) \
                    or _dst_weightish(source, pair_names) \
                    or _hfft_weightish(source, pair_names) \
                    or _value_referenced_names(source) \
                    & permuted_names \
                    or (target_name
                        and _is_weight_name(target_name)
                        and not _nonzero_source_uidish(source)
                        and not isinstance(
                            source, (ast.List, ast.Tuple))):
                return value.lineno
            return None

        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _hilbert_source(weights, pair_names) is not None:
                    continue  # outer Hilbert envelope is INC049
                if _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer cross-spectrum is INC051
                hits = []
                direct = _psd_value_line(
                    weights, pair_names, "weights")
                if direct is None:
                    direct = tuple_psd_line(weights, direct=True)
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fftn_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_psd = _psd_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fftn_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/transform op on an
                # PSD vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_psd below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_psd:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the PSD taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             or _csd_call_source(
                                 value.value, pair_names)))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names))):
                # One extracted entry is a scalar, not
                # the PSD vector; a welch/csd tuple
                # element [1] is the vector itself.
                referenced = set()

            # Unpacked (freqs, Pxx) tuple: only the second
            # element carries the PSD taint; the frequency
            # axis element is clean.
            for target in targets:
                if isinstance(target, (ast.Tuple, ast.List)) \
                        and len(target.elts) == 2 \
                        and all(isinstance(elt, ast.Name)
                                for elt in target.elts) \
                        and not isinstance(node, ast.AugAssign):
                    freq_name = target.elts[0].id
                    psd_name = target.elts[1].id
                    line = psd_call_line(value, psd_name, unpack=True)
                    tainted.pop(freq_name, None)
                    permuted_names.discard(freq_name)
                    psd_tuples.pop(freq_name, None)
                    if line is not None:
                        tainted[psd_name] = line
                        permuted_names.add(psd_name)
                    else:
                        tainted.pop(psd_name, None)
                        permuted_names.discard(psd_name)
                    psd_tuples.pop(psd_name, None)
            for name in names:
                line = _psd_value_line(value, pair_names, name)
                if line is None:
                    line = tuple_psd_line(value, name)
                if not isinstance(node, ast.AugAssign):
                    tuple_line = psd_call_line(value, name)
                    if tuple_line is not None:
                        psd_tuples[name] = tuple_line
                    else:
                        psd_tuples.pop(name, None)
                if is_psd and _value_referenced_names(
                        _psd_source(value, pair_names)
                ) & permuted_names:
                    # A PSD transform of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer PSD op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set(), {})
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names, psd_tuples = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names),
                               dict(psd_tuples))
    return lines


def _csd_call_sources(node, pair_names):
    """(x, y) source exprs of a provable csd/coherence call.

    Only scipy.signal.csd / signal.csd /
    scipy.signal.coherence / signal.coherence with the
    real signatures (csd x, y, fs, window, nperseg,
    noverlap, nfft, detrend, return_onesided, scaling,
    axis, average; coherence x, y, fs, window, nperseg,
    noverlap, nfft, detrend, axis), x=/y= keywords, and
    a provable miner axis (0 or -1) count.
    scores.csd / foo.csd / np.csd / torch.csd /
    scipy.fft.csd (no such APIs), a bare csd, extra
    positional arguments, unknown keywords (average= or
    scaling= on coherence), a missing second series,
    and uid/weight pairs do not prove the call.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in ("csd", "coherence"):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "signal":
        pass
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "signal" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    if node.func.attr == "csd":
        params = ("x", "y", "fs", "window", "nperseg",
                  "noverlap", "nfft", "detrend",
                  "return_onesided", "scaling", "axis",
                  "average")
    else:
        params = ("x", "y", "fs", "window", "nperseg",
                  "noverlap", "nfft", "detrend", "axis")
    if len(node.args) > len(params):
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if set(keywords) - set(params):
        return None
    if len(node.args) >= 1 and "x" in keywords:
        return None
    if len(node.args) >= 2 and "y" in keywords:
        return None
    x_source = node.args[0] if node.args else keywords.get("x")
    y_source = node.args[1] if len(node.args) > 1 \
        else keywords.get("y")
    if x_source is None or y_source is None:
        return None
    axis_index = params.index("axis")
    axis = node.args[axis_index] if len(node.args) > axis_index \
        else keywords.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    for source in (x_source, y_source):
        if isinstance(source, ast.Call) \
                and _call_name(source) == "zip":
            return None
        if isinstance(source, ast.Name) \
                and source.id in pair_names:
            return None
    return (x_source, y_source)


def _csd_call_source(node, pair_names):
    """(x, y) sources of a provable csd/coherence call, or None.

    Tuple form of _csd_call_sources, kept under the
    family name the other transform flows probe for
    tuple-element unwrapping (csd(...)[1] is the
    cross-spectral vector, not a scalar extraction).
    """
    return _csd_call_sources(node, pair_names)


def _csd_sources(node, pair_names):
    """(x, y) source exprs of a provable cross-spectral vector.

    Forms: scipy.signal.csd(scores, baseline)[1] /
    signal.coherence(scores, baseline)[1] (the second
    element of the (freqs, Pxy) / (freqs, Cxy) tuple;
    [-1] likewise), plus the amplitude/power spellings
    sqrt(...), abs(...), square(...), power(..., 2),
    and ** 2. CSD/coherence treat both series as
    signals in UID order -- an order with no meaning
    between miners -- and return cross-power (or
    magnitude-squared coherence) per frequency bin, so
    each entry mixes every miner of both series, not
    any one miner's score, and the vector length is
    the number of frequency bins, not the number of
    miners. Distinct from INC050 (one series' own
    power per frequency bin; here the relation between
    two series per bin), INC040 (a kernel mixes
    neighbouring miners), INC041 (resampling),
    INC042-INC048 (frequency coefficients), and INC049
    (analytic-signal envelope in the miner positions).
    Not provable here: the frequency axis itself
    (csd(scores, baseline)[0] is not the cross-
    spectral vector), the bare (freqs, Pxy) tuple, and
    any call _csd_call_sources does not prove.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _csd_sources(node.left, pair_names)
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) in (1, -1):
        return _csd_call_sources(node.value, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt"):
        if len(node.args) != 1:
            return None
        return _csd_sources(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _csd_sources(node.args[0], pair_names)
    return None


def _csd_source(node, pair_names):
    """Primary source expr of a provable cross-spectral vector.

    The first weight/score-named source if either
    series names weights/scores, else the x series;
    None when node is not a cross-spectral vector.
    Callers that must see both series use
    _csd_sources instead.
    """
    sources = _csd_sources(node, pair_names)
    if sources is None:
        return None
    for source in sources:
        if _nonzero_source_weightish(source):
            return source
    return sources[0]


def _csd_weightish(node, pair_names):
    """True for a cross-spectral vector of weights/scores."""
    sources = _csd_sources(node, pair_names)
    return sources is not None and any(
        _nonzero_source_weightish(source) for source in sources)


def _csd_value_line(node, pair_names, target_name=None):
    """Line of a cross-spectral/coherence vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(scipy.signal.csd(scores, baseline)[1]),
    normalize(signal.coherence(scores, baseline)[1]),
    .tolist(), scipy.signal.csd(scores, baseline)[1] /
    len(scores), [float(w) for w in
    scipy.signal.csd(scores, baseline)[1]]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(scipy.signal.csd(scores, baseline)[1]) (the
    dominant frequency bin, for analysis), and one
    element (scipy.signal.csd(scores, baseline)[1][-1]) are
    clean, as is a cross-spectrum only for logging -- it never
    reaches set_weights as values. The frequency
    axis (scipy.signal.csd(scores, baseline)[0]) is not
    the cross-spectral vector and is clean here. Sorting/reversing/
    slicing/filtering/deduplicating/merging/
    repeating/rolling/accumulating/differencing the
    CSD vector (or taking its gradient or
    argsorting/argpartitioning/partitioning/
    nonzero-ing/binning/counting/convolving/
    interpolating/transforming it) is INC022-INC050,
    not a second finding here; a bare
    already-transformed source inside the CSD
    (scipy.signal.csd(np.cumsum(scores), baseline)[1])
    likewise stays the inner transform's rule. A CSD
    of an argsort/argpartition/partition/nonzero/
    bin/count/convolution/interpolation/FFT/DCT/
    DST/HFFT/DCTN/DSTN/FFT2/RFFT2/FFTN/RFFTN/Hilbert
    result is this rule (the outer cross-spectral
    op), as is a cross-spectrum of a Welch/
    periodogram PSD result. Either series must name
    weights/scores (or land in a weight/score target
    from a non-UID, non-literal series), so
    transforming unknown series through a neutral
    variable, one value extracted per miner from
    that miner's own histories, and transforming the
    UID list itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # CSD vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an CSD vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of an CSD vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of an CSD vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of an CSD vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _hilbert_source(node, pair_names) is not None:
        # Hilbert envelope of this vector is INC049
        # (the outer CSD op), not here.
        return None
    if _psd_source(node, pair_names) is not None:
        # Welch/periodogram PSD of this vector is
        # INC050 (the outer spectral-density op), not here.
        return None
    if _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # Spectrogram of this vector is INC052 (the
        # outer spectrogram op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _csd_source(node.value, pair_names) \
            is not None:
        # One element of an CSD vector is a
        # scalar extraction, not the whole vector.
        return None
    sources = _csd_sources(node, pair_names)
    if sources is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "welch", "periodogram", "hilbert", "hilbert2", "fftn", "rfftn", "fft2", "rfft2", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # A CSD/transform form this rule deliberately
        # does not prove (scores.csd, foo.csd,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if sources is not None:
        # A bare already-transformed series on either
        # side stays that inner transform's rule.
        if any(_sorted_value_line(s, pair_names,
                                  target_name) is not None
               or _permuted_value_line(
                   s, pair_names, target_name) is not None
               or _resized_value_line(
                   s, pair_names, target_name) is not None
               or _filtered_value_line(
                   s, pair_names, target_name) is not None
               or _dedup_value_line(
                   s, pair_names, target_name) is not None
               or _merged_value_line(
                   s, pair_names, target_name) is not None
               or _repeated_value_line(
                   s, pair_names, target_name) is not None
               or _rolled_value_line(
                   s, pair_names, target_name) is not None
               or _cumsum_value_line(
                   s, pair_names, target_name) is not None
               or _cumprod_value_line(
                   s, pair_names, target_name) is not None
               or _diff_value_line(
                   s, pair_names, target_name) is not None
               or _gradient_value_line(
                   s, pair_names, target_name) is not None
               for s in sources):
            return None
        if any(_nonzero_source_weightish(s)
               or _argsort_weightish(s, pair_names)
               or _argpartition_weightish(s, pair_names)
               or _partition_weightish(s, pair_names)
               or _nonzero_weightish(s, pair_names)
               or _bin_weightish(s, pair_names)
               or _count_weightish(s, pair_names)
               or _conv_weightish(s, pair_names)
               or _interp_weightish(s, pair_names)
               or _fft_weightish(s, pair_names)
               or _fftn_weightish(s, pair_names)
               or _psd_weightish(s, pair_names)
               or _csd_weightish(s, pair_names) or _spec_weightish(s, pair_names) or _detrend_weightish(s, pair_names) or _filter_weightish(s, pair_names) or _resample_weightish(s, pair_names) or _decimate_weightish(s, pair_names)
               or _hilbert_weightish(s, pair_names)
               or _fft2_weightish(s, pair_names)
               or _dctn_weightish(s, pair_names)
               or _dct_weightish(s, pair_names)
               or _dst_weightish(s, pair_names)
               or _hfft_weightish(s, pair_names)
               for s in sources) or (
                target_name and _is_weight_name(target_name)
                and any(not _nonzero_source_uidish(s)
                        and not isinstance(
                            s, (ast.List, ast.Tuple))
                        for s in sources)):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _csd_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be a cross-spectral vector.
        return _csd_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _csd_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _csd_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _csd_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _csd_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc051_csd_weight_lines(tree):
    """Cross-spectral lines whose result reaches set_weights.

    Sending the cross-spectral density / coherence
    of the scores against a second series as weights
    -- weights = scipy.signal.csd(scores, baseline)[1],
    or freqs, weights = scipy.signal.csd(scores,
    baseline) -- replaces each miner's weight with
    cross-power/coherence in a frequency bin: every
    entry mixes every miner of both series in UID
    order, an order with no meaning between miners,
    and the vector length is the number of frequency
    bins, not the number of miners. Distinct from
    INC050 (one series' own power per frequency bin;
    here the relation between two series per bin),
    INC040 (a kernel mixes neighbouring miners),
    INC041 (resampling), INC042-INC048 (frequency
    coefficients), and INC049 (analytic-signal
    envelope in the miner positions).
    Narrow flow-based trigger per scope, in source
    order: only provable scipy.signal
    csd/coherence forms fire (the [1] cross-
    spectral element, the second element of an unpacked
    (freqs, Pxy) tuple, or [1] of a variable holding
    that tuple), the cross-spectral vector must reach a
    set_weights weights argument as values, and a
    cross-spectrum only for logging/analysis
    (including a dominant-bin argmax or a mean
    entry), one value extracted per miner from that
    miner's own histories, the frequency axis
    element [0], and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names, csd_tuples):

        def tuple_csd_line(node, target_name=None, direct=False):
            """Line of a cross-spectrum in a (freqs, Pxy) tuple variable.

            result = scipy.signal.csd(scores, baseline)
            then result[1] (also under normalize/list/
            sqrt wrappers) is the cross-spectral vector; result[0] is
            the frequency axis, a reduction/extraction
            is one analysis value, and an outer
            sort/slice/filter/dedup/merge/repeat/roll/
            sequence/index/count/convolution/
            interpolation/transform op on it is that
            op's rule (INC022-INC050), not this one.
            """
            if node is None:
                return None
            if isinstance(node, ast.Subscript) \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id in csd_tuples \
                    and _literal_int(node.slice) in (1, -1):
                return csd_tuples[node.value.id]
            if isinstance(node, ast.Call) and _call_name(node) in (
                    "sum", "len", "min", "max", "any", "all",
                    "bool", "take", "index_select", "gather",
                    "zip", "argmax", "argmin", "mean",
                    "median", "std", "var", "average", "norm",
                    "argsort", "argpartition", "partition",
                    "irfft", "ifft", "ihfft", "idct", "idst",
                    "idctn", "idstn", "ifft2", "irfft2",
                    "ifftn", "irfftn"):
                return None
            # Suppress only when an inner rule provably
            # fires on this same node (its value-line
            # with the target its own flow would use:
            # sorted/permuted/resized/filtered direct
            # checks pass no target, the rest pass
            # "weights"); otherwise this outer op
            # reports it instead of staying silent.
            plain_target = None if direct else target_name
            rest_target = "weights" if direct else target_name
            if _sorted_value_line(node, pair_names,
                                  plain_target) is not None \
                    or _permuted_value_line(
                        node, pair_names, plain_target) \
                    is not None \
                    or _resized_value_line(
                        node, pair_names, plain_target) \
                    is not None \
                    or _filtered_value_line(
                        node, pair_names, plain_target) \
                    is not None \
                    or _dedup_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _merged_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _repeated_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _rolled_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _cumsum_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _cumprod_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _diff_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _gradient_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _argsort_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _argpartition_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _partition_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _nonzero_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _bin_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _count_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _conv_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _interp_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _fft_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _dct_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _dst_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _hfft_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _dctn_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _fft2_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _fftn_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _hilbert_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _psd_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _spec_value_line(
                        node, pair_names, rest_target) \
                    is not None:
                return None
            if isinstance(node, (ast.ListComp, ast.SetComp,
                                 ast.GeneratorExp)):
                if any(gen.ifs for gen in node.generators) \
                        and _filtered_value_line(
                            node, pair_names,
                            None if direct else target_name) \
                        is not None:
                    return None  # filtering is INC025
                if _comp_index_use(node):
                    return None
                for gen in node.generators:
                    line = tuple_csd_line(gen.iter, target_name, direct)
                    if line is not None:
                        return line
                return None
            if isinstance(node, ast.Subscript):
                if _literal_int(node.slice) is not None:
                    return None  # one extracted entry
                return tuple_csd_line(node.value, target_name, direct)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.expr):
                    line = tuple_csd_line(child, target_name, direct)
                    if line is not None:
                        return line
            return None

        def csd_call_line(value, target_name, unpack=False):
            """Line if a bare csd/coherence tuple is cross-spectral taint.

            Mirrors _csd_value_line's source test for
            the unpacked/tuple-variable forms: a bare
            already-transformed source stays the inner
            rule, an index/count/convolution/
            interpolation/transform source is this
            outer op, and the source must name
            weights/scores (or land in a weight/score
            target from a non-UID, non-literal source,
            or reference a permuted/transformed
            neutral variable).
            """
            sources = _csd_call_sources(value, pair_names)
            if sources is None:
                return None
            if any(_sorted_value_line(s, pair_names,
                                      target_name) is not None
                   or _permuted_value_line(
                       s, pair_names, target_name) is not None
                   or _resized_value_line(
                       s, pair_names, target_name) is not None
                   or _filtered_value_line(
                       s, pair_names, target_name) is not None
                   or _dedup_value_line(
                       s, pair_names, target_name) is not None
                   or _merged_value_line(
                       s, pair_names, target_name) is not None
                   or _repeated_value_line(
                       s, pair_names, target_name) is not None
                   or _rolled_value_line(
                       s, pair_names, target_name) is not None
                   or _cumsum_value_line(
                       s, pair_names, target_name) is not None
                   or _cumprod_value_line(
                       s, pair_names, target_name) is not None
                   or _diff_value_line(
                       s, pair_names, target_name) is not None
                   or _gradient_value_line(
                       s, pair_names, target_name) is not None
                   for s in sources):
                # A bare already-transformed series on
                # either side stays the inner rule --
                # except in the unpacked form, where the
                # inner flow cannot see the tuple target
                # and would stay silent, so this outer op
                # reports it instead.
                return value.lineno if unpack else None
            if any(_nonzero_source_weightish(s)
                   or _argsort_weightish(s, pair_names)
                   or _argpartition_weightish(s, pair_names)
                   or _partition_weightish(s, pair_names)
                   or _nonzero_weightish(s, pair_names)
                   or _bin_weightish(s, pair_names)
                   or _count_weightish(s, pair_names)
                   or _conv_weightish(s, pair_names)
                   or _interp_weightish(s, pair_names)
                   or _fft_weightish(s, pair_names)
                   or _fftn_weightish(s, pair_names)
                   or _psd_weightish(s, pair_names)
                   or _csd_weightish(s, pair_names) or _spec_weightish(s, pair_names) or _detrend_weightish(s, pair_names) or _filter_weightish(s, pair_names) or _resample_weightish(s, pair_names) or _decimate_weightish(s, pair_names)
                   or _hilbert_weightish(s, pair_names)
                   or _fft2_weightish(s, pair_names)
                   or _dctn_weightish(s, pair_names)
                   or _dct_weightish(s, pair_names)
                   or _dst_weightish(s, pair_names)
                   or _hfft_weightish(s, pair_names)
                   or _value_referenced_names(s)
                   & permuted_names
                   for s in sources) or (
                    target_name
                    and _is_weight_name(target_name)
                    and any(not _nonzero_source_uidish(s)
                            and not isinstance(
                                s, (ast.List, ast.Tuple))
                            for s in sources)):
                return value.lineno
            return None

        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _hilbert_source(weights, pair_names) is not None:
                    continue  # outer Hilbert envelope is INC049
                if _psd_source(weights, pair_names) is not None:
                    continue  # outer Welch/periodogram PSD is INC050
                if _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer spectrogram is INC052
                hits = []
                direct = _csd_value_line(
                    weights, pair_names, "weights")
                if direct is None:
                    direct = tuple_csd_line(weights, direct=True)
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fftn_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_csd = _csd_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fftn_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/transform op on an
                # CSD vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_csd below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_csd:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the CSD taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             or _csd_call_source(
                                 value.value, pair_names)))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names))):
                # One extracted entry is a scalar, not
                # the CSD vector; a welch/csd tuple
                # element [1] is the vector itself.
                referenced = set()

            # Unpacked (freqs, Pxy) tuple: only the second
            # element carries the CSD taint; the frequency
            # axis element is clean.
            for target in targets:
                if isinstance(target, (ast.Tuple, ast.List)) \
                        and len(target.elts) == 2 \
                        and all(isinstance(elt, ast.Name)
                                for elt in target.elts) \
                        and not isinstance(node, ast.AugAssign):
                    freq_name = target.elts[0].id
                    csd_name = target.elts[1].id
                    line = csd_call_line(value, csd_name, unpack=True)
                    tainted.pop(freq_name, None)
                    permuted_names.discard(freq_name)
                    csd_tuples.pop(freq_name, None)
                    if line is not None:
                        tainted[csd_name] = line
                        permuted_names.add(csd_name)
                    else:
                        tainted.pop(csd_name, None)
                        permuted_names.discard(csd_name)
                    csd_tuples.pop(csd_name, None)
            for name in names:
                line = _csd_value_line(value, pair_names, name)
                if line is None:
                    line = tuple_csd_line(value, name)
                if not isinstance(node, ast.AugAssign):
                    tuple_line = csd_call_line(value, name)
                    if tuple_line is not None:
                        csd_tuples[name] = tuple_line
                    else:
                        csd_tuples.pop(name, None)
                if is_csd and set().union(*(
                        _value_referenced_names(s)
                        for s in _csd_sources(
                            value, pair_names))) \
                        & permuted_names:
                    # A CSD transform of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer CSD op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set(), {})
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names, csd_tuples = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names),
                               dict(csd_tuples))
    return lines


def _spec_call_source(node, pair_names):
    """Source expr of a provable scipy.signal spectrogram call.

    Only scipy.signal.spectrogram / signal.spectrogram with
    the real signature (x, fs, window, nperseg,
    noverlap, nfft, detrend, return_onesided, scaling,
    axis, mode), an x=
    keyword, and a provable miner axis (0 or -1) count.
    scores.spectrogram / foo.spectrogram / np.spectrogram / torch.spectrogram /
    scipy.fft.spectrogram (no such APIs), a bare spectrogram, extra
    positional arguments, unknown keywords, a missing
    source, and uid/weight pairs do not prove the call.
    """
    if not isinstance(node, ast.Call) \
            or not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "spectrogram":
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "signal":
        pass
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "signal" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    params = ("x", "fs", "window", "nperseg", "noverlap",
              "nfft", "detrend", "return_onesided",
              "scaling", "axis", "mode")
    if len(node.args) > len(params):
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if set(keywords) - set(params):
        return None
    if node.args and "x" in keywords:
        return None
    source = node.args[0] if node.args else keywords.get("x")
    if source is None:
        return None
    axis_index = params.index("axis")
    axis = node.args[axis_index] if len(node.args) > axis_index \
        else keywords.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _spec_source(node, pair_names):
    """Source expr of a provable spectrogram matrix.

    Forms: scipy.signal.spectrogram(scores)[2] /
    signal.spectrogram(scores)[2] (the third element
    of the (freqs, times, Sxx) tuple; [-1] likewise), plus
    the amplitude/power spellings sqrt(...), abs(...),
    square(...), power(..., 2), and ** 2. A spectrogram treats the score vector as a signal in
    UID order -- an order with no meaning between
    miners -- and returns power per frequency/time
    cell, so each entry mixes every miner, not any
    one miner's score, and the shape is frequency
    bins by time segments, not the number of miners. Distinct from INC040 (a
    kernel mixes neighbouring miners), INC041
    (resampling), INC042-INC048 (frequency
    coefficients), and INC049 (analytic-signal
    envelope in the miner positions; here power per
    frequency/time cell), INC050 (power per
    frequency bin; here a frequency-by-segment
    matrix), and INC051 (two series per bin). Not
    provable here: the frequency/time axes
    themselves (spectrogram(scores)[0]/[1] are not
    the spectrogram matrix), the bare
    (freqs, times, Sxx) tuple, and any
    call _spec_call_source does not prove.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _spec_source(node.left, pair_names)
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) in (2, -1):
        return _spec_call_source(node.value, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt"):
        if len(node.args) != 1:
            return None
        return _spec_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _spec_source(node.args[0], pair_names)
    return None

def _spec_weightish(node, pair_names):
    """True for a spectrogram matrix of weights/scores."""
    source = _spec_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _spec_value_line(node, pair_names, target_name=None):
    """Line of a spectrogram matrix producing this value.

    Unwraps conversion/normalization wrappers
    (list(scipy.signal.spectrogram(scores)[2]),
    normalize(signal.spectrogram(scores)[2]),
    .tolist(), scipy.signal.spectrogram(scores)[2] /
    len(scores), [float(w) for w in
    scipy.signal.spectrogram(scores)[2]]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(scipy.signal.spectrogram(scores)[2]) (the
    dominant frequency/time cell, for analysis), and one
    element (scipy.signal.spectrogram(scores)[2][-1]) are
    clean, as is a spectrogram only for logging -- it never
    reaches set_weights as values. The frequency
    axes (scipy.signal.spectrogram(scores)[0]/[1]) are not
    the spectrogram matrix and are clean here. Sorting/reversing/
    slicing/filtering/deduplicating/merging/
    repeating/rolling/accumulating/differencing the
    spectrogram matrix (or taking its gradient or
    argsorting/argpartitioning/partitioning/
    nonzero-ing/binning/counting/convolving/
    interpolating/transforming it) is INC022-INC051,
    not a second finding here; a bare
    already-transformed source inside the spectrogram
    (scipy.signal.spectrogram(np.cumsum(scores))[2])
    likewise stays the inner transform's rule. A spectrogram
    of an argsort/argpartition/partition/nonzero/
    bin/count/convolution/interpolation/FFT/DCT/
    DST/HFFT/DCTN/DSTN/FFT2/RFFT2/FFTN/RFFTN/Hilbert
    result is this rule (the outer spectrogram
    op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an unknown
    series through a neutral variable, one value
    extracted per miner from that miner's own
    history, and transforming the UID list itself
    stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # spectrogram matrix is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of a spectrogram matrix are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of a spectrogram matrix are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of a spectrogram matrix are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of a spectrogram matrix is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _hilbert_source(node, pair_names) is not None:
        # Hilbert envelope of this vector is INC049
        # (the outer analytic-signal op), not here.
        return None
    if _psd_source(node, pair_names) is not None:
        # Welch PSD of this vector is INC050 (the
        # outer spectral-density op), not here.
        return None
    if _csd_source(node, pair_names) is not None:
        # Cross-spectrum/coherence of this vector is
        # INC051 (the outer cross-spectral op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _spec_source(node.value, pair_names) \
            is not None:
        # One element of a spectrogram matrix is a
        # scalar extraction, not the whole vector.
        return None
    source = _spec_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "welch", "periodogram", "csd", "coherence", "hilbert", "hilbert2", "fftn", "rfftn", "fft2", "rfft2", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # A spectrogram/transform form this rule deliberately
        # does not prove (scores.spectrogram, foo.spectrogram,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _hilbert_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _spec_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be a spectrogram vector.
        return _spec_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _spec_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _spec_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _spec_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _spec_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc052_spec_weight_lines(tree):
    """Spectrogram lines whose result reaches set_weights.

    Sending the spectrogram of the scores
    themselves as weights -- weights =
    scipy.signal.spectrogram(scores)[2], or freqs, times, weights
    = scipy.signal.spectrogram(scores) -- replaces each
    miner's weight with power in a frequency/time
    cell: every entry mixes every miner in UID
    order, an order with no meaning between
    miners, and the shape is frequency bins by
    time segments, not the number of miners. Distinct from INC040
    (a kernel mixes neighbouring miners; here the
    whole vector becomes a spectrum), INC041 (the
    series resampled at query points), INC042
    (one-dimensional frequency-bin magnitudes),
    INC043 (cosine coefficients), INC044 (sine
    coefficients), INC045 (Hermitian spectrum),
    INC046 (n-dimensional DCT/DST coefficients),
    INC047 (two-dimensional FFT coefficients),
    INC048 (n-dimensional FFT coefficients), and
    INC049 (analytic-signal envelope in the miner
    positions; here power per frequency/time cell),
    INC050 (power per frequency bin; here a
    frequency-by-segment matrix), and INC051
    (two series per bin).
    Narrow flow-based trigger per scope, in source
    order: only provable scipy.signal
    spectrogram forms fire (the [2] Sxx
    element, the third element of an unpacked
    (freqs, times, Sxx) tuple, or [2] of a variable holding
    that tuple), the spectrogram matrix must reach a
    set_weights weights argument as values, and a
    spectrogram only for logging/analysis (including a
    dominant-cell argmax or a mean entry), one value
    extracted per miner from that miner's own
    history, the frequency/time axis elements
    [0]/[1], and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names, spec_tuples):

        def tuple_spec_line(node, target_name=None, direct=False):
            """Line of a spectrogram held in a (freqs, times, Sxx) tuple variable.

            result = scipy.signal.spectrogram(scores) then
            result[2] (also under normalize/list/sqrt
            wrappers) is the spectrogram matrix; result[0]/result[1] are
            the frequency/time axes, a reduction/extraction
            is one analysis value, and an outer
            sort/slice/filter/dedup/merge/repeat/roll/
            sequence/index/count/convolution/
            interpolation/transform op on it is that
            op's rule (INC022-INC051), not this one.
            """
            if node is None:
                return None
            if isinstance(node, ast.Subscript) \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id in spec_tuples \
                    and _literal_int(node.slice) in (2, -1):
                return spec_tuples[node.value.id]
            if isinstance(node, ast.Call) and _call_name(node) in (
                    "sum", "len", "min", "max", "any", "all",
                    "bool", "take", "index_select", "gather",
                    "zip", "argmax", "argmin", "mean",
                    "median", "std", "var", "average", "norm",
                    "argsort", "argpartition", "partition",
                    "irfft", "ifft", "ihfft", "idct", "idst",
                    "idctn", "idstn", "ifft2", "irfft2",
                    "ifftn", "irfftn"):
                return None
            # Suppress only when an inner rule provably
            # fires on this same node (its value-line
            # with the target its own flow would use:
            # sorted/permuted/resized/filtered direct
            # checks pass no target, the rest pass
            # "weights"); otherwise this outer op
            # reports it instead of staying silent.
            plain_target = None if direct else target_name
            rest_target = "weights" if direct else target_name
            if _sorted_value_line(node, pair_names,
                                  plain_target) is not None \
                    or _permuted_value_line(
                        node, pair_names, plain_target) \
                    is not None \
                    or _resized_value_line(
                        node, pair_names, plain_target) \
                    is not None \
                    or _filtered_value_line(
                        node, pair_names, plain_target) \
                    is not None \
                    or _dedup_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _merged_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _repeated_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _rolled_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _cumsum_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _cumprod_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _diff_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _gradient_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _argsort_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _argpartition_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _partition_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _nonzero_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _bin_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _count_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _conv_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _interp_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _fft_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _dct_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _dst_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _hfft_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _dctn_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _fft2_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _fftn_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _hilbert_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _psd_value_line(
                        node, pair_names, rest_target) \
                    is not None \
                    or _csd_value_line(
                        node, pair_names, rest_target) \
                    is not None:
                return None
            if isinstance(node, (ast.ListComp, ast.SetComp,
                                 ast.GeneratorExp)):
                if any(gen.ifs for gen in node.generators) \
                        and _filtered_value_line(
                            node, pair_names,
                            None if direct else target_name) \
                        is not None:
                    return None  # filtering is INC025
                if _comp_index_use(node):
                    return None
                for gen in node.generators:
                    line = tuple_spec_line(gen.iter, target_name, direct)
                    if line is not None:
                        return line
                return None
            if isinstance(node, ast.Subscript):
                if _literal_int(node.slice) is not None:
                    return None  # one extracted entry
                return tuple_spec_line(node.value, target_name, direct)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.expr):
                    line = tuple_spec_line(child, target_name, direct)
                    if line is not None:
                        return line
            return None

        def spec_call_line(value, target_name, unpack=False):
            """Line if a bare spectrogram tuple is spectrogram taint.

            Mirrors _spec_value_line's source test for
            the unpacked/tuple-variable forms: a bare
            already-transformed source stays the inner
            rule, an index/count/convolution/
            interpolation/transform source is this
            outer op, and the source must name
            weights/scores (or land in a weight/score
            target from a non-UID, non-literal source,
            or reference a permuted/transformed
            neutral variable).
            """
            source = _spec_call_source(value, pair_names)
            if source is None:
                return None
            if _sorted_value_line(source, pair_names,
                                  target_name) is not None \
                    or _permuted_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _resized_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _filtered_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _dedup_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _merged_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _repeated_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _rolled_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _cumsum_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _cumprod_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _diff_value_line(
                        source, pair_names, target_name) \
                    is not None \
                    or _gradient_value_line(
                        source, pair_names, target_name) \
                    is not None:
                # A bare already-transformed source stays
                # the inner rule -- except in the unpacked
                # form, where the inner flow cannot see
                # the tuple target and would stay silent,
                # so this outer op reports it instead.
                return value.lineno if unpack else None
            if _nonzero_source_weightish(source) \
                    or _argsort_weightish(source, pair_names) \
                    or _argpartition_weightish(source, pair_names) \
                    or _partition_weightish(source, pair_names) \
                    or _nonzero_weightish(source, pair_names) \
                    or _bin_weightish(source, pair_names) \
                    or _count_weightish(source, pair_names) \
                    or _conv_weightish(source, pair_names) \
                    or _interp_weightish(source, pair_names) \
                    or _fft_weightish(source, pair_names) \
                    or _fftn_weightish(source, pair_names) \
                    or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) \
                    or _hilbert_weightish(source, pair_names) \
                    or _fft2_weightish(source, pair_names) \
                    or _dctn_weightish(source, pair_names) \
                    or _dct_weightish(source, pair_names) \
                    or _dst_weightish(source, pair_names) \
                    or _hfft_weightish(source, pair_names) \
                    or _value_referenced_names(source) \
                    & permuted_names \
                    or (target_name
                        and _is_weight_name(target_name)
                        and not _nonzero_source_uidish(source)
                        and not isinstance(
                            source, (ast.List, ast.Tuple))):
                return value.lineno
            return None

        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _hilbert_source(weights, pair_names) is not None:
                    continue  # outer Hilbert envelope is INC049
                if _psd_source(weights, pair_names) is not None:
                    continue  # outer Welch PSD is INC050
                if _csd_source(weights, pair_names) is not None:
                    continue  # outer cross-spectrum is INC051
                hits = []
                direct = _spec_value_line(
                    weights, pair_names, "weights")
                if direct is None:
                    direct = tuple_spec_line(weights, direct=True)
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fftn_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_spec = _spec_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fftn_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _hilbert_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/transform op on an
                # spectrogram matrix
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_spec below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_spec:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the spectrogram taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                                 or _csd_call_source(
                                     value.value, pair_names)))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names))):
                # One extracted entry is a scalar, not
                # the spectrogram matrix; a welch/csd tuple element [1]
                # and a spectrogram tuple element [2] are
                # the vectors themselves.
                referenced = set()

            # Unpacked (freqs, times, Sxx) tuple: only the third
            # element carries the spectrogram taint; the
            # frequency/time axis elements are clean.
            for target in targets:
                if isinstance(target, (ast.Tuple, ast.List)) \
                        and len(target.elts) == 3 \
                        and all(isinstance(elt, ast.Name)
                                for elt in target.elts) \
                        and not isinstance(node, ast.AugAssign):
                    freq_name = target.elts[0].id
                    time_name = target.elts[1].id
                    spec_name = target.elts[2].id
                    line = spec_call_line(value, spec_name, unpack=True)
                    tainted.pop(freq_name, None)
                    permuted_names.discard(freq_name)
                    spec_tuples.pop(freq_name, None)
                    tainted.pop(time_name, None)
                    permuted_names.discard(time_name)
                    spec_tuples.pop(time_name, None)
                    if line is not None:
                        tainted[spec_name] = line
                        permuted_names.add(spec_name)
                    else:
                        tainted.pop(spec_name, None)
                        permuted_names.discard(spec_name)
                    spec_tuples.pop(spec_name, None)
            for name in names:
                line = _spec_value_line(value, pair_names, name)
                if line is None:
                    line = tuple_spec_line(value, name)
                if not isinstance(node, ast.AugAssign):
                    tuple_line = spec_call_line(value, name)
                    if tuple_line is not None:
                        spec_tuples[name] = tuple_line
                    else:
                        spec_tuples.pop(name, None)
                if is_spec and _value_referenced_names(
                        _spec_source(value, pair_names)
                ) & permuted_names:
                    # A spectrogram transform of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer spectrogram op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set(), {})
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names, spec_tuples = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names),
                               dict(spec_tuples))
    return lines



def _detrend_source(node, pair_names):
    """Source expr of a provable detrended vector.

    Forms: scipy.signal.detrend(scores) /
    signal.detrend(scores), with a data= keyword, the
    real signature (data, axis, type, bp,
    overwrite_data), axis only provably 0 or -1, type
    only provably 'linear' or 'constant' when literal,
    plus the magnitude spellings abs(...), np.square(...),
    np.abs(...) ** 2, np.power(..., 2), and
    np.sqrt(np.abs(...)). Detrending treats the score
    vector as a signal in UID order -- an order with no
    meaning between miners -- and subtracts the
    best-fit line (or the mean) along that order, so
    every residual depends on every miner's position
    and score, can go negative, and is not any one
    miner's measured score. Distinct from INC032
    (successive differences), INC034 (gradient),
    INC040 (a kernel mixes neighbouring miners),
    INC041 (resampling), INC042-INC048 (frequency
    coefficients), INC049 (detrended residuals),
    INC050 (power per frequency bin), INC051 (two
    series per bin), and INC052 (frequency-by-segment
    matrix; here residuals in the miner positions).
    Not provable here: scores.detrend() / foo.detrend /
    np.detrend / torch.detrend / scipy.fft.detrend /
    matplotlib detrend forms (no such APIs proven),
    a bare detrend, extra positional arguments beyond
    the real signature, an axis other than the provable
    miner axis (0 or -1; axis is the second
    positional), a literal type other than
    'linear'/'constant', unknown keywords, a missing
    source, a duplicated data=, and uid/weight pairs
    as the source.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _detrend_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt", "real"):
        if len(node.args) != 1:
            return None
        return _detrend_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _detrend_source(node.args[0], pair_names)
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "detrend":
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "signal":
        pass
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "signal" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    if len(node.args) > 5:
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if set(keywords) - {"data", "axis", "type", "bp",
                        "overwrite_data"}:
        return None
    if node.args and "data" in keywords:
        return None
    source = node.args[0] if node.args else keywords.get("data")
    if source is None:
        return None
    axis = node.args[1] if len(node.args) >= 2 \
        else keywords.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    type_arg = node.args[2] if len(node.args) >= 3 \
        else keywords.get("type")
    if isinstance(type_arg, ast.Constant) \
            and type_arg.value not in ("linear", "constant"):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source


def _detrend_weightish(node, pair_names):
    """True for a detrended vector of weights/scores."""
    source = _detrend_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _detrend_value_line(node, pair_names, target_name=None):
    """Line of an detrended vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(scipy.signal.detrend(scores)),
    normalize(scipy.signal.detrend(scores)),
    .tolist(), scipy.signal.detrend(scores) /
    len(scores), [float(w) for w in
    scipy.signal.detrend(scores)]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(scipy.signal.detrend(scores)) (the
    dominant entry, for analysis), and one
    element (scipy.signal.detrend(scores)[-1]) are
    clean, as is a detrend only for logging -- it
    never reaches set_weights as values. The real
    component (scipy.signal.detrend(scores).real) is
    the original signal itself and is clean, as is
    an inverse transform back to the miner domain.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the detrended vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating/
    transforming it) is INC022-INC052, not a second
    finding here; a bare already-transformed source
    inside the detrend
    (np.abs(scipy.signal.hilbert(np.cumsum(scores))))
    likewise stays the inner transform's rule. A
    detrend of an argsort/argpartition/
    partition/nonzero/bin/count/convolution/
    interpolation/FFT/DCT/DST/HFFT/DCTN/DSTN/FFT2/
    RFFT2/FFTN/RFFTN result is this rule (the outer
    analytic-signal op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # detrended vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an detrended vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of an detrended vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of an detrended vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of an detrended vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # PSD of this vector is INC050 (the outer
        # spectral-density op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and (_detrend_source(node.value, pair_names)
                 is not None
                 or _filter_source(node.value, pair_names)
                 is not None or _resample_source(node.value, pair_names) is not None):
        # One element of an detrended vector is a
        # scalar extraction, not the whole vector.
        return None
    source = _detrend_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "fftn", "rfftn", "fft2", "rfft2", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # A detrend/transform form this rule deliberately
        # does not prove (scores.detrend, foo.detrend,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _detrend_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an detrended vector.
        return _detrend_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _detrend_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _detrend_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _detrend_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _detrend_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc053_detrend_weight_lines(tree):
    """detrended lines whose result reaches set_weights.

    Sending the detrend of the scores themselves as
    weights -- weights = scipy.signal.detrend(scores)
    -- replaces each miner's weight with an
    detrended residuals value: every entry
    mixes every miner in UID order, an order with no
    meaning between miners, and entries are complex.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    becomes an detrended series), INC041
    (the series resampled at query points),
    INC042 (one-dimensional frequency-bin magnitudes),
    INC043 (cosine coefficients), INC044 (sine
    coefficients), INC045 (Hermitian spectrum), and
    INC046 (n-dimensional DCT/DST coefficients),
    INC047 (two-dimensional FFT coefficients), and
    INC048 (n-dimensional FFT coefficients; here the
    detrended residuals). Narrow
    flow-based trigger per scope, in source order:
    only provable scipy.signal detrend forms
    fire, the detrended vector must reach a
    set_weights weights argument as values, and a
    detrend only for
    logging/analysis (including a
    dominant-entry argmax or a mean
    entry), one value extracted per miner
    from that miner's own history, the real
    component back to the original signal, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _hilbert_source(weights, pair_names) is not None or _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer Hilbert/PSD/CSD/spectrogram is INC049-INC052
                hits = []
                direct = _detrend_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fftn_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_detrend = _detrend_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fftn_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/transform op on an
                # detrended vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_detrend below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_detrend:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the analytic-signal taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted entry is a scalar, not
                # the detrended vector.
                referenced = set()
            for name in names:
                line = _detrend_value_line(value, pair_names, name)
                if is_detrend and _value_referenced_names(
                        _detrend_source(value, pair_names)
                ) & permuted_names:
                    # A detrend of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer analytic-signal op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines





def _filter_source(node, pair_names):
    """Source expr of a provable filtered/smoothed vector.

    Forms: scipy.signal.lfilter(b, a, scores) /
    signal.filtfilt(b, a, scores) /
    scipy.signal.savgol_filter(scores, 5, 2), with
    keyword spellings of the real signatures
    (lfilter/filtfilt: b, a, x, axis, ...;
    savgol_filter: x, window_length, polyorder,
    deriv, delta, axis, mode, cval), axis only
    provably 0 or -1, literal padtype/method/mode
    only real values, plus the magnitude spellings
    abs(...), np.square(...), np.abs(...) ** 2,
    np.power(..., 2), and np.sqrt(np.abs(...)).
    Filtering/smoothing treats the score vector as
    a signal in UID order -- an order with no
    meaning between miners -- so each output mixes
    neighbouring miners' scores (lfilter/filtfilt
    recursively, savgol over its window) and is not
    any one miner's measured score. Distinct from
    INC040 (a bare kernel convolution/correlation;
    here a designed IIR/FIR filter or Savitzky-Golay
    smoothing), INC032/INC034 (differences/gradient),
    INC041 (resampling), INC042-INC053 (frequency
    coefficients, envelope, PSD, cross-spectrum,
    spectrogram, detrended residuals; here values
    back in the miner positions but mixed across
    neighbours). Not provable here:
    scores.lfilter() / foo.filtfilt / np.savgol_filter
    / torch forms (no such APIs proven), a bare
    lfilter/filtfilt/savgol_filter, missing b/a or
    window_length/polyorder, extra positional
    arguments beyond the real signature, an axis
    other than the provable miner axis (0 or -1), a
    literal padtype/method/mode that is not real,
    unknown or duplicated keywords, a missing
    source, lfilter with zi (returns a tuple), and
    uid/weight pairs as the source.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _filter_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt", "real"):
        if len(node.args) != 1:
            return None
        return _filter_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _filter_source(node.args[0], pair_names)
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in (
                "lfilter", "filtfilt", "savgol_filter"):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "signal":
        pass
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "signal" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    signatures = {
        "lfilter": ("b", "a", "x", "axis", "zi"),
        "filtfilt": ("b", "a", "x", "axis", "padtype",
                     "padlen", "method", "irlen"),
        "savgol_filter": ("x", "window_length",
                          "polyorder", "deriv", "delta",
                          "axis", "mode", "cval"),
    }
    params = signatures[node.func.attr]
    if len(node.args) > len(params):
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if None in keywords or set(keywords) - set(params):
        return None
    if set(keywords) & set(params[:len(node.args)]):
        return None
    bound = dict(zip(params, node.args))
    bound.update(keywords)
    if node.func.attr == "savgol_filter":
        if not {"x", "window_length", "polyorder"} \
                <= set(bound):
            return None
        mode = bound.get("mode")
        if isinstance(mode, ast.Constant) \
                and mode.value not in (
                    "mirror", "constant", "nearest",
                    "wrap", "interp"):
            return None
    else:
        if not {"b", "a", "x"} <= set(bound):
            return None
        if node.func.attr == "lfilter":
            zi = bound.get("zi")
            if zi is not None and not (
                    isinstance(zi, ast.Constant)
                    and zi.value is None):
                return None
        else:
            padtype = bound.get("padtype")
            if isinstance(padtype, ast.Constant) \
                    and padtype.value not in (
                        "odd", "even", "constant", None):
                return None
            method = bound.get("method")
            if isinstance(method, ast.Constant) \
                    and method.value not in ("pad", "gust"):
                return None
    source = bound.get("x")
    if source is None:
        return None
    axis = bound.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source

def _filter_weightish(node, pair_names):
    """True for a filtered vector of weights/scores."""
    source = _filter_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _filter_value_line(node, pair_names, target_name=None):
    """Line of an filtered vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(scipy.signal.filter(scores)),
    normalize(scipy.signal.filter(scores)),
    .tolist(), scipy.signal.filter(scores) /
    len(scores), [float(w) for w in
    scipy.signal.filter(scores)]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(scipy.signal.filter(scores)) (the
    dominant entry, for analysis), and one
    element (scipy.signal.filter(scores)[-1]) are
    clean, as is a filter only for logging -- it
    never reaches set_weights as values. The real
    component (scipy.signal.filter(scores).real) is
    the original signal itself and is clean, as is
    an inverse transform back to the miner domain.
    Sorting/reversing/slicing/filtering/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the filtered vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating/
    transforming it) is INC022-INC052, not a second
    finding here; a bare already-transformed source
    inside the filter
    (np.abs(scipy.signal.hilbert(np.cumsum(scores))))
    likewise stays the inner transform's rule. A
    filter of an argsort/argpartition/
    partition/nonzero/bin/count/convolution/
    interpolation/FFT/DCT/DST/HFFT/DCTN/DSTN/FFT2/
    RFFT2/FFTN/RFFTN result is this rule (the outer
    analytic-signal op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional filtering).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # filtered vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an filtered vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of an filtered vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of an filtered vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of an filtered vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None or _decimate_source(node, pair_names) is not None:
        # PSD of this vector is INC050 (the outer
        # spectral-density op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _filter_source(node.value, pair_names) \
            is not None:
        # One element of an filtered vector is a
        # scalar extraction, not the whole vector.
        return None
    source = _filter_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "fftn", "rfftn", "fft2", "rfft2", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # A filter/transform form this rule deliberately
        # does not prove (scores.filter, foo.filter,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _filter_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an filtered vector.
        return _filter_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _filter_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _filter_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _filter_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _filter_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc054_filter_weight_lines(tree):
    """filtered lines whose result reaches set_weights.

    Sending the filter of the scores themselves as
    weights -- weights = scipy.signal.filter(scores)
    -- replaces each miner's weight with an
    filtered residuals value: every entry
    mixes every miner in UID order, an order with no
    meaning between miners, and entries are complex.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    becomes an filtered series), INC041
    (the series resampled at query points),
    INC042 (one-dimensional frequency-bin magnitudes),
    INC043 (cosine coefficients), INC044 (sine
    coefficients), INC045 (Hermitian spectrum), and
    INC046 (n-dimensional DCT/DST coefficients),
    INC047 (two-dimensional FFT coefficients), and
    INC048 (n-dimensional FFT coefficients; here the
    filtered residuals). Narrow
    flow-based trigger per scope, in source order:
    only provable scipy.signal filter forms
    fire, the filtered vector must reach a
    set_weights weights argument as values, and a
    filter only for
    logging/analysis (including a
    dominant-entry argmax or a mean
    entry), one value extracted per miner
    from that miner's own history, the real
    component back to the original signal, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _hilbert_source(weights, pair_names) is not None or _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None or _decimate_source(weights, pair_names) is not None:
                    continue  # outer Hilbert/PSD/CSD/spectrogram is INC049-INC052
                hits = []
                direct = _filter_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fftn_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_filter = _filter_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fftn_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/transform op on an
                # filtered vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_filter below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_filter:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the analytic-signal taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted entry is a scalar, not
                # the filtered vector.
                referenced = set()
            for name in names:
                line = _filter_value_line(value, pair_names, name)
                if is_filter and _value_referenced_names(
                        _filter_source(value, pair_names)
                ) & permuted_names:
                    # A filter of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer analytic-signal op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines

def _resample_source(node, pair_names):
    """Source expr of a provable resampled vector.

    Forms: scipy.signal.resample(scores, num) /
    signal.resample_poly(scores, up, down), with
    keyword spellings of the real signatures
    (resample: x, num, t, axis, window, domain;
    resample_poly: x, up, down, axis, window,
    padtype, cval), num / up+down required, axis
    only provably 0 or -1, literal domain only
    'time'/'freq', literal padtype only real
    values, plus the magnitude spellings abs(...),
    np.square(...), np.abs(...) ** 2,
    np.power(..., 2), and np.sqrt(np.abs(...)).
    Resampling treats the score vector as a signal
    in UID order -- an order with no meaning
    between miners -- and rebuilds it at a new
    sample count/rate (Fourier shortening/zero-
    padding, or polyphase up/down filtering), so
    each output mixes miners across the whole UID
    order (and the length need not even match the
    UID list); it is not any one miner's measured
    score. Distinct from INC041 (np.interp at query
    points, or a calibration curve mapping each
    miner's own score), INC054 (filtered/smoothed
    values back in the miner positions), INC040
    (bare kernel convolution), INC032/INC034, and
    INC042-INC053 (frequency coefficients, envelope,
    PSD, cross-spectrum, spectrogram, detrended
    residuals). Not provable here:
    scores.resample() / foo.resample_poly /
    np.resample / pandas-style forms (no such APIs
    proven), a bare resample/resample_poly, missing
    num or up/down, extra positional arguments
    beyond the real signature, an axis other than
    the provable miner axis (0 or -1), a literal
    domain/padtype that is not real, unknown or
    duplicated keywords, a missing source, resample
    with t (returns a tuple), and uid/weight pairs
    as the source.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _resample_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt", "real"):
        if len(node.args) != 1:
            return None
        return _resample_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _resample_source(node.args[0], pair_names)
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr not in (
                "resample", "resample_poly"):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "signal":
        pass
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "signal" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    signatures = {
        "resample": ("x", "num", "t", "axis", "window",
                     "domain"),
        "resample_poly": ("x", "up", "down", "axis",
                          "window", "padtype", "cval"),
    }
    params = signatures[node.func.attr]
    if len(node.args) > len(params):
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if None in keywords or set(keywords) - set(params):
        return None
    if set(keywords) & set(params[:len(node.args)]):
        return None
    bound = dict(zip(params, node.args))
    bound.update(keywords)
    if node.func.attr == "resample":
        if not {"x", "num"} <= set(bound):
            return None
        t_arg = bound.get("t")
        if t_arg is not None and not (
                isinstance(t_arg, ast.Constant)
                and t_arg.value is None):
            return None
        domain = bound.get("domain")
        if isinstance(domain, ast.Constant) \
                and domain.value not in ("time", "freq"):
            return None
    else:
        if not {"x", "up", "down"} <= set(bound):
            return None
        padtype = bound.get("padtype")
        if isinstance(padtype, ast.Constant) \
                and padtype.value not in (
                    "constant", "line", "mean", "median",
                    "maximum", "minimum", "symmetric",
                    "reflect", "edge", "wrap", "smooth",
                    "antireflect", "antisymmetric"):
            return None
    source = bound.get("x")
    if source is None:
        return None
    axis = bound.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source

def _resample_weightish(node, pair_names):
    """True for a resampled vector of weights/scores."""
    source = _resample_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _resample_value_line(node, pair_names, target_name=None):
    """Line of a resampled vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(scipy.signal.resample(scores, num)),
    normalize(scipy.signal.resample(scores, num)),
    .tolist(), scipy.signal.resample(scores, num) /
    len(scores), [float(w) for w in
    scipy.signal.resample(scores, num)]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(scipy.signal.resample(scores, num)) (the
    dominant entry, for analysis), and one
    element (scipy.signal.resample(scores, num)[-1]) are
    clean, as is a resample only for logging -- it
    never reaches set_weights as values. The real
    component (scipy.signal.resample(scores, num).real) is
    the original signal itself and is clean, as is
    an inverse transform back to the miner domain.
    Sorting/reversing/slicing/resampling/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the resampled vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating/
    transforming it) is INC022-INC054, not a second
    finding here; a bare already-transformed source
    inside the resample
    (np.abs(scipy.signal.hilbert(np.cumsum(scores))))
    likewise stays the inner transform's rule. A
    resample of an argsort/argpartition/
    partition/nonzero/bin/count/convolution/
    interpolation/FFT/DCT/DST/HFFT/DCTN/DSTN/FFT2/
    RFFT2/FFTN/RFFTN result is this rule (the outer
    analytic-signal op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional resampling).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # resampled vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an resampled vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of an resampled vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of an resampled vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of an resampled vector is
        # INC041 (the outer resampling op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None:
        # PSD of this vector is INC050 (the outer
        # spectral-density op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _resample_source(node.value, pair_names) \
            is not None:
        # One element of an resampled vector is a
        # scalar extraction, not the whole vector.
        return None
    source = _resample_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "fftn", "rfftn", "fft2", "rfft2", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # A resample/transform form this rule deliberately
        # does not prove (scores.resample, foo.resample,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _resample_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an resampled vector.
        return _resample_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _resample_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _resample_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _resample_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _resample_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc055_resample_weight_lines(tree):
    """resampled lines whose result reaches set_weights.

    Sending the resample of the scores themselves as
    weights -- weights = scipy.signal.resample(scores, num)
    -- replaces each miner's weight with an
    resampled sample value: every entry
    mixes every miner in UID order, an order with no
    meaning between miners, and entries are complex.
    Distinct from INC040 (a kernel mixes
    neighbouring miners; here the whole vector
    becomes a resampled series), INC041
    (the series resampled at query points),
    INC042 (one-dimensional frequency-bin magnitudes),
    INC043 (cosine coefficients), INC044 (sine
    coefficients), INC045 (Hermitian spectrum), and
    INC046 (n-dimensional DCT/DST coefficients),
    INC047 (two-dimensional FFT coefficients), and
    INC048 (n-dimensional FFT coefficients; here the
    resampled samples). Narrow
    flow-based trigger per scope, in source order:
    only provable scipy.signal resample forms
    fire, the resampled vector must reach a
    set_weights weights argument as values, and a
    resample only for
    logging/analysis (including a
    dominant-entry argmax or a mean
    entry), one value extracted per miner
    from that miner's own history, the real
    component back to the original signal, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not suppress
    it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _hilbert_source(weights, pair_names) is not None or _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None:
                    continue  # outer Hilbert/PSD/CSD/spectrogram is INC049-INC052
                hits = []
                direct = _resample_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fftn_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_resample = _resample_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fftn_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/transform op on an
                # resampled vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_resample below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_resample:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the analytic-signal taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted entry is a scalar, not
                # the resampled vector.
                referenced = set()
            for name in names:
                line = _resample_value_line(value, pair_names, name)
                if is_resample and _value_referenced_names(
                        _resample_source(value, pair_names)
                ) & permuted_names:
                    # A resample of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer analytic-signal op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines

def _decimate_source(node, pair_names):
    """Source expr of a provable decimated vector.

    Forms: scipy.signal.decimate(scores, q) /
    signal.decimate(scores, q, n, ftype, axis,
    zero_phase), with keyword spellings of the
    real signature (x, q, n=None, ftype='iir',
    axis=-1, zero_phase=True), x and q required,
    a literal q only a positive integer, axis
    only provably 0 or -1, a literal ftype only
    'iir'/'fir' (a dlti filter instance is a
    non-literal and stays provable), a literal
    zero_phase only True/False/None, plus the
    magnitude spellings abs(...), np.square(...),
    np.abs(...) ** 2, np.power(..., 2), and
    np.sqrt(np.abs(...)). Decimation treats the
    score vector as a signal in UID order -- an
    order with no meaning between miners --
    applies an anti-aliasing lowpass filter
    along that order, and keeps only every q-th
    filtered sample, so each output mixes
    neighbouring miners, most miners vanish,
    and the length (ceil(n/q)) need not match
    the UID list; it is not any one miner's
    measured score. Distinct from INC024 (a
    plain slice scores[::q] keeps the exact
    measured values of the miners it keeps, with
    no filtering or mixing), INC055 (resample /
    resample_poly rebuild the series at a new
    sample count/rate, Fourier or polyphase
    up/down), INC054 (filtered values back in
    every miner position, same length), INC041,
    INC040, INC032/INC034, and INC042-INC053.
    Not provable here: scores.decimate() /
    foo.decimate / np.decimate (no such APIs
    proven), a bare decimate, missing x or q, a
    literal q below 1, extra positional
    arguments beyond the real signature, an
    axis other than the provable miner axis (0
    or -1), a literal ftype/zero_phase that is
    not real, unknown or duplicated keywords, a
    missing source, and uid/weight pairs as the
    source.
    """
    if isinstance(node, ast.BinOp) \
            and isinstance(node.op, ast.Pow) \
            and _number_literal_value(node.right) == 2:
        return _decimate_source(node.left, pair_names)
    if not isinstance(node, ast.Call):
        return None
    name = _call_name(node)
    if name in ("abs", "absolute", "square", "sqrt", "real"):
        if len(node.args) != 1:
            return None
        return _decimate_source(node.args[0], pair_names)
    if name == "power":
        if len(node.args) != 2 \
                or _number_literal_value(node.args[1]) != 2:
            return None
        return _decimate_source(node.args[0], pair_names)
    if not isinstance(node.func, ast.Attribute) \
            or node.func.attr != "decimate":
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) \
            and receiver.id == "signal":
        pass
    elif isinstance(receiver, ast.Attribute) \
            and receiver.attr == "signal" \
            and isinstance(receiver.value, ast.Name) \
            and receiver.value.id == "scipy":
        pass
    else:
        return None
    params = ("x", "q", "n", "ftype", "axis",
              "zero_phase")
    if len(node.args) > len(params):
        return None
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if None in keywords or set(keywords) - set(params):
        return None
    if set(keywords) & set(params[:len(node.args)]):
        return None
    bound = dict(zip(params, node.args))
    bound.update(keywords)
    if not {"x", "q"} <= set(bound):
        return None
    q_arg = bound.get("q")
    if _literal_int(q_arg) is not None \
            and _literal_int(q_arg) < 1:
        return None
    ftype = bound.get("ftype")
    if isinstance(ftype, ast.Constant) \
            and ftype.value not in ("iir", "fir"):
        return None
    zero_phase = bound.get("zero_phase")
    if isinstance(zero_phase, ast.Constant) \
            and zero_phase.value not in (True, False, None):
        return None
    source = bound.get("x")
    if source is None:
        return None
    axis = bound.get("axis")
    if axis is not None and _literal_int(axis) not in (0, -1):
        return None
    if isinstance(source, ast.Call) \
            and _call_name(source) == "zip":
        return None
    if isinstance(source, ast.Name) \
            and source.id in pair_names:
        return None
    return source

def _decimate_weightish(node, pair_names):
    """True for a decimated vector of weights/scores."""
    source = _decimate_source(node, pair_names)
    return source is not None \
        and _nonzero_source_weightish(source)


def _decimate_value_line(node, pair_names, target_name=None):
    """Line of a decimated vector producing this value.

    Unwraps conversion/normalization wrappers
    (list(scipy.signal.decimate(scores, 2)),
    normalize(scipy.signal.decimate(scores, 2)),
    .tolist(), scipy.signal.decimate(scores, 2) /
    len(scores), [float(w) for w in
    scipy.signal.decimate(scores, 2)]). A reduction/
    extraction wrapper carries no pairing:
    len(...), sum(...), np.mean(...),
    np.argmax(scipy.signal.decimate(scores, 2)) (the
    dominant entry, for analysis), and one
    element (scipy.signal.decimate(scores, 2)[-1]) are
    clean, as is a decimate only for logging -- it
    never reaches set_weights as values. The real
    component (scipy.signal.decimate(scores, 2).real) is
    the original signal itself and is clean, as is
    an inverse transform back to the miner domain.
    Sorting/reversing/slicing/decimating/
    deduplicating/merging/repeating/rolling/
    accumulating/differencing the decimated vector
    (or taking its gradient or argsorting/
    argpartitioning/partitioning/nonzero-ing/
    binning/counting/convolving/interpolating/
    transforming it) is INC022-INC055, not a second
    finding here; a bare already-transformed source
    inside the decimate
    (np.abs(scipy.signal.hilbert(np.cumsum(scores))))
    likewise stays the inner transform's rule. A
    decimate of an argsort/argpartition/
    partition/nonzero/bin/count/convolution/
    interpolation/FFT/DCT/DST/HFFT/DCTN/DSTN/FFT2/
    RFFT2/FFTN/RFFTN result is this rule (the outer
    analytic-signal op). The source must name weights/scores (or
    land in a weight/score target from a non-UID,
    non-literal source), so transforming an
    unknown series through a neutral variable, one
    value extracted per miner from that miner's
    own history, and transforming the UID list
    itself stay clean.
    """
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "sum", "len", "min", "max", "any", "all", "bool",
            "take", "index_select", "gather", "zip",
            "argmax", "argmin", "mean", "median", "std",
            "var", "average", "norm"):
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "irfft", "ifft", "ihfft", "idct", "idst",
            "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn"):
        # The inverse transform returns to the miner
        # domain (round-trip / n-dimensional decimating).
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "argsort", "argpartition", "partition"):
        # Argsorting/argpartitioning/partitioning a
        # decimated vector is INC033/INC035/INC036
        # (the outer op), not a second finding here.
        return None
    if _nonzero_source(node, pair_names) is not None:
        # Nonzero indices of an decimated vector are
        # INC037 (the outer index op), not here.
        return None
    if _bin_source(node, pair_names) is not None:
        # Bin indices of an decimated vector are
        # INC038 (the outer index op), not here.
        return None
    if _count_source(node, pair_names) is not None:
        # Per-bin counts of an decimated vector are
        # INC039 (the outer count op), not here.
        return None
    if _conv_source(node, pair_names) is not None:
        # Convolution/correlation of a magnitude
        # vector is INC040 (the outer mixing op),
        # not here.
        return None
    if _interp_source(node, pair_names) is not None:
        # Interpolation of an decimated vector is
        # INC041 (the outer decimating op), not here.
        return None
    if _fft_source(node, pair_names) is not None:
        # FFT magnitude of this vector is INC042
        # (the outer frequency op), not here.
        return None
    if _dct_source(node, pair_names) is not None:
        # DCT magnitude of this vector is INC043
        # (the outer cosine op), not here.
        return None
    if _dst_source(node, pair_names) is not None:
        # DST magnitude of this vector is INC044
        # (the outer sine op), not here.
        return None
    if _hfft_source(node, pair_names) is not None:
        # HFFT magnitude of this vector is INC045
        # (the outer Hermitian op), not here.
        return None
    if _dctn_source(node, pair_names) is not None:
        # DCTN/DSTN magnitude of this vector is INC046
        # (the outer n-dimensional op), not here.
        return None
    if _fft2_source(node, pair_names) is not None:
        # FFT2/RFFT2 magnitude of this vector is INC047
        # (the outer two-dimensional op), not here.
        return None
    if _fftn_source(node, pair_names) is not None:
        # FFTN/RFFTN magnitude of this vector is INC048
        # (the outer n-dimensional op), not here.
        return None
    if _hilbert_source(node, pair_names) is not None or _psd_source(node, pair_names) is not None or _csd_source(node, pair_names) is not None or _spec_source(node, pair_names) is not None or _detrend_source(node, pair_names) is not None or _filter_source(node, pair_names) is not None or _resample_source(node, pair_names) is not None:
        # PSD of this vector is INC050 (the outer
        # spectral-density op), not here.
        return None
    if _functional_sort_source(node, pair_names) is not None \
            or _permutation_source(node, pair_names) is not None:
        return None
    if _dedup_source(node, pair_names) is not None:
        return None
    if _resize_source(node, pair_names) is not None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in (
            "filter", "masked_select", "compress", "topk"):
        return None
    if _merge_segments(node, pair_names) is not None:
        return None
    if _repeat_source(node, pair_names) is not None \
            or _roll_source(node, pair_names) is not None \
            or _cum_source(node, pair_names) is not None:
        return None
    if isinstance(node, (ast.ListComp, ast.SetComp,
                         ast.GeneratorExp, ast.Subscript)) \
            and _filtered_value_line(
                node, pair_names, target_name) is not None:
        return None
    if isinstance(node, ast.Subscript) \
            and _literal_int(node.slice) is not None \
            and _decimate_source(node.value, pair_names) \
            is not None:
        # One element of an decimated vector is a
        # scalar extraction, not the whole vector.
        return None
    source = _decimate_source(node, pair_names)
    if source is None and isinstance(node, ast.Call) \
            and _call_name(node) in ("hilbert", "hilbert2", "welch", "periodogram", "csd", "coherence", "spectrogram", "detrend", "lfilter", "filtfilt", "savgol_filter", "resample", "resample_poly", "decimate", "fftn", "rfftn", "fft2", "rfft2", "dctn", "dstn", "hfft", "dct", "dst", "rfft", "fft"):
        # A decimate/transform form this rule deliberately
        # does not prove (scores.decimate, foo.decimate,
        # extra arguments, missing source, a
        # non-miner axis): do not unwrap into its
        # argument and flag an inner call.
        return None
    if source is not None:
        if _sorted_value_line(source, pair_names,
                              target_name) is not None \
                or _permuted_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _resized_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _filtered_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _dedup_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _merged_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _repeated_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _rolled_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumsum_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _cumprod_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _diff_value_line(
                    source, pair_names, target_name) \
                is not None \
                or _gradient_value_line(
                    source, pair_names, target_name) \
                is not None:
            return None
        if _nonzero_source_weightish(source) \
                or _argsort_weightish(source, pair_names) \
                or _argpartition_weightish(source, pair_names) \
                or _partition_weightish(source, pair_names) \
                or _nonzero_weightish(source, pair_names) \
                or _bin_weightish(source, pair_names) \
                or _count_weightish(source, pair_names) \
                or _conv_weightish(source, pair_names) \
                or _interp_weightish(source, pair_names) \
                or _fft_weightish(source, pair_names) or _fftn_weightish(source, pair_names) or _detrend_weightish(source, pair_names) or _psd_weightish(source, pair_names) or _csd_weightish(source, pair_names) or _spec_weightish(source, pair_names) or _filter_weightish(source, pair_names) or _decimate_weightish(source, pair_names) or _resample_weightish(source, pair_names) or _fft2_weightish(source, pair_names) or _dctn_weightish(source, pair_names) or _dct_weightish(source, pair_names) or _dst_weightish(source, pair_names) or _hfft_weightish(source, pair_names) or (
                target_name and _is_weight_name(target_name)
                and not _nonzero_source_uidish(source)
                and not isinstance(
                    source, (ast.List, ast.Tuple))):
            return node.lineno
        return None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        if any(gen.ifs for gen in node.generators):
            return None  # filtering the result is INC025
        if _comp_index_use(node):
            return None
        for gen in node.generators:
            line = _decimate_value_line(gen.iter, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, ast.Subscript):
        # tier_weights[idx] maps indices to weights
        # (clean); only the subscripted value itself
        # can be an decimated vector.
        return _decimate_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, (ast.List, ast.Tuple)):
        for elt in node.elts:
            value = elt.value if isinstance(elt, ast.Starred) \
                else elt
            line = _decimate_value_line(value, pair_names,
                                   target_name)
            if line is not None:
                return line
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                line = _decimate_value_line(child, pair_names,
                                       target_name)
                if line is not None:
                    return line
        return None
    if isinstance(node, ast.Attribute):
        return _decimate_value_line(node.value, pair_names,
                               target_name)
    if isinstance(node, ast.Call):
        parts = []
        if isinstance(node.func, ast.Attribute):
            parts.append(node.func.value)
        parts.extend(node.args)
        parts.extend(kw.value for kw in node.keywords)
        for part in parts:
            line = _decimate_value_line(part, pair_names,
                                   target_name)
            if line is not None:
                return line
    return None


def _inc056_decimate_weight_lines(tree):
    """decimated lines whose result reaches set_weights.

    Sending the decimation of the scores
    themselves as weights -- weights =
    scipy.signal.decimate(scores, 2) -- replaces
    each miner's weight with an anti-alias-
    filtered sample taken every q-th position
    in UID order: every entry mixes
    neighbouring miners in an order with no
    meaning between miners, most miners drop
    out, and the length shrinks. Distinct from
    INC024 (a plain slice keeps exact measured
    values, unmixed), INC055 (resampling
    rebuilds the series at a new count/rate),
    INC054 (filtered values back in every miner
    position), INC041, INC040, and
    INC042-INC053. Narrow flow-based trigger
    per scope, in source order: only provable
    scipy.signal.decimate forms fire, the
    decimated vector must reach a set_weights
    weights argument as values, and decimation
    only for logging/analysis (including a
    dominant-entry argmax or a mean entry), one
    value extracted per miner from that miner's
    own history, a scalar extraction, and
    reassigning plain weights are not flagged.
    Transforming on the UID side does not
    suppress it: those values are unrelated.
    """
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scope_of(node):
        ancestor = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, (ast.FunctionDef,
                                     ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                return ancestor
        return tree

    events = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign,
                             ast.AugAssign)):
            if node.value is not None:
                events.setdefault(id(scope_of(node)), []).append(node)
        elif isinstance(node, ast.Call) \
                and _call_name(node) == "set_weights":
            events.setdefault(id(scope_of(node)), []).append(node)

    def run_scope(scope_events, tainted, pair_names,
                  permuted_names):
        lines = []
        for node in sorted(scope_events,
                           key=lambda n: (n.lineno, n.col_offset)):
            if isinstance(node, ast.Call):  # set_weights
                weights = _weights_arg(node)
                if isinstance(weights, ast.Call) \
                        and _call_name(weights) in (
                            "argsort", "argpartition",
                            "partition"):
                    continue  # outer op INC033/INC035/INC036
                if _nonzero_source(weights, pair_names) \
                        is not None:
                    continue  # outer nonzero is INC037
                if _bin_source(weights, pair_names) \
                        is not None:
                    continue  # outer bin index is INC038
                if _count_source(weights, pair_names) \
                        is not None:
                    continue  # outer count is INC039
                if _conv_source(weights, pair_names) \
                        is not None:
                    continue  # outer convolution is INC040
                if _interp_source(weights, pair_names) \
                        is not None:
                    continue  # outer interpolation is INC041
                if _fft_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT magnitude is INC042
                if _dct_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCT magnitude is INC043
                if _dst_source(weights, pair_names) \
                        is not None:
                    continue  # outer DST magnitude is INC044
                if _hfft_source(weights, pair_names) \
                        is not None:
                    continue  # outer HFFT magnitude is INC045
                if _dctn_source(weights, pair_names) \
                        is not None:
                    continue  # outer DCTN/DSTN magnitude is INC046
                if _fft2_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFT2/RFFT2 magnitude is INC047
                if _fftn_source(weights, pair_names) \
                        is not None:
                    continue  # outer FFTN/RFFTN magnitude is INC048
                if _hilbert_source(weights, pair_names) is not None or _psd_source(weights, pair_names) is not None or _csd_source(weights, pair_names) is not None or _spec_source(weights, pair_names) is not None or _detrend_source(weights, pair_names) is not None or _filter_source(weights, pair_names) is not None or _resample_source(weights, pair_names) is not None:
                    continue  # outer Hilbert/PSD/CSD/spectrogram is INC049-INC052
                hits = []
                direct = _decimate_value_line(
                    weights, pair_names, "weights")
                if direct is not None:
                    hits.append(direct)
                if weights is not None:
                    hits += [tainted[name] for name in
                             _value_referenced_names(weights)
                             if name in tainted]
                if hits:
                    lines.append(min(hits))
                continue
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            names = [t.id for t in targets
                     if isinstance(t, ast.Name)]
            value = node.value
            has_zip = any(isinstance(sub, ast.Call)
                          and _call_name(sub) == "zip"
                          for sub in ast.walk(value))
            if has_zip:
                pair_names.update(names)
            referenced = _value_referenced_names(value)
            is_permuted = _argsort_source(value, pair_names) \
                is not None or _argpartition_source(
                    value, pair_names) is not None \
                or _partition_source(value, pair_names) \
                is not None or _nonzero_source(
                    value, pair_names) is not None \
                or _bin_source(value, pair_names) is not None \
                or _count_source(value, pair_names) is not None \
                or _conv_source(value, pair_names) is not None \
                or _interp_source(value, pair_names) is not None \
                or _fft_source(value, pair_names) is not None \
                or _fftn_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                or _hfft_source(value, pair_names) is not None \
                or _dst_source(value, pair_names) is not None \
                or _dct_source(value, pair_names) is not None
            is_decimate = _decimate_source(value, pair_names) \
                is not None
            if (isinstance(value, ast.Call)
                    and _call_name(value) in (
                        "argsort", "argpartition",
                        "partition", "nonzero",
                        "flatnonzero", "argwhere",
                        "searchsorted", "digitize",
                        "bucketize", "bincount",
                        "histogram", "histc")
                    or _conv_source(value, pair_names)
                    is not None
                    or _interp_source(value, pair_names)
                    is not None
                    or _fft_source(value, pair_names) is not None \
                    or _fftn_source(value, pair_names) is not None or _detrend_source(value, pair_names) is not None or _psd_source(value, pair_names) is not None or _csd_source(value, pair_names) is not None or _spec_source(value, pair_names) is not None or _filter_source(value, pair_names) is not None or _decimate_source(value, pair_names) is not None or _resample_source(value, pair_names) is not None or _fft2_source(value, pair_names) is not None or _dctn_source(value, pair_names) is not None \
                    or _hfft_source(value, pair_names) is not None \
                    or _dst_source(value, pair_names) is not None \
                    or _dct_source(value, pair_names) is not None) \
                    and not any(_is_weight_name(name)
                                for name in names):
                # An outer index/count/convolution/
                # interpolation/transform op on an
                # decimated vector
                # vector into a neutral variable
                # carries that op's taint, not this
                # rule's; transforming into a neutral
                # variable is this rule's own taint
                # (is_decimate below). Reassigning the
                # weight vector itself keeps the
                # earlier taint, as with every other
                # transform in the chain.
                if not is_decimate:
                    referenced = set()
            if isinstance(value, ast.Call) \
                    and _call_name(value) in (
                        "irfft", "ifft", "ihfft", "idct", "idst",
                        "idctn", "idstn", "ifft2", "irfft2", "ifftn", "irfftn",
                        "sum", "len", "min", "max",
                        "argmax", "argmin", "mean",
                        "median", "std", "var",
                        "average", "norm"):
                # The inverse transform returns to
                # the miner domain and a reduction
                # is one analysis value: neither
                # carries the analytic-signal taint.
                referenced = set()
            if isinstance(value, ast.Subscript) \
                    and _literal_int(value.slice) is not None \
                    and not ((_literal_int(value.slice) in (1, -1)
                             and (_psd_call_source(
                                 value.value, pair_names)
                             is not None or _csd_call_source(
                                 value.value, pair_names)
                             is not None))
                             or (_literal_int(value.slice) in (2, -1)
                             and _spec_call_source(
                                 value.value, pair_names)
                             is not None)):
                # One extracted entry is a scalar, not
                # the decimated vector.
                referenced = set()
            for name in names:
                line = _decimate_value_line(value, pair_names, name)
                if is_decimate and _value_referenced_names(
                        _decimate_source(value, pair_names)
                ) & permuted_names:
                    # A decimate of an argsort/
                    # argpartition/partition/nonzero/
                    # bin/count/convolution/
                    # interpolation/transform result held in
                    # a neutral variable is still the
                    # outer analytic-signal op.
                    line = value.lineno
                carried = []
                if not has_zip:
                    carried = [tainted[ref] for ref in referenced
                               if ref in tainted]
                if isinstance(node, ast.AugAssign) \
                        and name in tainted:
                    carried.append(tainted[name])
                hits = carried + ([line] if line is not None
                                  else [])
                if hits:
                    tainted[name] = min(hits)
                elif not isinstance(node, ast.AugAssign):
                    tainted.pop(name, None)
                if is_permuted:
                    permuted_names.add(name)
                elif not isinstance(node, ast.AugAssign):
                    permuted_names.discard(name)
        return lines

    lines = []
    module_state = ({}, set(), set())
    module_id = id(tree)
    for scope_id, scope_events in events.items():
        if scope_id == module_id:
            lines += run_scope(scope_events, *module_state)
    for scope_id, scope_events in events.items():
        if scope_id != module_id:
            tainted, pair_names, permuted_names = module_state
            lines += run_scope(scope_events, dict(tainted),
                               set(pair_names),
                               set(permuted_names))
    return lines

def _assignments_from(nodes):
    result = {}
    for node in nodes:
        targets, value = [], None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) \
                and node.value is not None:
            targets, value = [node.target], node.value
        for target in targets:
            if isinstance(target, ast.Name):
                result.setdefault(target.id, []).append(value)
    return result


def check(ctx):
    findings = []
    files = _validator_files(ctx)
    text = "\n".join(f.code_text for f in files)
    anchor = files[0].rel_path if files else "."
    if not re.search(r"set_weights|setWeights", text):
        findings.append(Finding(CAT, "INC001", "high", anchor, 0,
            "No set_weights pattern found in validator code; a validator that never writes weights cannot reward miners.",
            "Call subtensor.set_weights(...) with scores measured from miner responses."))
    for f, line in _code_search(files, r"weights\s*=\s*\[[\d\.,\s]+\]"):
        findings.append(Finding(CAT, "INC002", "high", f.rel_path, line,
            "Weights look hardcoded as a numeric literal list instead of computed from miner scores.",
            "Compute weights from measured miner scores each epoch."))
    # A cumulative sum is not normalization: the sum( in
    # np.cumsum( must not satisfy this pattern.
    if re.search(r"set_weights|setWeights", text) and not re.search(r"normalize|/\s*total|(?<![A-Za-z_])sum\s*\(", text):
        findings.append(Finding(CAT, "INC003", "medium", anchor, 0,
            "No weight normalization pattern found near weight setting; unnormalized weights skew emissions.",
            "Normalize weights so they sum to 1 before calling set_weights."))
    query_calls = list(_code_search(files, r"\.(query|forward)\s*\(|dendrite"))
    if query_calls and not re.search(r"timeout", text):
        f, line = query_calls[0]
        findings.append(Finding(CAT, "INC004", "medium", f.rel_path, line,
            "Miner queries found but no timeout pattern; one slow miner can stall the validator loop.",
            "Set an explicit timeout on miner queries."))
    if not re.search(r"try\s*:", text) or not re.search(r"except", text):
        findings.append(Finding(CAT, "INC005", "medium", anchor, 0,
            "No try/except pattern found in validator code; a single bad response can crash the loop.",
            "Wrap the validator loop in try/except with a backoff sleep."))
    if not re.search(r"(logging|logger|bt\.logging)", text):
        findings.append(Finding(CAT, "INC006", "low", anchor, 0,
            "No score/weight logging pattern found in validator code.",
            "Log per-UID scores and weights for auditability."))
    # INC007: an active validator (queries miners and/or sets weights)
    # with no metagraph sync/refresh pattern anywhere in the repo keeps
    # scoring the UID set from process start: deregistered miners keep
    # receiving weight and newly registered miners are never seen until
    # a restart. Searched repo-wide (not just validator files) because
    # the sync often lives in a base-neuron module; refetching a fresh
    # metagraph (subtensor.metagraph(...)) counts as a refresh. Only
    # fires when the validator actually queries or sets weights, so a
    # stub validator is not flagged on absence alone.
    active = bool(query_calls) or bool(re.search(r"set_weights|setWeights", text))
    repo_text = "\n".join(f.code_text for f in ctx.py_files if not f.is_test)
    sync_found = re.search(
        r"metagraph\s*\.\s*sync\s*\(|sync_metagraph|resync|\.metagraph\s*\(",
        repo_text,
    )
    if active and not sync_found:
        f, line = query_calls[0] if query_calls else (files[0], 0)
        findings.append(Finding(CAT, "INC007", "medium", f.rel_path, line,
            "Validator queries miners or sets weights but no metagraph sync/refresh pattern was found in the repo; a stale metagraph scores deregistered UIDs and never sees newly registered miners.",
            "Sync the metagraph each epoch (metagraph.sync(subtensor=...) or refetch subtensor.metagraph(netuid=...)) before querying and scoring."))
    # INC008: miner UIDs hardcoded as an int-literal list/tuple/set in a
    # query/forward call (uids=[0, 1, 2]). UIDs are recycled when a
    # miner deregisters, so a literal list keeps querying dead UIDs or
    # whoever re-registers into them, and newly registered miners are
    # never queried or scored. AST-based and narrow on purpose: only a
    # uids=/uid= keyword whose value is a literal collection of ints on
    # a .query()/.forward() call fires -- uids=uids, uids=metagraph.uids,
    # comprehensions, and uids=[...] on non-query calls (set_weights,
    # helpers) are not flagged, and comments/docstrings cannot fire it.
    for f in files:
        if f.is_test or f.tree is None:
            continue
        for node in ast.walk(f.tree):
            if not isinstance(node, ast.Call):
                continue
            if getattr(node.func, "attr", "") not in ("query", "forward"):
                continue
            for kw in node.keywords:
                if kw.arg not in ("uids", "uid"):
                    continue
                value = kw.value
                if isinstance(value, (ast.List, ast.Tuple, ast.Set)) and value.elts and all(
                    isinstance(elt, ast.Constant)
                    and isinstance(elt.value, int)
                    and not isinstance(elt.value, bool)
                    for elt in value.elts
                ):
                    findings.append(Finding(CAT, "INC008", "medium", f.rel_path, node.lineno,
                        "Miner UIDs are hardcoded as a numeric literal in a query call; UIDs are recycled on deregistration, so this queries dead or wrong miners and never sees newly registered ones.",
                        "Derive queried UIDs from the synced metagraph each epoch (e.g. serving axons in metagraph.uids), not a literal list."))
    # INC009: a validator that queries miners but never checks the
    # response status (response.dendrite.status_code / is_success)
    # scores failed, timed-out, or unserved-axon responses as if they
    # were valid answers -- a dead miner can keep a default/stale score
    # and a live one can be punished for a transport failure. Distinct
    # from INC004 (query timeout), INC007 (metagraph sync), and INC008
    # (hardcoded UIDs). Narrow anti-false-positive: only fires when an
    # actual .query()/.forward() call exists in validator code, so a
    # stub validator is not flagged on absence alone; the status check
    # is searched repo-wide (non-test) because scoring helpers often
    # live outside the validator file.
    actual_query_calls = list(_code_search(files, r"\.(query|forward)\s*\("))
    status_checked = re.search(
        r"status_code|is_success|dendrite\s*\.\s*status", repo_text)
    if actual_query_calls and not status_checked:
        f, line = actual_query_calls[0]
        findings.append(Finding(CAT, "INC009", "medium", f.rel_path, line,
            "Validator queries miners but no response status check pattern was found in the repo; failed or timed-out responses may be scored as if they were valid answers.",
            "Check each response before scoring (e.g. response.dendrite.status_code == 200 or response.is_success) and score failed responses explicitly, usually 0."))
    # INC010: a validator that queries miners without filtering to
    # serving axons (metagraph.axons[uid].is_serving) spends its query
    # timeout on UIDs whose axon is not serving at all -- registered
    # but offline, or a validator UID -- and then scores that
    # non-response like a bad answer, while the epoch's real queries
    # wait behind dead endpoints. Distinct from INC007 (metagraph
    # sync), INC008 (hardcoded UIDs), and INC009 (response status):
    # this is about which UIDs enter the query set at all. Narrow
    # anti-false-positive: only fires when an actual
    # .query()/.forward() call exists in validator code, so a stub
    # validator is not flagged on absence alone; the is_serving check
    # is searched repo-wide (non-test) because UID selection helpers
    # often live outside the validator file.
    serving_filtered = re.search(r"is_serving", repo_text)
    if actual_query_calls and not serving_filtered:
        f, line = actual_query_calls[0]
        findings.append(Finding(CAT, "INC010", "medium", f.rel_path, line,
            "Validator queries miners but no is_serving filter pattern was found in the repo; non-serving axons burn the query timeout and are scored like bad answers.",
            "Filter queried UIDs to serving axons each epoch (e.g. [uid for uid in metagraph.uids if metagraph.axons[uid].is_serving]) before querying."))
    # INC011: a validator that queries miners without excluding
    # validator-permit UIDs spends queries on fellow validators and
    # can score them as if they were miners, diluting the weight
    # meant for actual miner work. Distinct from INC010 (serving
    # axons): a validator axon can be serving yet is not a miner.
    # Narrow anti-false-positive: only fires when an actual
    # .query()/.forward() call exists in validator code; the
    # validator_permit check is searched repo-wide (non-test)
    # because UID selection helpers often live outside the
    # validator file.
    permit_excluded = re.search(r"validator_permit", repo_text)
    if actual_query_calls and not permit_excluded:
        f, line = actual_query_calls[0]
        findings.append(Finding(CAT, "INC011", "medium", f.rel_path, line,
            "Validator queries miners but no validator_permit exclusion pattern was found in the repo; fellow validators may be queried and scored as if they were miners.",
            "Exclude validator-permit UIDs from the query set each epoch (e.g. [uid for uid in metagraph.uids if not metagraph.validator_permit[uid]]) before querying."))
    # INC012: a set_weights call whose result is discarded (bare
    # statement, including a bare await) fails silently: the validator
    # believes this epoch's weights reached the chain while the old
    # weights stay in force and newly scored miners earn nothing, with
    # no signal to the operator. Distinct from INC001 (no set_weights
    # pattern at all): here the call exists but its outcome is never
    # captured, checked, returned, or logged. AST-based and narrow:
    # only an Expr statement whose value is exactly a set_weights call
    # fires -- assignment, return, condition, boolean expression, or
    # passing the result to print/logger all count as observed, and
    # comments/string literals cannot fire it. A generic log line
    # after a bare call does not suppress it, because without the
    # result that log cannot prove success. Scanned repo-wide over
    # non-test Python files (the call may live in a helper module),
    # excluding examples/mock paths; one finding per file at the
    # first bare call, so many call sites do not inflate the count.
    for f in ctx.py_files:
        if f.is_test or f.tree is None:
            continue
        parts = [p.lower() for p in f.rel_path.replace("\\", "/").split("/")]
        if any(p in ("examples", "example", "mock", "mocks") for p in parts) \
                or "mock" in parts[-1]:
            continue
        bare_lines = []
        for node in ast.walk(f.tree):
            if not isinstance(node, ast.Expr):
                continue
            value = node.value
            if isinstance(value, ast.Await):
                value = value.value
            if not isinstance(value, ast.Call):
                continue
            func = value.func
            name = func.attr if isinstance(func, ast.Attribute) else \
                func.id if isinstance(func, ast.Name) else ""
            if name != "set_weights":
                continue
            bare_lines.append(value.lineno)
        if bare_lines:
            findings.append(Finding(CAT, "INC012", "medium", f.rel_path, min(bare_lines),
                "set_weights result is discarded (bare call); a failed weight submission is silent, so the previous weights stay in force and newly scored miners earn nothing this epoch.",
                "Capture and check the result (e.g. success = subtensor.set_weights(...); if not success: log/retry) instead of discarding it."))
    # INC013: dynamic weights sent to set_weights with no finite-value
    # guard anywhere in the repo. One NaN/inf score (division by a zero
    # total, an empty-response average, a diverged reward model)
    # poisons the whole vector: normalization spreads NaN to every
    # entry and the submission is rejected or meaningless, so the
    # epoch records no new weights. Distinct from INC003
    # (normalization does not remove NaN) and INC012 (whether the
    # call result is checked, not whether the values are sendable).
    # AST-based: only an actual isfinite/isnan/isinf/nan_to_num call
    # counts as a guard -- comments and string literals do not -- and
    # the guard is searched repo-wide over non-test files because it
    # often lives in a scoring helper outside the validator file.
    # Files whose set_weights calls all pass a finite numeric literal
    # list/tuple are not flagged (no NaN path; hardcoding is INC002).
    # One finding per candidate file at its first set_weights call.
    guard_found = False
    candidates = []
    # INC014 shares this scan: dynamic weights sent to set_weights
    # with no non-negative guard anywhere in the repo. Scores may
    # legitimately be negative (reward minus penalty, similarity
    # centred on zero), but on-chain weights are a non-negative
    # distribution: a negative entry is rejected, silently truncated
    # by conversion, or skews normalization so positive entries sum
    # to more than 1. Distinct from INC003 (normalizing a vector
    # with negative entries keeps them negative) and INC013
    # (nan_to_num replaces NaN/inf, it does not floor negatives; a
    # weight of -0.2 passes the finite guard perfectly). Same
    # AST/repo-wide/one-per-file shape as INC013; files whose
    # set_weights calls all pass a non-negative numeric literal
    # list/tuple are not flagged (no negative path; hardcoding is
    # INC002). The all-scores-<=0 total-zero case after flooring is
    # a known limitation, not a second finding here.
    nonnegative_guard_found = False
    nonnegative_candidates = []
    # INC015 shares this scan: dynamic weights sent to set_weights
    # with no all-zero/zero-sum guard anywhere in the repo. The
    # all-miners-failed epoch is routine, and INC014's flooring
    # turns all-scores-<=0 into a clean all-zero vector: finite
    # (passes INC013) and non-negative (passes INC014), but its
    # total is zero, so normalization divides by zero (NaN, no
    # exception on tensors) or set_weights all-zero is rejected /
    # silently keeps the previous epoch's weights. Distinct from
    # INC003 (an all-zero vector cannot be normalized to sum 1).
    # An epsilon denominator does not count as a guard. Same
    # AST/repo-wide/one-per-file shape as INC013/INC014; files whose
    # set_weights calls all pass a literal list/tuple with at least
    # one positive entry are not flagged (total guaranteed
    # positive; hardcoding is INC002), while a literal all-zero
    # list stays a candidate -- that is a certain bug.
    zero_total_guard_found = False
    zero_total_candidates = []
    # INC016 shares this scan: weights sent to set_weights with no
    # UID/weight length-equality guard anywhere in the repo. UID
    # filtering (INC010/INC011), miners joining/leaving between
    # metagraph sync (INC007) and submission, or scores computed
    # only for responders while uids holds the whole metagraph all
    # make the lengths diverge: set_weights is rejected every
    # epoch, or pairs shift so the wrong miners receive weight.
    # INC013-INC015 guard weight values; a perfect vector is still
    # wrong at the wrong length. Same AST/repo-wide/one-per-file
    # shape; files whose set_weights calls all pass literal
    # uids/weights lists of equal length are not flagged (pairing
    # guaranteed; hardcoding is INC002/INC008), while literal
    # lists of different lengths stay candidates -- a certain bug.
    length_guard_found = False
    length_candidates = []
    # INC017 shares this scan: weights sent to set_weights with no
    # duplicate-UID guard anywhere in the repo. UID lists built
    # from more than one source (answered + retry batches, an old
    # list extended after metagraph sync) routinely repeat a UID:
    # that miner double-counts its weight while another gets none,
    # or set_weights is rejected every epoch. INC013-INC015 guard
    # weight values and INC016 pair length; a same-length, perfect
    # vector is still wrong when one UID appears twice. Same
    # AST/repo-wide/one-per-file shape; files whose set_weights
    # calls all pass a literal UID list/tuple/set with no repeated
    # element are not flagged (uniqueness guaranteed; hardcoding
    # is INC008), while a literal with a repeated element stays a
    # candidate -- a certain bug.
    uniqueness_guard_found = False
    uniqueness_candidates = []
    # INC018 shares this scan: weights sent to set_weights with no
    # UID range guard anywhere in the repo. A UID list can pass
    # every earlier guard -- unique, length-matched, weights
    # finite/non-negative/positive-total -- yet hold a negative
    # UID or one >= metagraph.n (saved from an earlier epoch
    # after deregistration shrank the subnet, read from config,
    # or computed): set_weights is rejected every epoch, scores
    # indexing raises, or a negative UID silently weights the
    # wrong neuron via from-the-end indexing. INC007 syncs the
    # metagraph but does not recheck an already-built UID list
    # against its size. Same AST/repo-wide/one-per-file shape;
    # files whose set_weights calls all pass a literal UID
    # list/tuple/set of non-negative ints are not flagged (subnet
    # size is not statically known; hardcoding is INC008), while
    # a literal containing a negative int stays a candidate --
    # a certain bug. Clamping UIDs is not a guard.
    range_guard_found = False
    range_candidates = []
    # INC019 shares this scan, but with a deliberately narrower
    # trigger than INC013-INC018: it fires only when the UID list
    # provably comes from a float-risk source (topk .values,
    # score-named .tolist(), float literals, true division, float
    # dtype construction, read_csv) and no integer conversion or
    # type validation exists anywhere in the repo. A float UID
    # list passes every earlier guard -- integral floats are
    # unique, in range, and length-matched -- yet set_weights
    # encoding rejects it every epoch, or a non-integral UID is
    # silently truncated to the wrong neuron. Unknown-origin UIDs
    # (answered_uids, metagraph.uids, .indices) are not flagged:
    # a legitimate int list often has no int() at all, and
    # flagging it would be a false-positive flood. round() does
    # not suppress (round over a float stays float). One finding
    # per candidate file at its first float-risk set_weights call.
    int_uid_guard_found = False
    int_uid_candidates = []
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        set_weights_calls = []
        for node in ast.walk(f.tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name in _FINITE_GUARDS:
                guard_found = True
            elif name == "set_weights":
                set_weights_calls.append(node)
            if _is_nonnegative_guard(node):
                nonnegative_guard_found = True
        if set_weights_calls and not all(
                _is_finite_literal_weights(_weights_arg(call))
                for call in set_weights_calls):
            candidates.append(
                (f, min(call.lineno for call in set_weights_calls)))
        if set_weights_calls and not all(
                _is_nonnegative_literal_weights(_weights_arg(call))
                for call in set_weights_calls):
            nonnegative_candidates.append(
                (f, min(call.lineno for call in set_weights_calls)))
        if _has_zero_total_guard(f.tree):
            zero_total_guard_found = True
        if set_weights_calls and not all(
                _is_positive_literal_weights(_weights_arg(call))
                for call in set_weights_calls):
            zero_total_candidates.append(
                (f, min(call.lineno for call in set_weights_calls)))
        if _has_length_guard(f.tree):
            length_guard_found = True
        if set_weights_calls and not all(
                _is_length_matched_literal(call)
                for call in set_weights_calls):
            length_candidates.append(
                (f, min(call.lineno for call in set_weights_calls)))
        if _has_uniqueness_guard(f.tree):
            uniqueness_guard_found = True
        if set_weights_calls and not all(
                _is_unique_literal_uids(_uids_arg(call))
                for call in set_weights_calls):
            uniqueness_candidates.append(
                (f, min(call.lineno for call in set_weights_calls)))
        if _has_range_guard(f.tree):
            range_guard_found = True
        if set_weights_calls and not all(
                _is_nonnegative_literal_uids(_uids_arg(call))
                for call in set_weights_calls):
            range_candidates.append(
                (f, min(call.lineno for call in set_weights_calls)))
        if _has_int_uid_guard(f.tree):
            int_uid_guard_found = True
        if set_weights_calls:
            assignments = _assignments(f.tree)
            risky_lines = [
                call.lineno for call in set_weights_calls
                if _is_float_risk_expr(_uids_arg(call), assignments)]
            if risky_lines:
                int_uid_candidates.append((f, min(risky_lines)))
    if not guard_found:
        for f, line in candidates:
            findings.append(Finding(CAT, "INC013", "medium", f.rel_path, line,
                "No finite-value guard (isfinite/isnan/nan_to_num) was found before set_weights; one NaN or inf score can poison the whole weight vector and the epoch records no new weights.",
                "Clean weights before normalizing and set_weights (e.g. weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0), or the numpy/math equivalent) and log when values are replaced."))
    if not nonnegative_guard_found:
        for f, line in nonnegative_candidates:
            findings.append(Finding(CAT, "INC014", "medium", f.rel_path, line,
                "No non-negative guard (clamp(min=0)/relu/clip) was found before set_weights; a negative score can be rejected, silently truncated, or skew normalization so positive weights sum to more than 1.",
                "Floor weights at zero before normalizing and set_weights (e.g. weights = torch.clamp(weights, min=0.0), or the numpy/math equivalent), log when entries are floored, and check the all-scores-<=0 total-zero case so normalization does not divide by zero."))
    if not zero_total_guard_found:
        for f, line in zero_total_candidates:
            findings.append(Finding(CAT, "INC015", "medium", f.rel_path, line,
                "No all-zero/zero-sum guard (weights.sum() > 0 check) was found before set_weights; an epsilon in the denominator does not count, so an all-miners-failed epoch can send an all-zero vector and silently keep the previous weights.",
                "Check the total before normalizing (e.g. if weights.sum() <= 0: log it, then fall back explicitly -- uniform weights over active UIDs or skip the epoch with a log line -- per subnet policy); do not send all-zero silently."))
    if not length_guard_found:
        for f, line in length_candidates:
            findings.append(Finding(CAT, "INC016", "medium", f.rel_path, line,
                "No len(uids) == len(weights) guard was found before set_weights; a length mismatch is rejected or misaligns weights to the wrong UIDs.",
                "Assert len(uids) == len(weights) (or check, log, and skip the epoch) right before normalizing/set_weights, and build weights from the same final UID list after all filters."))
    if not uniqueness_guard_found:
        for f, line in uniqueness_candidates:
            findings.append(Finding(CAT, "INC017", "medium", f.rel_path, line,
                "No duplicate-UID guard (len(set(uids)) == len(uids)) was found before set_weights; a repeated UID double-counts its weight or gets the call rejected.",
                "Assert len(set(uids)) == len(uids) (or check, log, and skip the epoch, or dedup explicitly with list(dict.fromkeys(uids))) right before normalizing/set_weights, and build the final UID list from one source after all filters and merges."))
    if not range_guard_found:
        for f, line in range_candidates:
            findings.append(Finding(CAT, "INC018", "medium", f.rel_path, line,
                "No UID range guard (0 <= uid < metagraph.n) was found before set_weights; an out-of-range UID gets the call rejected or silently weights the wrong neuron.",
                "Assert all(0 <= u < metagraph.n for u in uids) (or filter and log dropped UIDs, or skip the epoch) after the last metagraph sync and before indexing scores/set_weights; do not clamp UIDs into range."))
    if not int_uid_guard_found:
        for f, line in int_uid_candidates:
            findings.append(Finding(CAT, "INC019", "medium", f.rel_path, line,
                "UIDs derived from a float-risk source reach set_weights with no integer conversion or type validation; a float UID gets the call rejected or silently truncated to the wrong neuron.",
                "Validate then convert before set_weights (e.g. assert all(float(u).is_integer() for u in uids) then uids = [int(u) for u in uids], excluding bool; or .astype(int)/.long() for arrays/tensors), or fix the source to use .indices instead of .values."))
    # INC020: set_weights targets a literal netuid that provably
    # differs from the metagraph/config netuid scored in the same
    # scope -- the classic forked-template leftover, where
    # config.netuid was changed but a literal stayed in the
    # set_weights call. Every earlier guard can pass (UIDs and
    # weights are valid for the scored subnet) while the call is
    # rejected every epoch on the wrong subnet, or overwrites
    # another subnet's weights. Distinct from CFG001 (a netuid
    # literal assignment with no config path; here config exists
    # and the target disagrees with it) and INC007 (syncing a
    # metagraph, not which subnet it belongs to). Narrow trigger:
    # only a proven mismatch in one scope fires; dynamic netuids
    # (env/parameter/multi-subnet loop) and an explicit equality
    # assert do not. One finding per file at the first mismatch.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        mismatch_lines = _inc020_mismatch_lines(f.tree)
        if mismatch_lines:
            findings.append(Finding(CAT, "INC020", "medium", f.rel_path, min(mismatch_lines),
                "set_weights targets a different netuid than the metagraph/config scored in the same scope; weights are rejected on the wrong subnet or overwrite another subnet's weights.",
                "Use one netuid source for both the metagraph and set_weights (e.g. store self.netuid = config.netuid once, then set_weights(netuid=self.netuid, ...)), or add an explicit assert that config.netuid equals the literal if it is intentional."))
    # INC021: set_weights called per-UID inside a loop over
    # UIDs/miners/scores with a one-element uids=[uid] argument.
    # Each call is a full weight submission for the subnet, not an
    # additive per-miner update, and the chain rate-limits weight
    # submissions (WeightsSetRateLimit, default 100 blocks), so
    # repeated calls in one epoch are rejected as too fast or
    # replace the previous submission: only one miner's weight
    # survives. Every value guard INC012-INC020 can pass for the
    # one-element lists. Narrow trigger: only the proven
    # per-element pattern fires; epoch/retry/multi-subnet/chunking
    # loops and full-vector calls never do. One finding per file
    # at the first per-UID call.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        per_uid_lines = _inc021_per_uid_lines(f.tree)
        if per_uid_lines:
            findings.append(Finding(CAT, "INC021", "medium", f.rel_path, min(per_uid_lines),
                "set_weights is called per-UID inside a loop (uids=[uid]); each call is a full weight submission, not an additive per-miner update, and repeated calls hit the set-weights rate limit, so only one miner's weight survives.",
                "Accumulate all uids/weights during the scoring loop, normalize once, and call set_weights(uids=all_uids, weights=all_weights) once outside the loop."))
    # INC022: the weight/score vector is sorted on its own
    # (sorted(weights), np.sort(scores), weights.sort()) and the
    # sorted values reach set_weights while the UID list keeps
    # its original order, so each weight lands on the wrong
    # miner. Every value guard INC013-INC019 still passes: the
    # multiset of weights is unchanged, only the pairing is
    # permuted. Distinct from INC016 (length) and INC021 (call
    # granularity). Narrow flow-based trigger: the sorted value
    # must reach set_weights in the same scope; sorting
    # zip(uids, weights) pairs, applying one argsort permutation
    # to both sides, reordering UIDs by that argsort, and
    # sorting only for logging are not flagged. One finding per
    # file at the first offending sort.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        sorted_lines = _inc022_sorted_weight_lines(f.tree)
        if sorted_lines:
            findings.append(Finding(CAT, "INC022", "medium", f.rel_path, min(sorted_lines),
                "Weights/scores are sorted separately from the UID list before set_weights; sorting permutes the values while UIDs keep their order, so weights land on the wrong miners.",
                "Sort uid/weight pairs together (pairs = sorted(zip(uids, weights), key=lambda p: p[1], reverse=True), then unzip), or apply one argsort permutation to both uids and weights; never sort the weight vector alone."))
        # INC023: the weight/score vector is shuffled or reversed
    # on its own (random.shuffle(weights), weights.reverse(),
    # weights[::-1], np.random.permutation(scores)) and the
    # permuted values reach set_weights while the UID list
    # keeps its original order, so weights land on the wrong
    # miners. Distinct from INC022 (sorting by value; a
    # descending sorted vector stays INC022 only). Narrow
    # flow-based trigger: the permuted value must reach
    # set_weights in the same scope; permuting zip(uids,
    # weights) pairs, reversing both sides deterministically,
    # and permuting only for logging are not flagged, while
    # shuffling both sides separately still is. One finding
    # per file at the first offending permutation.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        permuted_lines = _inc023_permuted_weight_lines(f.tree)
        if permuted_lines:
            findings.append(Finding(CAT, "INC023", "medium", f.rel_path, min(permuted_lines),
                "Weights/scores are shuffled or reversed separately from the UID list before set_weights; the permutation moves values while UIDs keep their order, so weights land on the wrong miners.",
                "Permute uid/weight pairs together (pairs = list(zip(uids, weights)); random.shuffle(pairs), then unzip), or apply one permutation index list to both uids and weights; never shuffle or reverse the weight vector alone."))
    # INC024: the weight/score vector is resized on its own
    # (weights[1:], weights + [0.0], del weights[0],
    # np.append(weights, 0.0)) and the resized values reach
    # set_weights while the UID list keeps its length, so the
    # submission is rejected for length mismatch or values
    # shift onto the wrong miners. Distinct from INC016 (no
    # length guard; a proven one-sided resize fires even with
    # a guard elsewhere) and INC022/INC023 (permutation with
    # no length change). Narrow flow-based trigger: the
    # resized value must reach set_weights in the same scope,
    # and the same resize applied to the submitted UID list
    # suppresses it; resizing zip pairs, truncating to a
    # computed length (weights[:len(uids)]), building weights
    # in a for loop, and resizing only for logging are not
    # flagged. One finding per file at the first resize.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        resized_lines = _inc024_resized_weight_lines(f.tree)
        if resized_lines:
            findings.append(Finding(CAT, "INC024", "medium", f.rel_path, min(resized_lines),
                "Weights/scores are sliced, padded, or deleted separately from the UID list before set_weights; resizing one side changes its length and shifts values against the unchanged UIDs, so the submission is rejected or weights land on the wrong miners.",
                "Apply the same resize to both sides (uids = uids[1:]; weights = weights[1:]), resize uid/weight pairs together before unzipping, or rebuild weights aligned to the final UID list; never slice, pad, or delete from the weight vector alone."))
    # INC025: the weight/score vector is filtered on its own
    # ([w for w in weights if w > 0], weights[mask],
    # torch.topk(scores, k).values, filter(...),
    # masked_select) and the filtered values reach set_weights
    # while the UID list keeps every miner, so the submission
    # is rejected for length mismatch or surviving weights
    # shift onto the wrong miners. Distinct from INC016 (no
    # length guard; a proven one-sided filter fires even with
    # a guard elsewhere), INC024 (resize by position, not by
    # value/mask/selection), and INC019 (topk .values sent as
    # UIDs). Narrow flow-based trigger: the filtered value must
    # reach set_weights in the same scope, and the same
    # selection applied to the submitted UID list (uids[mask],
    # UID extraction from the same filtered pairs, topk
    # .indices) suppresses it; filtering pairs and unzipping
    # both sides, normalization comprehensions with no if,
    # and filtering only for logging are not flagged. One
    # finding per file at the first filter.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        filtered_lines = _inc025_filtered_weight_lines(f.tree)
        if filtered_lines:
            findings.append(Finding(CAT, "INC025", "medium", f.rel_path, min(filtered_lines),
                "Weights/scores are filtered separately from the UID list before set_weights ([w for w in weights if w > 0], weights[mask], topk(...).values); dropping elements on one side changes its length and shifts surviving weights against the unchanged UIDs, so the submission is rejected or weights land on the wrong miners.",
                "Apply the same selection to both sides (pairs = [(u, w) for u, w in zip(uids, weights) if w > 0], then unzip; uids = uids[mask] with weights = weights[mask]; or uids = top.indices with weights = top.values); never filter the weight vector alone."))
    # INC026: the weight/score vector is deduplicated on its
    # own (list(set(weights)), np.unique(scores),
    # list(dict.fromkeys(weights))) and the deduplicated
    # values reach set_weights while the UID list keeps every
    # miner, so repeated values (equal scores, routine 0.0s)
    # vanish, set order scrambles the rest, and the submission
    # is rejected or weights land on the wrong miners.
    # Distinct from INC017 (deduplicating UIDs is the correct
    # guard; deduplicating weights is not), INC016 (no length
    # guard; a proven one-sided dedup fires even with a guard
    # elsewhere), and INC025 (filtering by value/mask, not by
    # duplication). Narrow flow-based trigger: the
    # deduplicated value must reach set_weights in the same
    # scope; deduplicating pairs and unzipping,
    # unique(return_index=True) indices applied to the UIDs,
    # and deduplicating only for logging/counting are not
    # flagged. One finding per file at the first dedup.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        deduped_lines = _inc026_deduped_weight_lines(f.tree)
        if deduped_lines:
            findings.append(Finding(CAT, "INC026", "medium", f.rel_path, min(deduped_lines),
                "Weights/scores are deduplicated separately from the UID list before set_weights (list(set(weights)), np.unique(scores), list(dict.fromkeys(weights))); dropping repeated values changes the length and set order scrambles the rest against the unchanged UIDs, so the submission is rejected or weights land on the wrong miners.",
                "Deduplicate uid/weight pairs together (pairs = list(dict.fromkeys(zip(uids, weights))), then unzip), or keep every miner's weight aligned to its UID (equal scores, including 0.0, are legitimate repeats); deduplicating UIDs is the INC017 guard, deduplicating weights is not."))
    # INC027: two or more weight/score vectors are
    # concatenated on their own (np.concatenate([scores_a,
    # scores_b]), torch.cat(...), [*weights_a, *weights_b],
    # list(weights_a) + list(weights_b), np.append(weights,
    # extra_weights), weights.extend(extra_weights)) and the
    # merged values reach set_weights while the UID list
    # still covers only one cohort, so the submission is
    # rejected for length mismatch or the extra cohort's
    # weights land on the first cohort's miners. Distinct
    # from INC024 (literal pad/slice by position; whole
    # named vectors are joined here), INC016 (no length
    # guard; a proven one-sided merge fires even with a
    # guard elsewhere), and INC025/INC026 (elements dropped,
    # not added). Narrow flow-based trigger: only provable
    # concatenation forms fire -- plain weights_a + weights_b
    # is elementwise addition for arrays and is not flagged
    # -- the merged value must reach set_weights in the same
    # scope, and a paired UID merge joining the same number
    # of segments suppresses it; merging pairs and
    # unzipping, recombining slices, and merging only for
    # logging are not flagged. One finding per file at the
    # first merge.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        merged_lines = _inc027_merged_weight_lines(f.tree)
        if merged_lines:
            findings.append(Finding(CAT, "INC027", "medium", f.rel_path, min(merged_lines),
                "Weights/scores from two or more vectors are concatenated separately from the UID list before set_weights (np.concatenate([scores_a, scores_b]), torch.cat(...), [*weights_a, *weights_b], weights.extend(extra_weights)); the merged vector covers more miners than the submitted UIDs, so the submission is rejected or the extra cohort's weights land on the wrong miners.",
                "Merge the UID lists the same way and in the same order (uids = np.concatenate([uids_a, uids_b]) with weights = np.concatenate([weights_a, weights_b])), or merge uid/weight pairs together and unzip; never concatenate weight vectors alone."))
    # INC028: the weight/score vector is repeated on its own
    # (np.tile(scores, 2), np.repeat(weights, 2),
    # scores.repeat(2), list(weights) * 2) and the repeated
    # values reach set_weights while the UID list still
    # covers each miner once, so the submission is rejected
    # for length mismatch or the repeated copies land on
    # the wrong miners. Distinct from INC027 (joining two
    # or more distinct vectors; one vector is duplicated
    # here), INC024 (literal pad/slice by position), INC016
    # (no length guard; a proven one-sided repeat fires
    # even with a guard elsewhere), and INC025/INC026
    # (elements dropped, not duplicated). Narrow flow-based
    # trigger: only provable repetition forms fire -- plain
    # weights * 2 is elementwise scaling for arrays and is
    # not flagged -- the repeated value must reach
    # set_weights in the same scope, and a paired UID repeat
    # of the same kind and factor suppresses it; repeating
    # pairs and unzipping, a factor of 1, and repeating
    # only for logging are not flagged. One finding per
    # file at the first repeat.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        repeated_lines = _inc028_repeated_weight_lines(f.tree)
        if repeated_lines:
            findings.append(Finding(CAT, "INC028", "medium", f.rel_path, min(repeated_lines),
                "Weights/scores are repeated separately from the UID list before set_weights (np.tile(scores, 2), np.repeat(weights, 2), scores.repeat(2), list(weights) * 2); repeating one side multiplies its length while the UIDs still cover each miner once, so the submission is rejected or the repeated copies land on the wrong miners.",
                "Repeat the UID list the same way with the same factor (uids = np.tile(uids, 2) with weights = np.tile(weights, 2)), repeat uid/weight pairs together and unzip, or submit each miner once; never repeat the weight vector alone (plain weights * 2 scaling is fine)."))
    # INC029: the weight/score vector is cyclically shifted
    # on its own (np.roll(scores, 1), torch.roll(weights, 1),
    # scores.roll(1)) and the rolled values reach
    # set_weights while the UID list is unshifted, so every
    # weight lands on the neighbouring miner even though
    # length and values are unchanged and all value guards
    # pass. Distinct from INC022 (sorting by value), INC023
    # (shuffle/reverse), INC028 (duplication changes the
    # length), and INC016 (no length guard; a proven
    # one-sided roll fires even with a guard elsewhere).
    # Narrow flow-based trigger: only provable roll forms
    # fire, the rolled value must reach set_weights in the
    # same scope, and a paired UID roll by the same shift
    # suppresses it; rolling pairs and unzipping, a shift
    # of 0 or len(source), and rolling only for logging are
    # not flagged. One finding per file at the first roll.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        rolled_lines = _inc029_rolled_weight_lines(f.tree)
        if rolled_lines:
            findings.append(Finding(CAT, "INC029", "medium", f.rel_path, min(rolled_lines),
                "Weights/scores are cyclically shifted separately from the UID list before set_weights (np.roll(scores, 1), torch.roll(weights, 1), scores.roll(1)); length and values are unchanged so every guard passes, but each weight lands on the neighbouring miner.",
                "Roll the UID list by the same shift (uids = np.roll(uids, 1) with weights = np.roll(weights, 1)), roll uid/weight pairs together and unzip, or submit the unshifted weights; never roll the weight vector alone."))
    # INC030: the weight/score vector is cumulatively
    # summed on its own (np.cumsum(scores),
    # torch.cumsum(weights, dim=0), scores.cumsum(0)) and
    # the running totals reach set_weights while the UID
    # list is plain, so each weight becomes its own plus
    # every earlier miner's score and later miners are
    # inflated monotonically even though the length is
    # unchanged and length guards pass. Distinct from
    # INC022 (sorting by value), INC029 (cyclic shift;
    # values unchanged there), and INC016 (no length guard;
    # a proven one-sided cumulative sum fires even with a
    # guard elsewhere). Narrow flow-based trigger: only
    # provable cumulative-sum forms on axis 0 (or no axis)
    # fire, the accumulated value must reach set_weights
    # in the same scope, and a paired UID cumulative sum
    # suppresses it; accumulating pairs and unzipping, a
    # non-zero axis, and accumulating only for logging/a
    # reduction are not flagged. One finding per file at
    # the first cumulative sum.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        cumsum_lines = _inc030_cumsum_weight_lines(f.tree)
        if cumsum_lines:
            findings.append(Finding(CAT, "INC030", "medium", f.rel_path, min(cumsum_lines),
                "Weights/scores are cumulatively summed separately from the UID list before set_weights (np.cumsum(scores), torch.cumsum(weights, dim=0), scores.cumsum(0)); the length is unchanged so length guards pass, but each weight becomes the running total of its own and every earlier miner's score, inflating later miners monotonically.",
                "Submit each miner's own measured score (normalize scores directly, e.g. weights = scores / scores.sum()); never send a cumulative sum as weights, and keep any cumulative total for logging only."))
    # INC031: the weight/score vector is cumulatively
    # multiplied on its own (np.cumprod(scores),
    # torch.cumprod(weights, dim=0), scores.cumprod(0)) and
    # the running products reach set_weights while the UID
    # list is plain, so each weight becomes the product of
    # its own and every earlier miner's score: one zero
    # score zeroes that miner and every later miner, and
    # fractional scores collapse later weights towards zero
    # (or explode above 1), even though the length is
    # unchanged and length guards pass. Distinct from
    # INC030 (cumulative sum; running totals there, running
    # products here -- a paired UID cumsum does not suppress
    # a weight cumprod), INC022 (sorting by value), and
    # INC016 (no length guard; a proven one-sided cumulative
    # product fires even with a guard elsewhere). Narrow
    # flow-based trigger: only provable cumulative-product
    # forms on axis 0 (or no axis) fire, the accumulated
    # value must reach set_weights in the same scope, and a
    # paired UID cumulative product suppresses it;
    # accumulating pairs and unzipping, a non-zero axis, and
    # accumulating only for logging/a reduction are not
    # flagged. One finding per file at the first cumprod.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        cumprod_lines = _inc031_cumprod_weight_lines(f.tree)
        if cumprod_lines:
            findings.append(Finding(CAT, "INC031", "medium", f.rel_path, min(cumprod_lines),
                "Weights/scores are cumulatively multiplied separately from the UID list before set_weights (np.cumprod(scores), torch.cumprod(weights, dim=0), scores.cumprod(0)); the length is unchanged so length guards pass, but each weight becomes the running product of its own and every earlier miner's score, so one zero score zeroes that miner and every later miner and fractional scores collapse later weights towards zero.",
                "Submit each miner's own measured score (normalize scores directly, e.g. weights = scores / scores.sum()); never send a cumulative product as weights, and keep any cumulative product for logging only."))
    # INC032: the weight/score vector is differenced on its
    # own (np.diff(scores), torch.diff(weights, dim=0),
    # scores.diff()) and the successive differences reach
    # set_weights while the UID list is plain, so the vector
    # shrinks by the diff order (unless prepend/append keep
    # the length) and each weight becomes the gap between
    # two neighbouring miners' scores -- the first miner
    # drops out, every later weight shifts onto the previous
    # miner, and a falling score makes a negative weight.
    # Distinct from INC030/INC031 (cumulative sum/product;
    # length unchanged there, running totals/products
    # instead of neighbour gaps -- a paired UID cumsum or
    # cumprod does not suppress a weight diff), INC024
    # (slicing/padding/deleting; values unchanged there),
    # and INC016 (no length guard; a proven one-sided diff
    # fires even with a guard elsewhere, and a
    # prepend/append diff keeps the length so guards pass).
    # Narrow flow-based trigger: only provable diff forms
    # of literal order >= 1 on axis 0/-1 (or no axis) fire,
    # the differenced value must reach set_weights in the
    # same scope, and a paired UID diff of the same order
    # and length handling suppresses it; differencing pairs
    # and unzipping, order 0, a non-vector axis, and
    # differencing only for logging/a reduction are not
    # flagged. One finding per file at the first diff.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        diff_lines = _inc032_diff_weight_lines(f.tree)
        if diff_lines:
            findings.append(Finding(CAT, "INC032", "medium", f.rel_path, min(diff_lines),
                "Weights/scores are differenced separately from the UID list before set_weights (np.diff(scores), torch.diff(weights, dim=0), scores.diff()); the vector shrinks by the diff order unless prepend/append keep the length, and each weight becomes the gap between two neighbouring miners' scores, shifting weights onto the previous miner and turning a falling score into a negative weight.",
                "Submit each miner's own measured score (normalize scores directly, e.g. weights = scores / scores.sum()); never send successive differences as weights, and keep any score-gap diff for logging only."))
    # INC033: the argsort permutation itself is sent as
    # weights (weights = np.argsort(scores), torch.argsort(
    # weights), scores.argsort()) and the indices reach
    # set_weights as values, so each weight is a position
    # in sorted order (a permutation of 0..n-1) instead of
    # a miner's score; length and value guards all pass.
    # Distinct from INC022 (sorting the values; the
    # multiset is the scores there, indices here) and
    # INC019/INC025 (indices/values confusion on the UID
    # side; here indices land in the weights argument).
    # Narrow flow-based trigger: only provable argsort
    # forms on axis 0/-1 (or no axis) fire, the indices
    # must reach set_weights as values in the same scope,
    # and applying the permutation to both sides (order =
    # np.argsort(-scores); uids = uids[order]; weights =
    # scores[order]), the double-argsort rank vector, a
    # non-vector axis, and argsorting only for logging/a
    # reduction are not flagged. One finding per file at
    # the first argsort.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        argsort_lines = _inc033_argsort_weight_lines(f.tree)
        if argsort_lines:
            findings.append(Finding(CAT, "INC033", "medium", f.rel_path, min(argsort_lines),
                "Weights/scores are replaced by their argsort permutation indices before set_weights (np.argsort(scores), torch.argsort(weights), scores.argsort()); the length is unchanged and the values are a permutation of 0..n-1 so guards pass, but each weight is a position in sorted order, not any miner's score.",
                "Apply the permutation to the values instead (order = np.argsort(-scores); uids = uids[order]; weights = scores[order]), or submit each miner's own measured score; never send argsort indices as weights."))
    # INC034: the gradient of the weight/score vector is
    # sent as weights (weights = np.gradient(scores),
    # numpy.gradient(weights, axis=0)) and the neighbour
    # slopes reach set_weights while the UID list is plain,
    # so each weight is the slope between neighbouring
    # miners' scores (central differences inside, one-sided
    # at the edges) instead of that miner's own score; the
    # length is unchanged, so length guards pass, a plateau
    # of equal top scores gets ~0, and a miner below both
    # neighbours goes negative. Distinct from INC032
    # (successive differences; the vector shrinks and shifts
    # there, the length is kept and each value mixes both
    # neighbours here -- a paired UID diff does not suppress
    # a weight gradient) and INC030/INC031 (running totals/
    # products). Narrow flow-based trigger: only provable
    # numpy gradient forms on axis 0/-1/None (or no axis)
    # fire -- torch.gradient returns a tuple and a
    # scores.gradient() method is not a vector op -- the
    # slopes must reach set_weights in the same scope, and
    # a paired UID gradient suppresses it; taking the gradient of
    # pairs and unzipping, a non-vector axis, and taking a
    # gradient only for logging/trend analysis are not
    # flagged. One finding per file at the first gradient.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        gradient_lines = _inc034_gradient_weight_lines(f.tree)
        if gradient_lines:
            findings.append(Finding(CAT, "INC034", "medium", f.rel_path, min(gradient_lines),
                "Weights/scores are replaced by their gradient before set_weights (np.gradient(scores), numpy.gradient(weights, axis=0)); the length is unchanged so length guards pass, but each weight is the slope between neighbouring miners' scores (central differences inside, one-sided at the edges), not that miner's own score, so a plateau of equal top scores gets ~0 and a miner below both neighbours goes negative.",
                "Submit each miner's own measured score (normalize scores directly, e.g. weights = scores / scores.sum()); never send a score gradient as weights, and keep any gradient for trend logging only."))
    # INC035: the argpartition permutation itself is sent
    # as weights (weights = np.argpartition(scores, 2),
    # scores.argpartition(2)) and the indices reach
    # set_weights as values, so each weight is an arbitrary
    # miner index from a partially ordered permutation of
    # 0..n-1 (only the order around kth is guaranteed)
    # instead of a miner's score; length and value guards
    # all pass. Distinct from INC033 (the full argsort
    # permutation; the partial order here is not even a
    # ranking) and INC024 (slicing the top-k tail
    # np.argpartition(scores, -k)[-k:] and sending that is
    # the resize rule; the whole permutation is this
    # rule). Narrow flow-based trigger: only provable
    # numpy argpartition forms with a kth on axis 0/-1/None
    # (or no axis) fire -- torch has no argpartition -- the
    # indices must reach set_weights as values in the same
    # scope, and selecting top-k then applying the indices
    # to both sides (idx = np.argpartition(scores, -k)[-k:];
    # uids = uids[idx]; weights = scores[idx]), a
    # non-vector axis, and argpartitioning only for
    # logging/a reduction are not flagged. One finding per
    # file at the first argpartition.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        argpartition_lines = _inc035_argpartition_weight_lines(f.tree)
        if argpartition_lines:
            findings.append(Finding(CAT, "INC035", "medium", f.rel_path, min(argpartition_lines),
                "Weights/scores are replaced by their argpartition permutation indices before set_weights (np.argpartition(scores, 2), scores.argpartition(2)); the length is unchanged and the values are a permutation of 0..n-1 so guards pass, but the order is only partial around kth, so each weight is an arbitrary miner index, not any miner's score.",
                "Use argpartition only to select indices, then apply them to the values (idx = np.argpartition(scores, -k)[-k:]; uids = uids[idx]; weights = scores[idx]), or submit each miner's own measured score; never send argpartition indices as weights."))
    # INC036: the partitioned values themselves are sent
    # as weights (weights = np.partition(scores, kth))
    # and the partially permuted scores reach set_weights
    # while the UID list is plain, so each weight is some
    # other miner's score; length and multiset are
    # unchanged, so every guard passes. Distinct from
    # INC022 (full sort; the partial order here is not
    # even sorted), INC035 (argpartition indices; the
    # values themselves here), and INC024 (slicing the
    # top-k values tail np.partition(scores, -k)[-k:]
    # and sending that is the resize rule; the whole
    # partitioned vector is this rule). Narrow flow-based
    # trigger: only provable numpy partition forms with a
    # kth on axis 0/-1/None (or no axis) fire -- torch
    # has no partition and scores.partition(kth) is
    # in-place returning None -- the values must reach
    # set_weights in the same scope, and reading a
    # threshold from the partition then selecting both
    # sides by mask, a non-vector axis, and partitioning
    # only for logging/a reduction are not flagged.
    # Partitioning the UID side does not suppress it.
    # One finding per file at the first partition.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        partition_lines = _inc036_partition_weight_lines(f.tree)
        if partition_lines:
            findings.append(Finding(CAT, "INC036", "medium", f.rel_path, min(partition_lines),
                "Weights/scores are replaced by their partially permuted partition values before set_weights (np.partition(scores, kth)); the length and multiset of scores are unchanged so guards pass, but the order is only partial around kth, so each weight is some other miner's score, not that miner's own measured score.",
                "Use partition only to read a threshold (thr = np.partition(scores, -k)[-k]) and then select both sides by mask (uids = uids[scores >= thr]; weights = scores[scores >= thr]), or submit each miner's own measured score; never send partitioned values as weights."))
    # INC037: qualifying-miner indices themselves are
    # sent as weights (weights = np.flatnonzero(scores
    # > 0), np.nonzero(scores)[0], np.argwhere(scores
    # > 0).flatten(), torch.nonzero(scores).flatten())
    # and reach set_weights as values, so each weight is
    # a miner position and the length is the qualifying
    # count, not the UID count. Distinct from
    # INC033/INC035 (permutation indices of every miner;
    # here only the qualifying subset) and INC025
    # (filtering values by mask; here the mask indices
    # are sent instead). Narrow flow-based trigger: only
    # provable numpy/torch nonzero forms fire, the
    # indices must reach set_weights as values in the
    # same scope, and selecting both sides with the
    # indices (idx = np.flatnonzero(scores > 0); uids =
    # uids[idx]; weights = scores[idx]), indexing only
    # for logging/a reduction, and indexing the UID list
    # itself are not flagged. One finding per file at
    # the first nonzero.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        nonzero_lines = _inc037_nonzero_weight_lines(f.tree)
        if nonzero_lines:
            findings.append(Finding(CAT, "INC037", "medium", f.rel_path, min(nonzero_lines),
                "Weights/scores are replaced by qualifying-miner indices before set_weights (np.flatnonzero(scores > 0), np.nonzero(scores)[0], np.argwhere(scores > 0).flatten(), torch.nonzero(scores).flatten()); each weight is a miner position and the length is the qualifying count, not any miner's score.",
                "Use nonzero only to select indices, then apply them to both sides (idx = np.flatnonzero(scores > 0); uids = uids[idx]; weights = scores[idx]), or submit each miner's own measured score; never send nonzero indices as weights."))
    # INC038: bin/rank indices themselves are sent as
    # weights (weights = np.digitize(scores, bins),
    # np.searchsorted(sorted_scores, scores),
    # torch.bucketize(scores, boundaries),
    # torch.searchsorted(sorted_scores, scores)) and
    # reach set_weights as values, so each weight is
    # the tier a score falls into and magnitude within
    # a tier is lost. Distinct from INC033/INC035
    # (permutation indices of every miner; here a tier
    # per miner, ties sharing one index) and INC037
    # (qualifying-miner positions; here every miner
    # keeps its slot but only its bin survives). Narrow
    # flow-based trigger: only provable numpy/torch bin
    # forms fire, the indices must reach set_weights
    # as values in the same scope, and mapping bins to
    # tier weights (idx = np.digitize(scores, bins);
    # weights = tier_weights[idx]), binning only for
    # logging, and binning the UID list itself are not
    # flagged. One finding per file at the first bin.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        bin_lines = _inc038_bin_weight_lines(f.tree)
        if bin_lines:
            findings.append(Finding(CAT, "INC038", "medium", f.rel_path, min(bin_lines),
                "Weights/scores are replaced by bin/rank indices before set_weights (np.digitize(scores, bins), np.searchsorted(sorted_scores, scores), torch.bucketize(scores, boundaries)); each weight is the tier a score falls into, not that miner's measured score, so magnitude within a tier is lost.",
                "Use binning only to map scores to tier weights (idx = np.digitize(scores, bins); weights = tier_weights[idx]), or submit each miner's own measured score; never send bin indices as weights."))
    # INC039: per-bin/per-value counts themselves are
    # sent as weights (weights = np.bincount(tiers),
    # np.histogram(scores, bins=10)[0],
    # torch.histc(scores, bins=10)) and reach
    # set_weights as values, so each weight is how
    # many miners fell in a bin and the length is the
    # bin/value count, not the miner count. Distinct
    # from INC038 (a tier index per miner, length
    # unchanged; here the vector collapses to one
    # entry per bin) and INC037 (qualifying-miner
    # positions). Narrow flow-based trigger: only
    # provable numpy/torch count forms fire, the
    # counts must reach set_weights as values in the
    # same scope, and aggregating per UID
    # (weights = np.bincount(uids, weights=scores,
    # minlength=n)), counting only for logging, and
    # counting the UID list itself are not flagged.
    # One finding per file at the first count.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        count_lines = _inc039_count_weight_lines(f.tree)
        if count_lines:
            findings.append(Finding(CAT, "INC039", "medium", f.rel_path, min(count_lines),
                "Weights/scores are replaced by per-bin/per-value counts before set_weights (np.bincount(tiers), np.histogram(scores, bins=10)[0], torch.histc(scores, bins=10)); each weight is how many miners fell in a bin and the length is the bin/value count, not the miner count or any miner's measured score.",
                "Use counts only for logging, or aggregate per UID (weights = np.bincount(uids, weights=scores, minlength=n)), or submit each miner's own measured score; never send per-bin counts as weights."))
        # INC040: a convolution/correlation of the scores
    # themselves is sent as weights (weights =
    # np.convolve(scores, kernel, mode="same"),
    # np.correlate(scores, kernel, mode="valid"),
    # signal.convolve(scores, kernel)) and reaches
    # set_weights as values, so each weight mixes
    # neighbouring miners in UID order and the length
    # changes with the mode. Distinct from INC030-
    # INC034 (running totals/products, diffs, gradients
    # along the vector; here an explicit kernel mixes
    # neighbours) and INC039 (per-bin counts). Narrow
    # flow-based trigger: only provable numpy/
    # scipy.signal forms fire, the mixed vector must
    # reach set_weights as values in the same scope,
    # and smoothing only for logging/analysis, one
    # smoothed value extracted per miner from that
    # miner's own history, an identity kernel, and
    # convolving the UID list itself are not flagged.
    # One finding per file at the first convolution.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        conv_lines = _inc040_conv_weight_lines(f.tree)
        if conv_lines:
            findings.append(Finding(CAT, "INC040", "medium", f.rel_path, min(conv_lines),
                "Weights/scores are replaced by a convolution/correlation with a kernel before set_weights (np.convolve(scores, kernel, mode='same'), np.correlate(scores, kernel, mode='valid'), signal.convolve(scores, kernel)); each weight mixes neighbouring miners in UID order and the length changes with the mode, not that miner's measured score.",
                "Use convolution/correlation only for logging/analysis, or extract one smoothed value per miner from that miner's own history (weights = [np.convolve(history, kernel, mode='valid')[-1] for history in histories]), or submit each miner's own measured score; never send a kernel-mixed vector as weights."))
    # INC041: an interpolation of the scores
    # themselves is sent as weights (weights =
    # np.interp(grid, xp, scores),
    # np.interp(np.arange(n), xp, scores)) and reaches
    # set_weights as values, so the length is the
    # number of query points and each weight is a
    # value interpolated between miners. Distinct
    # from INC040 (a kernel mixes neighbouring
    # miners; here the series is resampled at query
    # points) and INC038 (a tier index per miner,
    # length unchanged). Narrow flow-based trigger:
    # only the provable np/numpy.interp form fires,
    # the resampled vector must reach set_weights as
    # values in the same scope, and mapping each
    # miner's own score through a calibration curve
    # (np.interp(scores, knots, curve)), looking
    # values up at the miners' own UIDs, interpolation
    # only for logging/analysis, one value extracted
    # per miner from that miner's own history, the
    # identity resampling, and interpolating the UID
    # list itself are not flagged. One finding per
    # file at the first interpolation.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        interp_lines = _inc041_interp_weight_lines(f.tree)
        if interp_lines:
            findings.append(Finding(CAT, "INC041", "medium", f.rel_path, min(interp_lines),
                "Weights/scores are replaced by an interpolation at query points before set_weights (np.interp(grid, xp, scores), np.interp(np.arange(n), xp, scores)); the length is the number of query points and each weight is a value interpolated between miners, not that miner's measured score.",
                "Use interpolation only for logging/analysis, map each miner's own score through a calibration curve (weights = np.interp(scores, knots, curve)), extract one value per miner from that miner's own history, or submit each miner's own measured score; never send a resampled vector as weights."))
        # INC042: the FFT magnitude of the scores
    # themselves is sent as weights (weights =
    # np.abs(np.fft.rfft(scores))) and reaches
    # set_weights as values, so each weight is a
    # frequency-bin magnitude (for rfft the length
    # is n/2+1, not the miner count) mixing every
    # miner in UID order. Distinct from INC040 (a
    # kernel mixes neighbouring miners; here the
    # whole vector collapses into frequency bins)
    # and INC041 (the series resampled at query
    # points). Narrow flow-based trigger: only
    # provable numpy/scipy/torch FFT forms fire,
    # the magnitude vector must reach set_weights
    # as values in the same scope, and an FFT only
    # for logging/analysis, one value extracted
    # per miner from that miner's own history, the
    # inverse transform back to the miner domain,
    # and transforming the UID list itself are not
    # flagged. One finding per file at the first
    # FFT magnitude.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        fft_lines = _inc042_fft_weight_lines(f.tree)
        if fft_lines:
            findings.append(Finding(CAT, "INC042", "medium", f.rel_path, min(fft_lines),
                "Weights/scores are replaced by their FFT magnitude before set_weights (np.abs(np.fft.rfft(scores))); each weight is a frequency-bin magnitude mixing every miner in UID order (for rfft the length is n/2+1, not the miner count), not that miner's measured score.",
                "Use an FFT only for logging/analysis, extract one value per miner from that miner's own history, transform back with np.fft.irfft before submitting, or submit each miner's own measured score; never send a frequency-bin vector as weights."))
        # INC043: the DCT of the scores themselves is
    # sent as weights (weights =
    # np.abs(scipy.fft.dct(scores))) and reaches
    # set_weights as values, so each weight is a
    # cosine coefficient mixing every miner in UID
    # order, and coefficients can be negative.
    # Distinct from INC040 (a kernel mixes
    # neighbouring miners; here the whole vector
    # collapses into cosine coefficients), INC041
    # (the series resampled at query points), and
    # INC042 (frequency-bin magnitudes). Narrow
    # flow-based trigger: only provable scipy DCT
    # forms fire, the coefficient vector must reach
    # set_weights as values in the same scope, and a
    # DCT only for logging/analysis, one value per
    # miner from that miner's own history, the
    # inverse transform back to the miner domain,
    # and transforming the UID list itself are not
    # flagged. One finding per file at the first
    # DCT.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        dct_lines = _inc043_dct_weight_lines(f.tree)
        if dct_lines:
            findings.append(Finding(CAT, "INC043", "medium", f.rel_path, min(dct_lines),
                "Weights/scores are replaced by their DCT coefficients before set_weights (np.abs(scipy.fft.dct(scores))); each weight is a cosine coefficient mixing every miner in UID order, not that miner's measured score.",
                "Use a DCT only for logging/analysis, extract one value per miner from that miner's own history, transform back with scipy.fft.idct before submitting, or submit each miner's own measured score; never send a cosine-coefficient vector as weights."))
        # INC044: the DST of the scores themselves is
    # sent as weights (weights =
    # np.abs(scipy.fft.dst(scores))) and reaches
    # set_weights as values, so each weight is a
    # sine coefficient mixing every miner in UID
    # order, and coefficients can be negative.
    # Distinct from INC040 (a kernel mixes
    # neighbouring miners; here the whole vector
    # collapses into sine coefficients), INC041
    # (the series resampled at query points),
    # INC042 (frequency-bin magnitudes), and
    # INC043 (cosine coefficients). Narrow
    # flow-based trigger: only provable scipy DST
    # forms fire, the coefficient vector must reach
    # set_weights as values in the same scope, and a
    # DST only for logging/analysis, one value per
    # miner from that miner's own history, the
    # inverse transform back to the miner domain,
    # and transforming the UID list itself are not
    # flagged. One finding per file at the first
    # DST.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        dst_lines = _inc044_dst_weight_lines(f.tree)
        if dst_lines:
            findings.append(Finding(CAT, "INC044", "medium", f.rel_path, min(dst_lines),
                "Weights/scores are replaced by their DST coefficients before set_weights (np.abs(scipy.fft.dst(scores))); each weight is a sine coefficient mixing every miner in UID order, not that miner's measured score.",
                "Use a DST only for logging/analysis, extract one value per miner from that miner's own history, transform back with scipy.fft.idst before submitting, or submit each miner's own measured score; never send a sine-coefficient vector as weights."))
        # INC045: the HFFT of the scores themselves
    # is sent as weights (weights =
    # np.abs(np.fft.hfft(scores))) and reaches
    # set_weights as values, so each weight is a
    # Hermitian spectrum value mixing every miner
    # in UID order, and entries can be negative.
    # Distinct from INC040 (a kernel mixes
    # neighbouring miners; here the whole vector
    # collapses into a Hermitian spectrum), INC041
    # (the series resampled at query points),
    # INC042 (frequency-bin magnitudes), INC043
    # (cosine coefficients), and INC044 (sine
    # coefficients). Narrow flow-based trigger:
    # only provable numpy/scipy HFFT forms fire,
    # the spectrum vector must reach set_weights as
    # values in the same scope, and an HFFT only
    # for logging/analysis, one value per miner
    # from that miner's own history, the inverse
    # transform back to the miner domain, and
    # transforming the UID list itself are not
    # flagged. One finding per file at the first
    # HFFT.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        hfft_lines = _inc045_hfft_weight_lines(f.tree)
        if hfft_lines:
            findings.append(Finding(CAT, "INC045", "medium", f.rel_path, min(hfft_lines),
                "Weights/scores are replaced by their HFFT Hermitian spectrum before set_weights (np.abs(np.fft.hfft(scores))); each weight is a Hermitian spectrum value mixing every miner in UID order, not that miner's measured score.",
                "Use an HFFT only for logging/analysis, extract one value per miner from that miner's own history, transform back with np.fft.ihfft before submitting, or submit each miner's own measured score; never send a Hermitian-spectrum vector as weights."))
        # INC046: the n-dimensional DCT/DST of the
    # scores themselves is sent as weights (weights =
    # np.abs(scipy.fft.dctn(scores))) and reaches
    # set_weights as values, so each weight is an
    # n-dimensional cosine/sine coefficient mixing
    # every miner in UID order, and entries can be
    # negative. Distinct from INC040 (a kernel mixes
    # neighbouring miners), INC041 (the series
    # resampled at query points), INC042
    # (frequency-bin magnitudes), INC043/INC044 (the
    # one-dimensional dct/dst spellings), and INC045
    # (Hermitian spectrum). Narrow flow-based
    # trigger: only provable scipy dctn/dstn forms
    # fire, the coefficient vector must reach
    # set_weights as values in the same scope, and a
    # DCTN/DSTN only for logging/analysis, one value
    # per miner from that miner's own history, the
    # inverse transform (idctn/idstn) back to the
    # miner domain, and transforming the UID list
    # itself are not flagged. One finding per file
    # at the first DCTN/DSTN.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        dctn_lines = _inc046_dctn_weight_lines(f.tree)
        if dctn_lines:
            findings.append(Finding(CAT, "INC046", "medium", f.rel_path, min(dctn_lines),
                "Weights/scores are replaced by their n-dimensional DCT/DST coefficients before set_weights (np.abs(scipy.fft.dctn(scores))); each weight is an n-dimensional cosine/sine coefficient mixing every miner in UID order, not that miner's measured score.",
                "Use a DCTN/DSTN only for logging/analysis, extract one value per miner from that miner's own history, transform back with scipy.fft.idctn/idstn before submitting, or submit each miner's own measured score; never send an n-dimensional coefficient vector as weights."))
        # INC047: the two-dimensional FFT of the
        # scores themselves is sent as weights (weights =
        # np.abs(np.fft.fft2(scores))) and reaches
        # set_weights as values, so each weight is a
        # two-dimensional coefficient mixing every miner
        # in UID order, and entries are complex.
        # Distinct from INC040 (a kernel mixes
        # neighbouring miners), INC041 (the series
        # resampled at query points), INC042 (the
        # one-dimensional fft/rfft spellings), INC043/
        # INC044 (cosine/sine coefficients), INC045
        # (Hermitian spectrum), and INC046
        # (n-dimensional DCT/DST coefficients). Narrow
        # flow-based trigger: only provable
        # numpy/scipy/torch fft2/rfft2 forms fire, the
        # coefficient vector must reach set_weights as
        # values in the same scope, and an FFT2/RFFT2
        # only for logging/analysis, one value per miner
        # from that miner's own history, the inverse
        # transform (ifft2/irfft2) back to the miner
        # domain, and transforming the UID list itself
        # are not flagged. One finding per file at the
        # first FFT2/RFFT2.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        fft2_lines = _inc047_fft2_weight_lines(f.tree)
        if fft2_lines:
            findings.append(Finding(CAT, "INC047", "medium", f.rel_path, min(fft2_lines),
                "Weights/scores are replaced by their two-dimensional FFT coefficients before set_weights (np.abs(np.fft.fft2(scores))); each weight is a two-dimensional coefficient mixing every miner in UID order, not that miner's measured score.",
                "Use an FFT2/RFFT2 only for logging/analysis, extract one value per miner from that miner's own history, transform back with np.fft.ifft2/irfft2 before submitting, or submit each miner's own measured score; never send a two-dimensional coefficient vector as weights."))
        # INC048: the n-dimensional FFT of the
        # scores themselves is sent as weights (weights =
        # np.abs(np.fft.fftn(scores))) and reaches
        # set_weights as values, so each weight is an
        # n-dimensional coefficient mixing every miner
        # in UID order, and entries are complex.
        # Distinct from INC040 (a kernel mixes
        # neighbouring miners), INC041 (the series
        # resampled at query points), INC042 (the
        # one-dimensional fft/rfft spellings), INC043/
        # INC044 (cosine/sine coefficients), INC045
        # (Hermitian spectrum), INC046
        # (n-dimensional DCT/DST coefficients), and
        # INC047 (two-dimensional FFT coefficients).
        # Narrow flow-based trigger: only provable
        # numpy/scipy/torch fftn/rfftn forms fire, the
        # coefficient vector must reach set_weights as
        # values in the same scope, and an FFTN/RFFTN
        # only for logging/analysis, one value per miner
        # from that miner's own history, the inverse
        # transform (ifftn/irfftn) back to the miner
        # domain, and transforming the UID list itself
        # are not flagged. One finding per file at the
        # first FFTN/RFFTN.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        fftn_lines = _inc048_fftn_weight_lines(f.tree)
        if fftn_lines:
            findings.append(Finding(CAT, "INC048", "medium", f.rel_path, min(fftn_lines),
                "Weights/scores are replaced by their n-dimensional FFT coefficients before set_weights (np.abs(np.fft.fftn(scores))); each weight is an n-dimensional coefficient mixing every miner in UID order, not that miner's measured score.",
                "Use an FFTN/RFFTN only for logging/analysis, extract one value per miner from that miner's own history, transform back with np.fft.ifftn/irfftn before submitting, or submit each miner's own measured score; never send an n-dimensional coefficient vector as weights."))
        # INC049: the Hilbert analytic signal of the
        # scores themselves is sent as weights (weights =
        # np.abs(scipy.signal.hilbert(scores))) and
        # reaches set_weights as values, so each weight
        # is an envelope value mixing every miner in
        # UID order, and entries are complex. Distinct
        # from INC040 (a kernel mixes neighbouring
        # miners), INC041 (resampling), and INC042-
        # INC048 (frequency coefficients; here the
        # analytic-signal envelope). Narrow flow-based
        # trigger: only provable scipy.signal
        # hilbert/hilbert2 forms fire, the vector must
        # reach set_weights as values in the same
        # scope, and a Hilbert transform only for
        # logging/analysis, one value per miner from
        # that miner's own history, the real component
        # (the original signal itself), and transforming
        # the UID list itself are not flagged. One
        # finding per file at the first Hilbert line.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        hilbert_lines = _inc049_hilbert_weight_lines(f.tree)
        if hilbert_lines:
            findings.append(Finding(CAT, "INC049", "medium", f.rel_path, min(hilbert_lines),
                "Weights/scores are replaced by their Hilbert analytic-signal envelope before set_weights (np.abs(scipy.signal.hilbert(scores))); each weight is an envelope value mixing every miner in UID order, not that miner's measured score.",
                "Use a Hilbert transform only for logging/analysis, extract one value per miner from that miner's own history, submit the real component (the original signal) or each miner's own measured score; never send an analytic-signal envelope vector as weights."))

        # INC050: the Welch/periodogram power spectral
        # density of the scores themselves is sent as
        # weights (weights =
        # scipy.signal.welch(scores)[1]) and reaches
        # set_weights as values, so each weight is
        # power in a frequency bin mixing every miner
        # in UID order, and the length is the number
        # of bins, not miners. Distinct from INC040
        # (a kernel mixes neighbouring miners), INC041
        # (resampling), INC042-INC048 (frequency
        # coefficients), and INC049 (analytic-signal
        # envelope in the miner positions; here power
        # per frequency bin). Narrow flow-based
        # trigger: only provable scipy.signal
        # welch/periodogram forms fire (the [1] PSD
        # element or an unpacked (freqs, Pxx) second
        # element), the vector must reach set_weights
        # as values in the same scope, and a PSD only
        # for logging/analysis, one value per miner
        # from that miner's own history, the frequency
        # axis element [0], and transforming the UID
        # list itself are not flagged. One finding per
        # file at the first PSD line.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        psd_lines = _inc050_psd_weight_lines(f.tree)
        if psd_lines:
            findings.append(Finding(CAT, "INC050", "medium", f.rel_path, min(psd_lines),
                "Weights/scores are replaced by their Welch/periodogram power spectral density before set_weights (scipy.signal.welch(scores)[1]); each weight is power in a frequency bin mixing every miner in UID order, not that miner's measured score.",
                "Use Welch/periodogram only for logging/analysis, extract one value per miner from that miner's own history, or submit each miner's own measured score; never send a power-spectral-density vector as weights."))

        # INC051: the cross-spectral density / magnitude-
        # squared coherence of the scores against a second
        # series is sent as weights (weights =
        # scipy.signal.csd(scores, baseline)[1]) and
        # reaches set_weights as values, so each weight is
        # cross-power (or coherence) in a frequency bin
        # mixing every miner of both series in UID order,
        # and the length is the number of bins, not
        # miners. Distinct from INC050 (one series' own
        # power per bin; here the relation between two
        # series per bin), INC040 (kernel mixing), INC041
        # (resampling), INC042-INC048 (frequency
        # coefficients), and INC049 (analytic-signal
        # envelope). Narrow flow-based trigger: only
        # provable scipy.signal csd/coherence forms fire
        # (the [1] element or an unpacked (freqs, Pxy)
        # second element), the vector must reach
        # set_weights as values, and a cross-spectrum
        # only for logging/analysis, one value per miner
        # from that miner's own histories, the frequency
        # axis element [0], and transforming the UID list
        # itself are not flagged. One finding per file at
        # the first cross-spectral line.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        csd_lines = _inc051_csd_weight_lines(f.tree)
        if csd_lines:
            findings.append(Finding(CAT, "INC051", "medium", f.rel_path, min(csd_lines),
                "Weights/scores are replaced by their cross-spectral density/coherence against a second series before set_weights (scipy.signal.csd(scores, baseline)[1]); each weight is cross-power/coherence in a frequency bin mixing every miner of both series in UID order, not that miner's measured score.",
                "Use csd/coherence only for logging/analysis, extract one value per miner from that miner's own histories, or submit each miner's own measured score; never send a cross-spectral/coherence vector as weights."))

        # INC052: the spectrogram of the scores
        # themselves is sent as weights (weights =
        # scipy.signal.spectrogram(scores)[2]) and
        # reaches set_weights as values, so each
        # weight is power in a frequency/time cell
        # mixing every miner in UID order, and the
        # shape is frequency bins by time segments,
        # not miners. Distinct from INC050 (one
        # power value per frequency bin; here a
        # frequency-by-segment matrix), INC051
        # (relation between two series per bin),
        # INC040 (kernel mixing), INC041
        # (resampling), INC042-INC048 (frequency
        # coefficients), and INC049 (analytic-signal
        # envelope). Narrow flow-based trigger: only
        # provable scipy.signal spectrogram forms
        # fire (the [2] element or an unpacked
        # (freqs, times, Sxx) third element), the
        # matrix must reach set_weights as values,
        # and a spectrogram only for
        # logging/analysis, one value per miner from
        # that miner's own history, the frequency/
        # time axis elements [0]/[1], and
        # transforming the UID list itself are not
        # flagged. One finding per file at the first
        # spectrogram line.
    for f in ctx.py_files:
        if f.is_test or f.tree is None or _is_example_or_mock(f):
            continue
        spec_lines = _inc052_spec_weight_lines(f.tree)
        if spec_lines:
            findings.append(Finding(CAT, "INC052", "medium", f.rel_path, min(spec_lines),
                "Weights/scores are replaced by their spectrogram before set_weights (scipy.signal.spectrogram(scores)[2]); each weight is power in a frequency/time cell mixing every miner in UID order, not that miner's measured score.",
                "Use a spectrogram only for logging/analysis, extract one value per miner from that miner's own history, or submit each miner's own measured score; never send a spectrogram matrix as weights."))
        # INC053: the detrended scores themselves are
        # sent as weights (weights =
        # scipy.signal.detrend(scores)) and reach
        # set_weights as values, so each weight is a
        # residual from a line/mean fitted along UID
        # order, mixing every miner, not that miner's
        # measured score. Distinct from INC032
        # (successive differences), INC034 (gradient),
        # INC040 (kernel mixing), INC041 (resampling),
        # INC042-INC048 (frequency coefficients),
        # INC049 (analytic-signal envelope), INC050
        # (power per frequency bin), INC051 (two
        # series per bin), and INC052
        # (frequency-by-segment matrix). Narrow
        # flow-based trigger: only provable
        # scipy.signal detrend forms fire, the
        # detrended vector must reach set_weights as
        # values, and a detrend only for
        # logging/analysis, one value per miner from
        # that miner's own history, and detrending
        # the UID list itself are not flagged. One
        # finding per file at the first detrend line.
        detrend_lines = _inc053_detrend_weight_lines(f.tree)
        if detrend_lines:
            findings.append(Finding(CAT, "INC053", "medium", f.rel_path, min(detrend_lines),
                "Weights/scores are detrended before set_weights (scipy.signal.detrend(scores)); each weight is a residual from a trend fitted along UID order mixing every miner, not that miner's measured score.",
                "Use detrending only for logging/analysis, extract one value per miner from that miner's own history, or submit each miner's own measured score; never send detrended residuals as weights."))
        # INC054: the filtered/smoothed scores
        # themselves are sent as weights (weights =
        # scipy.signal.lfilter(b, a, scores),
        # filtfilt, or savgol_filter(scores, 5, 2))
        # and reach set_weights as values, so each
        # weight mixes neighbouring miners in UID
        # order, not that miner's measured score.
        # Distinct from INC040 (bare kernel
        # convolution), INC032/INC034, INC041, and
        # INC042-INC053. Narrow flow-based trigger:
        # only provable scipy.signal filter forms
        # fire, the filtered vector must reach
        # set_weights as values, and filtering only
        # for logging/analysis, one value per miner
        # from that miner's own history, and
        # filtering the UID list itself are not
        # flagged. One finding per file at the first
        # filter line.
        filter_lines = _inc054_filter_weight_lines(f.tree)
        if filter_lines:
            findings.append(Finding(CAT, "INC054", "medium", f.rel_path, min(filter_lines),
                "Weights/scores are filtered/smoothed before set_weights (scipy.signal.lfilter(b, a, scores), filtfilt, or savgol_filter(scores, 5, 2)); each weight mixes neighbouring miners in UID order, not that miner's measured score.",
                "Use filtering/smoothing only for logging/analysis, extract one value per miner from that miner's own history, or submit each miner's own measured score; never send a UID-order-filtered vector as weights."))
        # INC055: the resampled scores themselves are
        # sent as weights (weights =
        # scipy.signal.resample(scores, num) or
        # resample_poly(scores, up, down)) and reach
        # set_weights as values, so each weight is a
        # rebuilt sample mixing miners across UID
        # order, not that miner's measured score.
        # Distinct from INC041 (np.interp at query
        # points / calibration curve), INC054
        # (filtered values in miner positions),
        # INC040, and INC042-INC053. Narrow
        # flow-based trigger: only provable
        # scipy.signal resample forms fire, the
        # resampled vector must reach set_weights as
        # values, and resampling only for
        # logging/analysis, one value per miner from
        # that miner's own history, and resampling
        # the UID list itself are not flagged. One
        # finding per file at the first resample line.
        resample_lines = _inc055_resample_weight_lines(f.tree)
        if resample_lines:
            findings.append(Finding(CAT, "INC055", "medium", f.rel_path, min(resample_lines),
                "Weights/scores are resampled before set_weights (scipy.signal.resample(scores, num) or resample_poly(scores, up, down)); each weight is a rebuilt sample mixing miners across UID order, not that miner's measured score.",
                "Use resampling only for logging/analysis, extract one value per miner from that miner's own history, or submit each miner's own measured score; never send a UID-order-resampled vector as weights."))
        # INC056: the decimated scores themselves are
        # sent as weights (weights =
        # scipy.signal.decimate(scores, q)) and reach
        # set_weights as values, so each weight is an
        # anti-alias-filtered sample every q-th
        # position in UID order, mixing neighbouring
        # miners, not that miner's measured score.
        # Distinct from INC024 (a plain slice keeps
        # exact measured values), INC055 (resampling
        # rebuilds at a new count/rate), INC054
        # (filtered values in every miner position),
        # INC041, INC040, and INC042-INC053. Narrow
        # flow-based trigger: only provable
        # scipy.signal.decimate forms fire, the
        # decimated vector must reach set_weights as
        # values, and decimation only for
        # logging/analysis, one value per miner from
        # that miner's own history, and decimating
        # the UID list itself are not flagged. One
        # finding per file at the first decimate line.
        decimate_lines = _inc056_decimate_weight_lines(f.tree)
        if decimate_lines:
            findings.append(Finding(CAT, "INC056", "medium", f.rel_path, min(decimate_lines),
                "Weights/scores are decimated before set_weights (scipy.signal.decimate(scores, q)); each weight is an anti-alias-filtered sample every q-th position in UID order, mixing neighbouring miners, not that miner's measured score.",
                "Use decimation only for logging/analysis, extract one value per miner from that miner's own history, or submit each miner's own measured score; never send a UID-order-decimated vector as weights."))
    return findings
