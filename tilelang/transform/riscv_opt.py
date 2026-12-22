"""RISC-V target-specific TIR optimization passes (P0 and P1)."""

from __future__ import annotations

from contextlib import ExitStack
import os

from tvm import arith, ir, tir
from tvm.tir import PyStmtExprMutator, PyStmtExprVisitor
from tvm.tir.stmt_functor import post_order_visit, substitute
from tvm.tir.transform import prim_func_pass


_COPY_OP_NAMES = {"tl.tileop.copy", "tl.copy", "tl.tileop.tma_copy"}
_GEMM_OP_NAMES = {"tl.tileop.gemm", "tl.tileop.gemm_py", "tl.tileop.wgmma_gemm"}

_THREAD_SENSITIVE_EXACT_OPS = {
    "tir.thread_return",
    "tl.sync_warp",
    "tl.sync_grid",
    "tl.tl_shuffle_elect",
    "tl.any_sync",
    "tl.all_sync",
    "tl.ballot_sync",
    "tl.ballot",
    "tl.activemask",
    "tl.syncthreads_count",
    "tl.syncthreads_and",
    "tl.syncthreads_or",
    "tl.match_any_sync",
    "tl.match_all_sync",
    "tl.get_lane_idx",
    "tl.get_warp_idx_sync",
    "tl.get_warp_idx",
    "tl.get_warp_group_idx",
    "tir.tvm_warp_activemask",
}

_THREAD_SENSITIVE_PREFIXES = (
    "tl.shfl",
    "tl.warp_reduce_",
    "tir.tvm_warp_shuffle",
    "tl.atomic_",
    "tl.tileop.atomic",
)

_THREAD_SENSITIVE_SUBSTRINGS = (
    "sync",
    "shfl",
    "allreduce",
    "lane",
    "warp",
    "rng",
    "barrier",
    "ballot",
    "vote",
    "activemask",
    "match_any",
    "match_all",
    "elect",
    "thread_return",
    "atomic",
)


def _get_opt_stage() -> str:
    stage = os.environ.get("TILELANG_RISCV_OPT_STAGE", "p1").strip().lower()
    if stage in {"off", "0", "none", "disable", "disabled"}:
        return "off"
    if stage == "p0":
        return "p0"
    return "p1"


def _has_non_restrict_params(func: tir.PrimFunc) -> bool:
    attrs = func.attrs
    if not attrs or "tl.non_restrict_params" not in attrs:
        return False
    return len(attrs["tl.non_restrict_params"]) > 0


def _uses_var(node, var: tir.Var) -> bool:
    found = False

    def _visit(n):
        nonlocal found
        if not found and isinstance(n, tir.Var) and n.same_as(var):
            found = True

    post_order_visit(node, _visit)
    return found


def _expr_reads_buffer(expr: tir.PrimExpr, buf: tir.Buffer) -> bool:
    found = False

    def _visit(n):
        nonlocal found
        if found:
            return
        if isinstance(n, tir.BufferLoad) and (
            n.buffer.same_as(buf) or n.buffer.data.same_as(buf.data)
        ):
            found = True

    post_order_visit(expr, _visit)
    return found


def _expr_has_buffer_load(expr: tir.PrimExpr) -> bool:
    found = False

    def _visit(n):
        nonlocal found
        if not found and isinstance(n, tir.BufferLoad):
            found = True

    post_order_visit(expr, _visit)
    return found


def _split_and(expr: tir.PrimExpr) -> list[tir.PrimExpr]:
    if isinstance(expr, tir.And):
        return _split_and(expr.a) + _split_and(expr.b)
    return [expr]


def _join_and(conds: list[tir.PrimExpr]) -> tir.PrimExpr | None:
    if not conds:
        return None
    cur = conds[0]
    for c in conds[1:]:
        cur = tir.And(cur, c)
    return cur


def _as_region(arg) -> tuple[tir.Buffer, list[tir.PrimExpr], list[tir.PrimExpr]] | None:
    if isinstance(arg, tir.BufferRegion):
        return (
            arg.buffer,
            [r.min for r in arg.region],
            [r.extent for r in arg.region],
        )
    if (
        isinstance(arg, tir.Call)
        and isinstance(arg.op, ir.Op)
        and arg.op.name == "tl.tileop.region"
    ):
        if len(arg.args) >= 3 and isinstance(arg.args[0], tir.BufferLoad):
            buf_load = arg.args[0]
            return (buf_load.buffer, list(buf_load.indices), list(arg.args[2:]))
    return None


def _cast_if_needed(dtype: str, expr: tir.PrimExpr) -> tir.PrimExpr:
    return expr if expr.dtype == dtype else tir.Cast(dtype, expr)


def _is_static_int(expr: tir.PrimExpr, value: int | None = None) -> bool:
    if not isinstance(expr, tir.IntImm):
        return False
    return True if value is None else expr.value == value


def _is_unit_step(step) -> bool:
    return step is None or _is_static_int(step, 1)


def _is_thread_sensitive_op_name(op_name: str) -> bool:
    if op_name in _THREAD_SENSITIVE_EXACT_OPS:
        return True
    if op_name.startswith(_THREAD_SENSITIVE_PREFIXES):
        return True
    lowered = op_name.lower()
    return any(tok in lowered for tok in _THREAD_SENSITIVE_SUBSTRINGS)


def _has_implicit_thread_sensitive_op(stmt: tir.Stmt) -> bool:
    found = False

    def _visit(n):
        nonlocal found
        if found:
            return
        if isinstance(n, tir.Call) and isinstance(n.op, ir.Op):
            if _is_thread_sensitive_op_name(n.op.name):
                found = True
            return
        if isinstance(n, tir.AttrStmt):
            if (
                n.attr_key == "thread_extent"
                and isinstance(n.node, tir.IterVar)
                and n.node.thread_tag.startswith("threadIdx.")
                and not _is_static_int(n.value, 1)
            ):
                found = True
            return
        if isinstance(n, tir.For):
            if (
                n.thread_binding is not None
                and isinstance(n.thread_binding, tir.IterVar)
                and n.thread_binding.thread_tag.startswith("threadIdx.")
                and not _is_static_int(n.extent, 1)
            ):
                found = True

    post_order_visit(stmt, _visit)
    return found


def _stmt_contains_parallel_loop(stmt: tir.Stmt) -> bool:
    found = False

    def _visit(n):
        nonlocal found
        if found:
            return
        if (
            isinstance(n, tir.For)
            and n.thread_binding is None
            and n.kind == tir.ForKind.PARALLEL
        ):
            found = True

    post_order_visit(stmt, _visit)
    return found


def _is_pure_scalar_expr(expr: tir.PrimExpr) -> bool:
    """Return True iff expr is pure scalar arithmetic/logic without loads, calls, or div/mod."""
    pure = True

    def _visit(n):
        nonlocal pure
        if not pure:
            return
        if isinstance(
            n,
            (
                tir.BufferLoad,
                tir.Call,
                tir.FloorDiv,
                tir.FloorMod,
                tir.Div,
                tir.Mod,
            ),
        ):
            pure = False

    post_order_visit(expr, _visit)
    return pure


def _is_pure_value_expr(expr: tir.PrimExpr) -> bool:
    """Return True iff expr has no stateful/impure calls (allows BufferLoad and pure math)."""
    pure = True

    def _visit(n):
        nonlocal pure
        if not pure:
            return
        if isinstance(n, tir.Call):
            if not isinstance(n.op, ir.Op):
                pure = False
                return
            name = n.op.name
            if (
                name in {"tir.call_extern", "tir.call_packed", "tir.tvm_access_ptr"}
                or name.startswith("tl.tileop.")
                or _is_thread_sensitive_op_name(name)
            ):
                pure = False

    post_order_visit(expr, _visit)
    return pure


@tir.functor.mutator
class _UnitLaunchEliminator(PyStmtExprMutator):
    """P0: Eliminate thread_extent == 1 launches by substituting 0."""

    def visit_attr_stmt_(self, op: tir.AttrStmt):
        if op.attr_key == "thread_extent" and isinstance(op.node, tir.IterVar):
            iv = op.node
            new_body = self.visit_stmt(op.body)
            if _is_static_int(op.value, 1):
                if iv.thread_tag.startswith("threadIdx.") and _has_implicit_thread_sensitive_op(new_body):
                    return tir.AttrStmt(op.node, op.attr_key, op.value, new_body)
                zero = tir.IntImm(iv.var.dtype, 0)
                return substitute(new_body, {iv.var: zero})
            return tir.AttrStmt(op.node, op.attr_key, op.value, new_body)
        return tir.AttrStmt(
            op.node,
            op.attr_key,
            self.visit_expr(op.value),
            self.visit_stmt(op.body),
        )


def _collect_all_written_buffer_data(stmt: tir.Stmt) -> set[tir.Var]:
    written: set[tir.Var] = set()

    def _mark_arg_written(arg):
        if isinstance(arg, tir.Var):
            written.add(arg)
            return
        region = _as_region(arg)
        if region is not None:
            written.add(region[0].data)

    def _visit(n):
        if isinstance(n, tir.BufferStore):
            written.add(n.buffer.data)
        elif isinstance(n, tir.Call) and isinstance(n.op, ir.Op):
            name = n.op.name
            if name in _COPY_OP_NAMES:
                if len(n.args) >= 2:
                    dst = _as_region(n.args[1])
                    if dst is not None:
                        written.add(dst[0].data)
                return
            if name in _GEMM_OP_NAMES:
                if len(n.args) >= 3:
                    dst = _as_region(n.args[2])
                    if dst is not None:
                        written.add(dst[0].data)
                return
            if name == "tl.tileop.region":
                if len(n.args) >= 2 and isinstance(n.args[0], tir.BufferLoad):
                    mask = n.args[1]
                    if not isinstance(mask, tir.IntImm) or (mask.value & 2) != 0:
                        written.add(n.args[0].buffer.data)
                return
            if name == "tir.tvm_access_ptr":
                if len(n.args) >= 5:
                    buf_var = n.args[1]
                    mask = n.args[4]
                    if isinstance(buf_var, tir.Var) and (
                        not isinstance(mask, tir.IntImm) or (mask.value & 2) != 0
                    ):
                        written.add(buf_var)
                return
            # Conservatively treat any direct buffer/region/var arg to any other call as written.
            for arg in n.args:
                _mark_arg_written(arg)

    post_order_visit(stmt, _visit)
    return written


def _verify_fragment_loads_in_bounds(
    stmt: tir.Stmt,
    frag_buf: tir.Buffer,
    src_buf: tir.Buffer,
    src_mins: list[tir.PrimExpr],
    init_constraints: list[tir.PrimExpr],
    init_bounds: list[tuple[tir.Var, ir.Range]],
) -> bool:
    """Verify every load from frag_buf is provably in-bounds on src_buf and has no unsafe uses."""
    analyzer = arith.Analyzer()
    for v, rng in init_bounds:
        analyzer.bind(v, rng)

    stack = ExitStack()
    for c in init_constraints:
        for sc in _split_and(c):
            stack.enter_context(analyzer.constraint_scope(sc))

    ok = True

    @tir.functor.visitor
    class _Checker(PyStmtExprVisitor):
        def visit_attr_stmt_(self, op: tir.AttrStmt):
            if op.attr_key == "tl.assume" and isinstance(op.node, tir.PrimExpr):
                with ExitStack() as es:
                    for sc in _split_and(op.node):
                        es.enter_context(analyzer.constraint_scope(sc))
                    self.visit_stmt(op.body)
                return
            if op.attr_key == "thread_extent" and isinstance(op.node, tir.IterVar):
                iv = op.node
                analyzer.bind(
                    iv.var,
                    ir.Range.from_min_extent(tir.IntImm(iv.var.dtype, 0), op.value),
                )
                self.visit_stmt(op.body)
                return
            super().visit_attr_stmt_(op)

        def visit_for_(self, op: tir.For):
            analyzer.bind(op.loop_var, ir.Range.from_min_extent(op.min, op.extent))
            self.visit_stmt(op.body)

        def visit_if_then_else_(self, op: tir.IfThenElse):
            self.visit_expr(op.condition)
            with ExitStack() as es:
                for c in _split_and(op.condition):
                    es.enter_context(analyzer.constraint_scope(c))
                self.visit_stmt(op.then_case)
            if op.else_case is not None:
                with analyzer.constraint_scope(tir.Not(op.condition)):
                    self.visit_stmt(op.else_case)

        def visit_let_stmt_(self, op: tir.LetStmt):
            self.visit_expr(op.value)
            with analyzer.constraint_scope(tir.EQ(op.var, op.value)):
                self.visit_stmt(op.body)

        def visit_buffer_store_(self, op: tir.BufferStore):
            nonlocal ok
            if op.buffer.same_as(frag_buf) or op.buffer.data.same_as(frag_buf.data):
                ok = False
                return
            super().visit_buffer_store_(op)

        def visit_call_(self, op: tir.Call):
            nonlocal ok
            for arg in op.args:
                if _uses_var(arg, frag_buf.data):
                    ok = False
                    return
            super().visit_call_(op)

        def visit_buffer_load_(self, op: tir.BufferLoad):
            nonlocal ok
            if not ok:
                return
            if op.buffer.same_as(frag_buf) or op.buffer.data.same_as(frag_buf.data):
                if len(op.indices) != len(src_mins) or len(src_mins) != len(src_buf.shape):
                    ok = False
                    return
                for d, idx in enumerate(op.indices):
                    src_idx = src_mins[d] + idx
                    if not (
                        analyzer.can_prove(src_idx >= 0)
                        and analyzer.can_prove(src_idx < src_buf.shape[d])
                    ):
                        ok = False
                        return
            for idx in op.indices:
                self.visit_expr(idx)

    try:
        _Checker().visit_stmt(stmt)
    finally:
        stack.close()
    return ok


@tir.functor.mutator
class _FragmentLoadForwarder(PyStmtExprMutator):
    def __init__(
        self,
        frag_buf: tir.Buffer,
        src_buf: tir.Buffer,
        src_mins: list[tir.PrimExpr],
    ):
        super().__init__()
        self.frag_buf = frag_buf
        self.src_buf = src_buf
        self.src_mins = src_mins

    def visit_buffer_load_(self, op: tir.BufferLoad):
        new_indices = [self.visit_expr(idx) for idx in op.indices]
        if op.buffer.same_as(self.frag_buf) or op.buffer.data.same_as(self.frag_buf.data):
            mapped = [self.src_mins[d] + new_indices[d] for d in range(len(new_indices))]
            return tir.BufferLoad(self.src_buf, mapped)
        return tir.BufferLoad(op.buffer, new_indices)


def _eliminate_copy_only_fragments(func: tir.PrimFunc) -> tir.PrimFunc:
    """P1: Forward copy-only local.fragment buffers whose reads are provably in-bounds."""
    written_buffers = _collect_all_written_buffer_data(func.body)
    has_non_restrict = _has_non_restrict_params(func)
    param_buf_data = {b.data for b in func.buffer_map.values()}
    analyzer = arith.Analyzer()

    @tir.functor.mutator
    class _Mutator(PyStmtExprMutator):
        def __init__(self):
            super().__init__()
            self.constraints: list[tir.PrimExpr] = []
            self.bounds: list[tuple[tir.Var, ir.Range]] = []

        def visit_attr_stmt_(self, op: tir.AttrStmt):
            if op.attr_key == "tl.assume" and isinstance(op.node, tir.PrimExpr):
                self.constraints.append(op.node)
                new_body = self.visit_stmt(op.body)
                self.constraints.pop()
                return tir.AttrStmt(op.node, op.attr_key, op.value, new_body)
            if op.attr_key == "thread_extent" and isinstance(op.node, tir.IterVar):
                iv = op.node
                self.bounds.append(
                    (
                        iv.var,
                        ir.Range.from_min_extent(tir.IntImm(iv.var.dtype, 0), op.value),
                    )
                )
                new_body = self.visit_stmt(op.body)
                self.bounds.pop()
                return tir.AttrStmt(op.node, op.attr_key, op.value, new_body)
            return tir.AttrStmt(
                op.node,
                op.attr_key,
                self.visit_expr(op.value),
                self.visit_stmt(op.body),
            )

        def visit_for_(self, op: tir.For):
            self.bounds.append((op.loop_var, ir.Range.from_min_extent(op.min, op.extent)))
            new_body = self.visit_stmt(op.body)
            self.bounds.pop()
            return tir.For(
                op.loop_var,
                op.min,
                op.extent,
                op.kind,
                new_body,
                op.thread_binding,
                op.annotations,
                step=op.step,
            )

        def visit_block_(self, op: tir.Block):
            new_body = self.visit_stmt(op.body)
            new_allocs = list(op.alloc_buffers)
            new_reads = list(op.reads)

            if (
                op.init is None
                and new_allocs
                and isinstance(new_body, tir.SeqStmt)
                and len(new_body.seq) >= 2
            ):
                first = new_body.seq[0]
                if (
                    isinstance(first, tir.Evaluate)
                    and isinstance(first.value, tir.Call)
                    and isinstance(first.value.op, ir.Op)
                    and first.value.op.name in _COPY_OP_NAMES
                    and len(first.value.args) >= 2
                ):
                    src_info = _as_region(first.value.args[0])
                    dst_info = _as_region(first.value.args[1])
                    if src_info is not None and dst_info is not None:
                        src_buf, src_mins, src_exts = src_info
                        dst_buf, dst_mins, dst_exts = dst_info
                        cand_idx = next(
                            (i for i, b in enumerate(new_allocs) if b.same_as(dst_buf)),
                            None,
                        )
                        if (
                            cand_idx is not None
                            and dst_buf.scope() == "local.fragment"
                            and src_buf.dtype == dst_buf.dtype
                            and not src_buf.same_as(dst_buf)
                            and not src_buf.data.same_as(dst_buf.data)
                            and src_buf.data not in written_buffers
                            and not (has_non_restrict and src_buf.data in param_buf_data)
                            and len(dst_mins) == len(dst_buf.shape)
                            and len(src_mins) == len(src_buf.shape)
                            and len(src_exts) == len(dst_buf.shape)
                            and all(analyzer.can_prove_equal(m, 0) for m in dst_mins)
                            and all(
                                analyzer.can_prove_equal(e, s)
                                for e, s in zip(dst_exts, dst_buf.shape)
                            )
                            and all(
                                analyzer.can_prove_equal(e, s)
                                for e, s in zip(src_exts, dst_buf.shape)
                            )
                            and not any(_uses_var(m, dst_buf.data) for m in src_mins)
                        ):
                            rest_stmt = (
                                new_body.seq[1]
                                if len(new_body.seq) == 2
                                else tir.SeqStmt(list(new_body.seq[1:]))
                            )
                            if _verify_fragment_loads_in_bounds(
                                rest_stmt,
                                dst_buf,
                                src_buf,
                                src_mins,
                                self.constraints,
                                self.bounds,
                            ):
                                forwarded = _FragmentLoadForwarder(
                                    dst_buf, src_buf, src_mins
                                ).visit_stmt(rest_stmt)
                                new_allocs.pop(cand_idx)
                                new_body = forwarded

            return tir.Block(
                op.iter_vars,
                new_reads,
                op.writes,
                op.name_hint,
                new_body,
                op.init,
                new_allocs,
                op.match_buffers,
                op.annotations,
            )

    new_body = _Mutator().visit_stmt(func.body)
    return func.with_body(new_body)


def _match_linear_upper_bound(cond: tir.PrimExpr, var: tir.Var) -> tir.PrimExpr | None:
    """If cond is equivalent to `var < U` (over var >= 0), return `U`."""
    if isinstance(cond, tir.LT):
        lhs, rhs = cond.a, cond.b
    elif isinstance(cond, tir.LE):
        lhs, rhs = cond.a, cond.b + 1
    elif isinstance(cond, tir.GT):
        lhs, rhs = cond.b, cond.a
    elif isinstance(cond, tir.GE):
        lhs, rhs = cond.b, cond.a + 1
    else:
        return None

    if _uses_var(rhs, var):
        return None

    if isinstance(lhs, tir.Var) and lhs.same_as(var):
        return rhs
    if isinstance(lhs, tir.Add):
        if isinstance(lhs.a, tir.Var) and lhs.a.same_as(var) and not _uses_var(lhs.b, var):
            return rhs - lhs.b
        if isinstance(lhs.b, tir.Var) and lhs.b.same_as(var) and not _uses_var(lhs.a, var):
            return rhs - lhs.a
    return None


@tir.functor.mutator
class _HoistAndClampMutator(PyStmtExprMutator):
    """P0: Hoist pure loop-invariant guards and clamp zero-based signed loops by linear upper bounds."""

    def __init__(self):
        super().__init__()
        self.changed = False
        self.analyzer = arith.Analyzer()

    def visit_attr_stmt_(self, op: tir.AttrStmt):
        if op.attr_key == "tl.assume" and isinstance(op.node, tir.PrimExpr):
            with ExitStack() as es:
                for sc in _split_and(op.node):
                    es.enter_context(self.analyzer.constraint_scope(sc))
                new_body = self.visit_stmt(op.body)
            return tir.AttrStmt(op.node, op.attr_key, op.value, new_body)
        if op.attr_key == "thread_extent" and isinstance(op.node, tir.IterVar):
            iv = op.node
            self.analyzer.bind(
                iv.var, ir.Range.from_min_extent(tir.IntImm(iv.var.dtype, 0), op.value)
            )
            new_body = self.visit_stmt(op.body)
            return tir.AttrStmt(op.node, op.attr_key, op.value, new_body)
        return tir.AttrStmt(
            op.node,
            op.attr_key,
            self.visit_expr(op.value),
            self.visit_stmt(op.body),
        )

    def visit_for_(self, op: tir.For):
        self.analyzer.bind(op.loop_var, ir.Range.from_min_extent(op.min, op.extent))
        new_body = self.visit_stmt(op.body)
        new_extent = op.extent

        if (
            op.thread_binding is None
            and _is_static_int(op.min, 0)
            and _is_unit_step(op.step)
            and isinstance(new_body, tir.IfThenElse)
            and new_body.else_case is None
            and not _has_implicit_thread_sensitive_op(new_body)
        ):
            conjuncts = _split_and(new_body.condition)
            hoisted: list[tir.PrimExpr] = []
            remaining: list[tir.PrimExpr] = []
            clamped = False
            is_signed_extent = new_extent.dtype.startswith("int")

            for cond in conjuncts:
                if _is_pure_scalar_expr(cond) and not _uses_var(cond, op.loop_var):
                    hoisted.append(cond)
                    self.changed = True
                    continue
                if is_signed_extent and _is_pure_scalar_expr(cond):
                    bound = _match_linear_upper_bound(cond, op.loop_var)
                    if bound is not None:
                        bound = _cast_if_needed(new_extent.dtype, bound)
                        zero = tir.IntImm(new_extent.dtype, 0)
                        new_extent = self.analyzer.simplify(
                            tir.Max(zero, tir.Min(new_extent, bound))
                        )
                        clamped = True
                        self.changed = True
                        continue
                remaining.append(cond)

            if clamped:
                tight_analyzer = arith.Analyzer()
                tight_analyzer.bind(
                    op.loop_var, ir.Range.from_min_extent(op.min, new_extent)
                )
                filtered_remaining = [
                    c for c in remaining if not tight_analyzer.can_prove(c)
                ]
                if len(filtered_remaining) != len(remaining):
                    self.changed = True
                remaining = filtered_remaining

            if hoisted or clamped:
                inner_cond = _join_and(remaining)
                inner_body = (
                    tir.IfThenElse(inner_cond, new_body.then_case, None)
                    if inner_cond is not None
                    else new_body.then_case
                )
                new_for = tir.For(
                    op.loop_var,
                    op.min,
                    new_extent,
                    op.kind,
                    inner_body,
                    op.thread_binding,
                    op.annotations,
                    step=op.step,
                )
                hoisted_cond = _join_and(hoisted)
                if hoisted_cond is not None:
                    return tir.IfThenElse(hoisted_cond, new_for, None)
                return new_for

        return tir.For(
            op.loop_var,
            op.min,
            new_extent,
            op.kind,
            new_body,
            op.thread_binding,
            op.annotations,
            step=op.step,
        )


def _hoist_invariant_if_and_clamp_loops(func: tir.PrimFunc) -> tir.PrimFunc:
    cur = func
    for _ in range(5):
        mutator = _HoistAndClampMutator()
        new_body = mutator.visit_stmt(cur.body)
        if not mutator.changed:
            break
        cur = cur.with_body(new_body)
        mod = tir.transform.Simplify()(ir.IRModule.from_expr(cur))
        cur = list(mod.functions.values())[0]
    return cur


@tir.functor.mutator
class _BroadcastLoopInterchanger(PyStmtExprMutator):
    """P1: Sink small broadcast loops around a single BufferStore and reuse loaded value."""

    def __init__(self, has_non_restrict: bool = False):
        super().__init__()
        self.has_non_restrict = has_non_restrict

    def visit_for_(self, op: tir.For):
        new_body = self.visit_stmt(op.body)
        if (
            op.thread_binding is not None
            or not _is_static_int(op.min, 0)
            or not _is_unit_step(op.step)
            or not isinstance(op.extent, tir.IntImm)
            or not (2 <= op.extent.value <= 16)
            or _has_implicit_thread_sensitive_op(new_body)
        ):
            return tir.For(
                op.loop_var,
                op.min,
                op.extent,
                op.kind,
                new_body,
                op.thread_binding,
                op.annotations,
                step=op.step,
            )

        m_var = op.loop_var
        inner_loops: list[tir.For] = []
        cur = new_body
        while (
            isinstance(cur, tir.For)
            and cur.thread_binding is None
            and _is_unit_step(cur.step)
            and not _uses_var(cur.min, m_var)
            and not _uses_var(cur.extent, m_var)
        ):
            inner_loops.append(cur)
            cur = cur.body

        if not inner_loops:
            return tir.For(
                op.loop_var,
                op.min,
                op.extent,
                op.kind,
                new_body,
                op.thread_binding,
                op.annotations,
                step=op.step,
            )

        guard_cond: tir.PrimExpr | None = None
        if (
            isinstance(cur, tir.IfThenElse)
            and cur.else_case is None
            and not _uses_var(cur.condition, m_var)
        ):
            guard_cond = cur.condition
            cur = cur.then_case

        if (
            isinstance(cur, tir.BufferStore)
            and not _uses_var(cur.value, m_var)
            and not _expr_reads_buffer(cur.value, cur.buffer)
            and _is_pure_value_expr(cur.value)
            and not (self.has_non_restrict and _expr_has_buffer_load(cur.value))
            and any(isinstance(idx, tir.Var) and idx.same_as(m_var) for idx in cur.indices)
        ):
            val_var = tir.Var("reused_val", cur.value.dtype)
            inner_store = tir.BufferStore(cur.buffer, val_var, cur.indices)
            m_loop = tir.For(
                op.loop_var,
                op.min,
                op.extent,
                op.kind,
                inner_store,
                op.thread_binding,
                op.annotations,
                step=op.step,
            )
            rebuilt: tir.Stmt = tir.LetStmt(val_var, cur.value, m_loop)
            if guard_cond is not None:
                rebuilt = tir.IfThenElse(guard_cond, rebuilt, None)
            for loop in reversed(inner_loops):
                rebuilt = tir.For(
                    loop.loop_var,
                    loop.min,
                    loop.extent,
                    loop.kind,
                    rebuilt,
                    loop.thread_binding,
                    loop.annotations,
                    step=loop.step,
                )
            return rebuilt

        return tir.For(
            op.loop_var,
            op.min,
            op.extent,
            op.kind,
            new_body,
            op.thread_binding,
            op.annotations,
            step=op.step,
        )


def _match_clamped_block_extent(
    ext: tir.PrimExpr, bx: tir.Var, analyzer: arith.Analyzer
) -> tuple[int, tir.PrimExpr] | None:
    """Match Min(B, N - bx * B) or Max(0, Min(B, N - bx * B)) -> (B, N)."""
    cur = ext
    if (
        isinstance(cur, tir.Max)
        and (_is_static_int(cur.a, 0) or _is_static_int(cur.b, 0))
    ):
        cur = cur.b if _is_static_int(cur.a, 0) else cur.a
    if not isinstance(cur, tir.Min):
        return None
    if isinstance(cur.a, tir.IntImm) and cur.a.value > 0:
        B = cur.a.value
        rem = cur.b
    elif isinstance(cur.b, tir.IntImm) and cur.b.value > 0:
        B = cur.b.value
        rem = cur.a
    else:
        return None

    n_expr = analyzer.simplify(rem + bx * tir.IntImm(bx.dtype, B))
    if _uses_var(n_expr, bx):
        return None
    return (B, n_expr)


def _rewrite_linear_block_index(
    node, bx: tir.Var, B: int, ti: tir.Var, flat_var: tir.Var
):
    """Replace `bx * B + ti` / `ti + bx * B` with `flat_var` across a Stmt."""

    @tir.functor.mutator
    class _Rewriter(PyStmtExprMutator):
        def visit_add_(self, op: tir.Add):
            a = self.visit_expr(op.a)
            b = self.visit_expr(op.b)

            def _is_bx_mul_b(expr):
                if not isinstance(expr, tir.Mul):
                    return False
                return (
                    (
                        isinstance(expr.a, tir.Var)
                        and expr.a.same_as(bx)
                        and _is_static_int(expr.b, B)
                    )
                    or (
                        isinstance(expr.b, tir.Var)
                        and expr.b.same_as(bx)
                        and _is_static_int(expr.a, B)
                    )
                )

            if _is_bx_mul_b(a) and isinstance(b, tir.Var) and b.same_as(ti):
                return _cast_if_needed(op.dtype, flat_var)
            if _is_bx_mul_b(b) and isinstance(a, tir.Var) and a.same_as(ti):
                return _cast_if_needed(op.dtype, flat_var)
            return tir.Add(a, b)

    return _Rewriter().visit_stmt(node)


def _try_coalesce_block_inside_stmt(
    stmt: tir.Stmt,
    bx: tir.Var,
    grid_ext: tir.PrimExpr,
    analyzer: arith.Analyzer,
) -> tir.Stmt | None:
    """Attempt to sink `AttrStmt(bx, ...)` to its matching clamped inner loop and flatten."""
    if (
        isinstance(stmt, tir.AttrStmt)
        and stmt.attr_key == "thread_extent"
        and isinstance(stmt.node, tir.IterVar)
        and stmt.node.thread_tag.startswith("threadIdx.")
        and isinstance(stmt.value, tir.IntImm)
        and stmt.value.value >= 1
        and not _uses_var(stmt.body, stmt.node.var)
        and not _has_implicit_thread_sensitive_op(stmt.body)
        and (stmt.value.value == 1 or _stmt_contains_parallel_loop(stmt.body))
    ):
        inner = _try_coalesce_block_inside_stmt(stmt.body, bx, grid_ext, analyzer)
        if inner is not None:
            return inner
        return None

    if isinstance(stmt, tir.BlockRealize):
        if not _is_static_int(stmt.predicate, 1) or stmt.iter_values:
            return None
        inner = _try_coalesce_block_inside_stmt(stmt.block, bx, grid_ext, analyzer)
        if inner is None:
            return None
        return tir.BlockRealize(stmt.iter_values, stmt.predicate, inner)

    if isinstance(stmt, tir.Block):
        if stmt.init is not None or stmt.alloc_buffers or stmt.match_buffers:
            return None
        inner = _try_coalesce_block_inside_stmt(stmt.body, bx, grid_ext, analyzer)
        if inner is None:
            return None
        return tir.Block(
            stmt.iter_vars,
            stmt.reads,
            stmt.writes,
            stmt.name_hint,
            inner,
            stmt.init,
            stmt.alloc_buffers,
            stmt.match_buffers,
            stmt.annotations,
        )

    if (
        isinstance(stmt, tir.For)
        and stmt.thread_binding is None
        and _is_static_int(stmt.min, 0)
        and _is_unit_step(stmt.step)
    ):
        matched = _match_clamped_block_extent(stmt.extent, bx, analyzer)
        if matched is not None:
            B, n_expr = matched
            expected_grid = tir.floordiv(
                n_expr + tir.IntImm(n_expr.dtype, B - 1),
                tir.IntImm(n_expr.dtype, B),
            )
            if analyzer.can_prove_equal(grid_ext, expected_grid):
                flat_var = tir.Var(stmt.loop_var.name + "_flat", stmt.loop_var.dtype)
                rewritten_body = _rewrite_linear_block_index(
                    stmt.body, bx, B, stmt.loop_var, flat_var
                )
                if not _uses_var(rewritten_body, bx) and not _uses_var(
                    rewritten_body, stmt.loop_var
                ):
                    flat_extent = analyzer.simplify(
                        tir.Max(
                            tir.IntImm(flat_var.dtype, 0),
                            _cast_if_needed(flat_var.dtype, n_expr),
                        )
                    )
                    return tir.For(
                        flat_var,
                        tir.IntImm(flat_var.dtype, 0),
                        flat_extent,
                        tir.ForKind.SERIAL,
                        rewritten_body,
                        None,
                        stmt.annotations,
                        step=stmt.step,
                    )

        if (
            stmt.kind == tir.ForKind.PARALLEL
            and not _uses_var(stmt.min, bx)
            and not _uses_var(stmt.extent, bx)
            and not _has_implicit_thread_sensitive_op(stmt.body)
        ):
            inner = _try_coalesce_block_inside_stmt(stmt.body, bx, grid_ext, analyzer)
            if inner is not None:
                return tir.For(
                    stmt.loop_var,
                    stmt.min,
                    stmt.extent,
                    stmt.kind,
                    inner,
                    stmt.thread_binding,
                    stmt.annotations,
                    step=stmt.step,
                )

    return None


@tir.functor.mutator
class _BlockLoopCoalescer(PyStmtExprMutator):
    """P1: Coalesce clamped (blockIdx.*, inner_tile_loop) pairs into flat loops."""

    def __init__(self):
        super().__init__()
        self.analyzer = arith.Analyzer()

    def visit_attr_stmt_(self, op: tir.AttrStmt):
        if op.attr_key == "tl.assume" and isinstance(op.node, tir.PrimExpr):
            with ExitStack() as es:
                for sc in _split_and(op.node):
                    es.enter_context(self.analyzer.constraint_scope(sc))
                new_body = self.visit_stmt(op.body)
            return tir.AttrStmt(op.node, op.attr_key, op.value, new_body)

        if op.attr_key == "thread_extent" and isinstance(op.node, tir.IterVar):
            iv = op.node
            new_body = self.visit_stmt(op.body)
            if iv.thread_tag.startswith("blockIdx."):
                coalesced = _try_coalesce_block_inside_stmt(
                    new_body, iv.var, op.value, self.analyzer
                )
                if coalesced is not None:
                    return coalesced
            return tir.AttrStmt(op.node, op.attr_key, op.value, new_body)

        return tir.AttrStmt(
            op.node,
            op.attr_key,
            self.visit_expr(op.value),
            self.visit_stmt(op.body),
        )


def OptimizeForRISCV():
    """Apply RISC-V P0 and P1 TIR optimizations cleanly and soundly."""

    def pass_fn(func: tir.PrimFunc, mod, ctx):
        stage = _get_opt_stage()
        if stage == "off":
            return func

        # P0: eliminate unit thread launches.
        cur = func.with_body(_UnitLaunchEliminator().visit_stmt(func.body))

        # P1: forward copy-only local.fragment buffers before guards are folded away.
        if stage == "p1":
            cur = _eliminate_copy_only_fragments(cur)

        # P0: hoist loop-invariant guards and clamp inner tile loops.
        cur = _hoist_invariant_if_and_clamp_loops(cur)

        if stage == "p1":
            # P1: sink small broadcast loops around single stores to reuse loads.
            cur = cur.with_body(
                _BroadcastLoopInterchanger(
                    has_non_restrict=_has_non_restrict_params(cur)
                ).visit_stmt(cur.body)
            )
            # P1: coalesce clamped blockIdx + inner tile loop into flat loops.
            cur = cur.with_body(_BlockLoopCoalescer().visit_stmt(cur.body))

        return cur

    return prim_func_pass(pass_fn, opt_level=0)


__all__ = ["OptimizeForRISCV"]
