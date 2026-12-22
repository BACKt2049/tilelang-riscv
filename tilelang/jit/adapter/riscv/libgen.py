"""Helpers for MLIR -> LLVM -> RISC-V artifact generation."""

from __future__ import annotations

import os
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from tilelang.tladapter.toolchain import resolve_tool
from tilelang.tladapter.utils import Pipeline


DEFAULT_RISCV_TRIPLE = os.environ.get("TILELANG_RISCV_TRIPLE", "riscv64-unknown-linux-gnu")


_F8_EXTF_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*arith\.extf\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*(?P<src>f8E4M3FN(?:UZ)?)\s+to\s+(?P<dst>f16|bf16|f32)\s*$"
)
_F8_TRUNCF_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*arith\.truncf\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*(?P<src>f16|bf16|f32)\s+to\s+(?P<dst>f8E4M3FN(?:UZ)?)\s*$"
)
_F4_EXTF_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*arith\.extf\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*f4E2M1FN\s+to\s+f32\s*$"
)
_F4_TRUNCF_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*arith\.truncf\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*f32\s+to\s+f4E2M1FN\s*$"
)
_F4_CONSTANT_RE = re.compile(
    r"^(?P<prefix>\s*%[\w\d_.$-]+\s*=\s*arith\.constant\s+)"
    r"(?P<value>\S+)\s*:\s*f4E2M1FN\s*$"
)
_MATH_COPYSIGN_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*math\.copysign\s+"
    r"(?P<magnitude>%[\w\d_.$-]+)\s*,\s*(?P<sign>%[\w\d_.$-]+)\s*:\s*"
    r"(?P<dtype>f32|f64)\s*$"
)
_MATH_CTPOP_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*math\.ctpop\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*(?P<dtype>i8|i16|i32|i64)\s*$"
)


def _f8_helper_suffix(dtype: str) -> str:
    return dtype.lower()


def _ssa_suffix(value: str, suffix: str) -> str:
    base = value[1:] if value.startswith("%") else value
    base = base.replace(".", "_").replace("$", "_").replace("-", "_")
    return f"%{suffix}_{base}"


def _legalize_low_precision_conversions_for_riscv(mlir_source: str) -> str:
    """Lower MLIR FP8 convert ops to explicit byte-level helper calls.

    The LLVM dialect lowers FP8 memrefs to byte storage on the RISC-V host path, but
    upstream MLIR does not legalize bare arith.extf/truncf for these FP8 types to
    LLVM. Keep FP8 storage in MLIR and only replace scalar conversions.
    """

    helper_decls: set[str] = set()
    rewritten: list[str] = []
    for line in mlir_source.splitlines():
        f4_constant = _F4_CONSTANT_RE.match(line)
        if f4_constant:
            literal = f4_constant.group("value")
            if literal.startswith("0x"):
                bits = int(literal, 16)
            else:
                value = float(literal)
                magnitude = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0).index(abs(value))
                bits = magnitude | (8 if math.copysign(1.0, value) < 0 else 0)
            rewritten.append(f"{f4_constant.group('prefix')}{bits} : i8")
            continue
        ext_match = _F8_EXTF_RE.match(line)
        if ext_match:
            indent = ext_match.group("indent")
            result = ext_match.group("result")
            value = ext_match.group("value")
            src = ext_match.group("src")
            dst = ext_match.group("dst")
            suffix = _f8_helper_suffix(src)
            bits = _ssa_suffix(result, "bits")
            helper = f"tilelang_riscv_{suffix}_to_f32"
            helper_decls.add(f"  func.func private @{helper}(i8) -> f32")
            rewritten.append(f"{indent}{bits} = arith.bitcast {value} : {src} to i8")
            decoded = result if dst == "f32" else _ssa_suffix(result, "decoded_f32")
            rewritten.append(f"{indent}{decoded} = func.call @{helper}({bits}) : (i8) -> f32")
            if dst != "f32":
                rewritten.append(f"{indent}{result} = arith.truncf {decoded} : f32 to {dst}")
            continue

        trunc_match = _F8_TRUNCF_RE.match(line)
        if trunc_match:
            indent = trunc_match.group("indent")
            result = trunc_match.group("result")
            value = trunc_match.group("value")
            src = trunc_match.group("src")
            dst = trunc_match.group("dst")
            suffix = _f8_helper_suffix(dst)
            bits = _ssa_suffix(result, "bits")
            helper = f"tilelang_riscv_f32_to_{suffix}"
            helper_decls.add(f"  func.func private @{helper}(f32) -> i8")
            if src != "f32":
                # FP16/BF16 values widen exactly; only the FP8 helper rounds.
                widened = _ssa_suffix(result, "widened_f32")
                rewritten.append(f"{indent}{widened} = arith.extf {value} : {src} to f32")
                value = widened
            rewritten.append(f"{indent}{bits} = func.call @{helper}({value}) : (f32) -> i8")
            rewritten.append(f"{indent}{result} = arith.bitcast {bits} : i8 to {dst}")
            continue

        f4_ext_match = _F4_EXTF_RE.match(line)
        if f4_ext_match:
            indent = f4_ext_match.group("indent")
            result = f4_ext_match.group("result")
            value = f4_ext_match.group("value")
            helper = "tilelang_riscv_f4e2m1fn_to_f32"
            helper_decls.add(f"  func.func private @{helper}(i8) -> f32")
            rewritten.append(f"{indent}{result} = func.call @{helper}({value}) : (i8) -> f32")
            continue

        f4_trunc_match = _F4_TRUNCF_RE.match(line)
        if f4_trunc_match:
            indent = f4_trunc_match.group("indent")
            result = f4_trunc_match.group("result")
            value = f4_trunc_match.group("value")
            helper = "tilelang_riscv_f32_to_f4e2m1fn"
            helper_decls.add(f"  func.func private @{helper}(f32) -> i8")
            rewritten.append(f"{indent}{result} = func.call @{helper}({value}) : (f32) -> i8")
            continue

        rewritten.append(line)

    output: list[str] = []
    inserted = False
    for line in rewritten:
        output.append(line)
        if not inserted and line.strip() == "module {":
            output.extend(sorted(helper_decls))
            inserted = True
    if not inserted:
        output = sorted(helper_decls) + output
    return ("\n".join(output) + ("\n" if mlir_source.endswith("\n") else "")).replace("f4E2M1FN", "i8")


def _legalize_unsupported_math_ops_for_riscv(mlir_source: str) -> str:
    """Expand scalar math ops not covered by this MLIR toolchain's conversions."""

    rewritten: list[str] = []
    for line in mlir_source.splitlines():
        copysign_match = _MATH_COPYSIGN_RE.match(line)
        if copysign_match:
            indent = copysign_match.group("indent")
            result = copysign_match.group("result")
            magnitude = copysign_match.group("magnitude")
            sign = copysign_match.group("sign")
            dtype = copysign_match.group("dtype")
            integer_dtype = "i32" if dtype == "f32" else "i64"
            abs_mask = 2 ** (int(integer_dtype[1:]) - 1) - 1
            sign_mask = -(2 ** (int(integer_dtype[1:]) - 1))
            magnitude_bits = _ssa_suffix(result, "copysign_magnitude_bits")
            sign_bits = _ssa_suffix(result, "copysign_sign_bits")
            abs_mask_value = _ssa_suffix(result, "copysign_abs_mask")
            sign_mask_value = _ssa_suffix(result, "copysign_sign_mask")
            absolute_bits = _ssa_suffix(result, "copysign_absolute_bits")
            signed_bits = _ssa_suffix(result, "copysign_signed_bits")
            combined_bits = _ssa_suffix(result, "copysign_combined_bits")
            rewritten.extend(
                [
                    f"{indent}{magnitude_bits} = arith.bitcast {magnitude} : {dtype} to {integer_dtype}",
                    f"{indent}{sign_bits} = arith.bitcast {sign} : {dtype} to {integer_dtype}",
                    f"{indent}{abs_mask_value} = arith.constant {abs_mask} : {integer_dtype}",
                    f"{indent}{sign_mask_value} = arith.constant {sign_mask} : {integer_dtype}",
                    f"{indent}{absolute_bits} = arith.andi {magnitude_bits}, {abs_mask_value} : {integer_dtype}",
                    f"{indent}{signed_bits} = arith.andi {sign_bits}, {sign_mask_value} : {integer_dtype}",
                    f"{indent}{combined_bits} = arith.ori {absolute_bits}, {signed_bits} : {integer_dtype}",
                    f"{indent}{result} = arith.bitcast {combined_bits} : {integer_dtype} to {dtype}",
                ]
            )
            continue

        ctpop_match = _MATH_CTPOP_RE.match(line)
        if ctpop_match:
            indent = ctpop_match.group("indent")
            result = ctpop_match.group("result")
            value = ctpop_match.group("value")
            dtype = ctpop_match.group("dtype")
            width = int(dtype[1:])
            masks = {
                "pair": int("55" * (width // 8), 16),
                "quad": int("33" * (width // 8), 16),
                "nibble": int("0f" * (width // 8), 16),
            }
            pair_mask = _ssa_suffix(result, "ctpop_pair_mask")
            pair_shift_amount = _ssa_suffix(result, "ctpop_pair_shift_amount")
            pair_shift = _ssa_suffix(result, "ctpop_pair_shift")
            pair_bits = _ssa_suffix(result, "ctpop_pair_bits")
            pair_sum = _ssa_suffix(result, "ctpop_pair_sum")
            quad_mask = _ssa_suffix(result, "ctpop_quad_mask")
            quad_low = _ssa_suffix(result, "ctpop_quad_low")
            quad_shift_amount = _ssa_suffix(result, "ctpop_quad_shift_amount")
            quad_shift = _ssa_suffix(result, "ctpop_quad_shift")
            quad_high = _ssa_suffix(result, "ctpop_quad_high")
            quad_sum = _ssa_suffix(result, "ctpop_quad_sum")
            nibble_shift_amount = _ssa_suffix(result, "ctpop_nibble_shift_amount")
            nibble_shift = _ssa_suffix(result, "ctpop_nibble_shift")
            nibble_sum = _ssa_suffix(result, "ctpop_nibble_sum")
            nibble_mask = _ssa_suffix(result, "ctpop_nibble_mask")
            current = _ssa_suffix(result, "ctpop_nibbles")
            rewritten.extend(
                [
                    f"{indent}{pair_mask} = arith.constant {masks['pair']} : {dtype}",
                    f"{indent}{pair_shift_amount} = arith.constant 1 : {dtype}",
                    f"{indent}{pair_shift} = arith.shrui {value}, {pair_shift_amount} : {dtype}",
                    f"{indent}{pair_bits} = arith.andi {pair_shift}, {pair_mask} : {dtype}",
                    f"{indent}{pair_sum} = arith.subi {value}, {pair_bits} : {dtype}",
                    f"{indent}{quad_mask} = arith.constant {masks['quad']} : {dtype}",
                    f"{indent}{quad_low} = arith.andi {pair_sum}, {quad_mask} : {dtype}",
                    f"{indent}{quad_shift_amount} = arith.constant 2 : {dtype}",
                    f"{indent}{quad_shift} = arith.shrui {pair_sum}, {quad_shift_amount} : {dtype}",
                    f"{indent}{quad_high} = arith.andi {quad_shift}, {quad_mask} : {dtype}",
                    f"{indent}{quad_sum} = arith.addi {quad_low}, {quad_high} : {dtype}",
                    f"{indent}{nibble_shift_amount} = arith.constant 4 : {dtype}",
                    f"{indent}{nibble_shift} = arith.shrui {quad_sum}, {nibble_shift_amount} : {dtype}",
                    f"{indent}{nibble_sum} = arith.addi {quad_sum}, {nibble_shift} : {dtype}",
                    f"{indent}{nibble_mask} = arith.constant {masks['nibble']} : {dtype}",
                    f"{indent}{current} = arith.andi {nibble_sum}, {nibble_mask} : {dtype}",
                ]
            )
            for shift in (8, 16, 32):
                if shift >= width:
                    continue
                shift_amount = _ssa_suffix(result, f"ctpop_shift_amount_{shift}")
                shifted = _ssa_suffix(result, f"ctpop_shift_{shift}")
                summed = _ssa_suffix(result, f"ctpop_sum_{shift}")
                rewritten.append(f"{indent}{shift_amount} = arith.constant {shift} : {dtype}")
                rewritten.append(f"{indent}{shifted} = arith.shrui {current}, {shift_amount} : {dtype}")
                rewritten.append(f"{indent}{summed} = arith.addi {current}, {shifted} : {dtype}")
                current = summed
            final_mask = _ssa_suffix(result, "ctpop_final_mask")
            rewritten.append(f"{indent}{final_mask} = arith.constant {2 * width - 1} : {dtype}")
            rewritten.append(f"{indent}{result} = arith.andi {current}, {final_mask} : {dtype}")
            continue

        rewritten.append(line)

    return "\n".join(rewritten) + ("\n" if mlir_source.endswith("\n") else "")


def _extract_mlir_source(value: Any) -> str:
    if isinstance(value, str):
        return value

    inspect_source = getattr(value, "inspect_source", None)
    if callable(inspect_source):
        return inspect_source()

    rt_mod = getattr(value, "rt_mod", None)
    if rt_mod is not None and hasattr(rt_mod, "inspect_source"):
        return rt_mod.inspect_source()

    kernel_source = getattr(value, "kernel_source", None)
    if isinstance(kernel_source, str):
        return kernel_source

    raise TypeError(f"Cannot extract MLIR source from value of type {type(value)}")


def _write_text_if_requested(text: str, path: str | os.PathLike[str] | None) -> str:
    if path is not None:
        Path(path).write_text(text)
    return text


def _run_checked(cmd: list[str], *, input_text: str | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        input=input_text,
        text=input_text is not None,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        message = proc.stderr.strip() or proc.stdout.strip() or "unknown tool failure"
        raise RuntimeError(f"`{' '.join(cmd)}` failed: {message}")
    return proc


_PRE_LOW_PRECISION_LEGALIZATION_PASSES = (
    "canonicalize",
    "cse",
    "func.func(convert-linalg-to-loops)",
    "canonicalize",
    "cse",
)

_POST_LOW_PRECISION_LEGALIZATION_PASSES = (
    "convert-scf-to-cf",
    "expand-strided-metadata",
    "lower-affine",
    "finalize-memref-to-llvm",
    "arith-expand{include-f4e2m1=true}",
    "convert-math-to-libm",
    "convert-math-to-llvm",
    "convert-arith-to-llvm",
    "convert-func-to-llvm",
    "convert-cf-to-llvm",
    "reconcile-unrealized-casts",
)


def _build_pipeline(pass_names: tuple[str, ...]) -> Pipeline:
    pipeline = Pipeline()
    for pass_name in pass_names:
        pipeline.add(pass_name)
    return pipeline


def build_debug_pipeline() -> Pipeline:
    return _build_pipeline(_PRE_LOW_PRECISION_LEGALIZATION_PASSES + _POST_LOW_PRECISION_LEGALIZATION_PASSES)


def lower_to_llvm_dialect_mlir(value: Any, *, pipeline: Pipeline | None = None) -> str:
    mlir_source = _extract_mlir_source(value)
    if pipeline is not None:
        mlir_source = _legalize_low_precision_conversions_for_riscv(mlir_source)
        mlir_source = _legalize_unsupported_math_ops_for_riscv(mlir_source)
        return pipeline.run(mlir_source)

    # Linalg lowering materializes the scalar FP8 extension operations used by
    # mixed-precision matmul. Legalize those operations only after they exist,
    # then continue with the LLVM conversion passes.
    mlir_source = _build_pipeline(_PRE_LOW_PRECISION_LEGALIZATION_PASSES).run(mlir_source)
    mlir_source = _legalize_low_precision_conversions_for_riscv(mlir_source)
    mlir_source = _legalize_unsupported_math_ops_for_riscv(mlir_source)
    return _build_pipeline(_POST_LOW_PRECISION_LEGALIZATION_PASSES).run(mlir_source)


def emit_mlir(value: Any, path: str | os.PathLike[str] | None = None) -> str:
    return _write_text_if_requested(_extract_mlir_source(value), path)



def _split_llvm_top_level(text: str, delimiter: str = ",") -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    pairs = {"<": ">", "(": ")", "[": "]", "{": "}"}
    closers = set(pairs.values())
    for ch in text:
        if ch in pairs:
            depth += 1
        elif ch in closers:
            depth -= 1
        if ch == delimiter and depth == 0:
            piece = "".join(current).strip()
            if piece:
                parts.append(piece)
            current = []
            continue
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        if text[idx] == "(":
            depth += 1
        elif text[idx] == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


_LLVM_SSA_RE = re.compile(r"(?<![\w\d_.$-])(%[\w\d_.$-]+)(?![\w\d_.$-])")
_LLVM_DEFINE_RE = re.compile(r"^\s*define\b.*@[^\s(]+\(")
_LLVM_LOAD_BFLOAT_RE = re.compile(
    r"^(?P<indent>\s*)(?P<var>%[\w\d_.$-]+)\s*=\s*load\s+bfloat\s*,\s*(?P<rest>ptr\s+.+)$"
)
_LLVM_STORE_BFLOAT_RE = re.compile(
    r"^(?P<indent>\s*)store\s+bfloat\s+(?P<val>%[\w\d_.$-]+)\s*,\s*(?P<rest>ptr\s+.+)$"
)


def _iter_llvm_functions(lines: list[str]):
    """Yield (start_idx, end_idx_inclusive) for each `define ... { ... }` block."""
    i = 0
    n = len(lines)
    while i < n:
        if _LLVM_DEFINE_RE.match(lines[i]) and "{" in lines[i]:
            start = i
            j = i + 1
            while j < n and lines[j].strip() != "}":
                j += 1
            if j < n:
                yield start, j
                i = j + 1
                continue
        i += 1


def _annotate_llvm_memref_ptr_attrs(
    llvm_ir: str,
    *,
    non_restrict_params: set[str] | None = None,
) -> str:
    """Annotate MLIR-lowered memref aligned pointer args with `noalias`/`readonly`."""
    if os.environ.get("TILELANG_RISCV_DISABLE_NOALIAS", "") == "1":
        return llvm_ir

    lines = llvm_ir.splitlines()
    for fn_start, fn_end in _iter_llvm_functions(lines):
        header = lines[fn_start]
        open_idx = header.find("(")
        close_idx = _find_matching_paren(header, open_idx) if open_idx != -1 else -1
        if open_idx == -1 or close_idx == -1:
            continue

        params_str = header[open_idx + 1 : close_idx]
        raw_params = _split_llvm_top_level(params_str)
        ptr_params: dict[int, tuple[list[str], str]] = {}
        ptr_roots: dict[str, set[str]] = {}
        for idx, raw in enumerate(raw_params):
            tokens = raw.split()
            if len(tokens) >= 2 and tokens[0] == "ptr" and tokens[-1].startswith("%"):
                var_name = tokens[-1]
                ptr_params[idx] = (tokens, var_name)
                ptr_roots[var_name] = {var_name}

        if not ptr_params:
            continue

        body_lines = lines[fn_start + 1 : fn_end]
        agg_slot_roots: dict[tuple[str, int], set[str]] = {}

        # Propagate pointer roots across memref aggregate builders and pointer arithmetic.
        for _ in range(8):
            changed = False
            for line in body_lines:
                stripped = line.strip()
                if not stripped or stripped.startswith(";"):
                    continue
                if "= insertvalue " in stripped:
                    lhs, rhs = stripped.split("=", 1)
                    dst = lhs.strip()
                    parts = _split_llvm_top_level(rhs.strip()[len("insertvalue ") :])
                    if len(parts) >= 3 and parts[2].isdigit():
                        agg_tok = parts[0].split()[-1]
                        val_parts = parts[1].split()
                        field_idx = int(parts[2])
                        for slot in (0, 1):
                            if (agg_tok, slot) in agg_slot_roots and slot != field_idx:
                                before = len(agg_slot_roots.get((dst, slot), set()))
                                agg_slot_roots.setdefault((dst, slot), set()).update(
                                    agg_slot_roots[(agg_tok, slot)]
                                )
                                changed |= len(agg_slot_roots[(dst, slot)]) != before
                        if field_idx in (0, 1) and len(val_parts) >= 2 and val_parts[0] == "ptr":
                            v = val_parts[-1]
                            if v in ptr_roots:
                                before = len(agg_slot_roots.get((dst, field_idx), set()))
                                agg_slot_roots.setdefault((dst, field_idx), set()).update(ptr_roots[v])
                                changed |= len(agg_slot_roots[(dst, field_idx)]) != before
                elif "= extractvalue " in stripped:
                    lhs, rhs = stripped.split("=", 1)
                    dst = lhs.strip()
                    parts = _split_llvm_top_level(rhs.strip()[len("extractvalue ") :])
                    if len(parts) == 2 and parts[1].isdigit():
                        agg_tok = parts[0].split()[-1]
                        field_idx = int(parts[1])
                        if (agg_tok, field_idx) in agg_slot_roots:
                            before = len(ptr_roots.get(dst, set()))
                            ptr_roots.setdefault(dst, set()).update(agg_slot_roots[(agg_tok, field_idx)])
                            changed |= len(ptr_roots[dst]) != before
                elif "= getelementptr " in stripped:
                    lhs, rhs = stripped.split("=", 1)
                    dst = lhs.strip()
                    parts = _split_llvm_top_level(rhs.strip()[len("getelementptr ") :])
                    for part in parts[1:]:
                        toks = part.split()
                        if len(toks) >= 2 and toks[0] == "ptr" and toks[1] in ptr_roots:
                            before = len(ptr_roots.get(dst, set()))
                            ptr_roots.setdefault(dst, set()).update(ptr_roots[toks[1]])
                            changed |= len(ptr_roots[dst]) != before
                            break
                elif "= bitcast ptr " in stripped or "= addrspacecast ptr " in stripped:
                    m_cast = re.match(
                        r"^(%[\w\d_.$-]+)\s*=\s*(?:bitcast|addrspacecast)\s+ptr\s+(%[\w\d_.$-]+)\s+to\s+ptr\b",
                        stripped,
                    )
                    if m_cast:
                        dst, src_v = m_cast.group(1), m_cast.group(2)
                        if src_v in ptr_roots:
                            before = len(ptr_roots.get(dst, set()))
                            ptr_roots.setdefault(dst, set()).update(ptr_roots[src_v])
                            changed |= len(ptr_roots[dst]) != before
                elif "= phi ptr " in stripped:
                    lhs, rhs = stripped.split("=", 1)
                    dst = lhs.strip()
                    for inc in re.findall(r"\[\s*(%[\w\d_.$-]+)\s*,", rhs):
                        if inc in ptr_roots:
                            before = len(ptr_roots.get(dst, set()))
                            ptr_roots.setdefault(dst, set()).update(ptr_roots[inc])
                            changed |= len(ptr_roots[dst]) != before
                elif "= select " in stripped and ", ptr " in stripped:
                    lhs, rhs = stripped.split("=", 1)
                    dst = lhs.strip()
                    for inc in re.findall(r"\bptr\s+(%[\w\d_.$-]+)", rhs):
                        if inc in ptr_roots:
                            before = len(ptr_roots.get(dst, set()))
                            ptr_roots.setdefault(dst, set()).update(ptr_roots[inc])
                            changed |= len(ptr_roots[dst]) != before
            if not changed:
                break

        def _agg_roots(tok: str) -> set[str]:
            return agg_slot_roots.get((tok, 0), set()) | agg_slot_roots.get((tok, 1), set())

        sibling_pairs: set[tuple[str, str]] = set()
        for (agg_tok, slot), r0 in agg_slot_roots.items():
            if slot != 0:
                continue
            r1 = agg_slot_roots.get((agg_tok, 1), set())
            if r0 and r1 and r0.isdisjoint(r1):
                for a in r0:
                    for b in r1:
                        sibling_pairs.add((a, b))

        used_roots: set[str] = set()
        written_roots: set[str] = set()
        escaped_noalias_roots: set[str] = set()
        allow_noalias = not bool(non_restrict_params)

        for line in body_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith(";"):
                continue
            if "inttoptr" in stripped or "ptrtoint" in stripped:
                allow_noalias = False

            if stripped.startswith("store "):
                parts = _split_llvm_top_level(stripped[len("store ") :])
                if len(parts) >= 2:
                    val_toks = parts[0].split()
                    addr_toks = parts[1].split()
                    if len(addr_toks) >= 2 and addr_toks[0] == "ptr" and addr_toks[1] in ptr_roots:
                        roots = ptr_roots[addr_toks[1]]
                        used_roots.update(roots)
                        written_roots.update(roots)
                    if val_toks:
                        val_ssa = val_toks[-1]
                        val_roots = set()
                        if len(val_toks) >= 2 and val_toks[0] == "ptr" and val_ssa in ptr_roots:
                            val_roots.update(ptr_roots[val_ssa])
                        val_roots.update(_agg_roots(val_ssa))
                        if val_roots:
                            used_roots.update(val_roots)
                            written_roots.update(val_roots)
                            escaped_noalias_roots.update(val_roots)
                continue

            if "= load " in stripped:
                _, rhs = stripped.split("=", 1)
                parts = _split_llvm_top_level(rhs.strip())
                if len(parts) >= 2:
                    addr_toks = parts[1].split()
                    if len(addr_toks) >= 2 and addr_toks[0] == "ptr" and addr_toks[1] in ptr_roots:
                        used_roots.update(ptr_roots[addr_toks[1]])
                continue

            # Ignore pure non-dereferencing pointer/aggregate operations.
            if any(
                op in stripped
                for op in (
                    "= insertvalue ",
                    "= extractvalue ",
                    "= getelementptr ",
                    "= bitcast ",
                    "= addrspacecast ",
                    "= phi ",
                    "= select ",
                )
            ):
                continue

            # Conservatively mark calls, atomics, ptrtoint, etc. (including aggregate memref args).
            for m_ssa in _LLVM_SSA_RE.finditer(stripped):
                tok = m_ssa.group(1)
                roots = ptr_roots.get(tok, set()) | _agg_roots(tok)
                if roots:
                    used_roots.update(roots)
                    written_roots.update(roots)
                    escaped_noalias_roots.update(roots)

        # Two pointer slots from the same MemRef descriptor alias the same allocation.
        for a, b in sibling_pairs:
            if a in used_roots and b in used_roots:
                escaped_noalias_roots.add(a)
                escaped_noalias_roots.add(b)

        for idx, (tokens, var_name) in ptr_params.items():
            if var_name not in used_roots:
                continue
            attrs = tokens[1:-1]
            if allow_noalias and var_name not in escaped_noalias_roots and "noalias" not in attrs:
                attrs.append("noalias")
            if var_name not in written_roots and "readonly" not in attrs:
                attrs.append("readonly")
            raw_params[idx] = " ".join(["ptr", *attrs, var_name])

        lines[fn_start] = f"{header[: open_idx + 1]}{', '.join(raw_params)}{header[close_idx:]}"

    return "\n".join(lines) + ("\n" if llvm_ir.endswith("\n") else "")


def _rewrite_pure_bfloat_copies_to_i16(llvm_ir: str) -> str:
    """Rewrite pure bfloat load->store copies to i16 bit copies to avoid soft-fp bitcasts."""
    if os.environ.get("TILELANG_RISCV_DISABLE_BF16_BITCOPY", "") == "1":
        return llvm_ir

    lines = llvm_ir.splitlines()
    for fn_start, fn_end in _iter_llvm_functions(lines):
        ssa_lines: dict[str, list[int]] = {}
        bfloat_loads: list[tuple[int, str]] = []
        for idx in range(fn_start + 1, fn_end):
            line = lines[idx]
            for m_ssa in _LLVM_SSA_RE.finditer(line):
                ssa_lines.setdefault(m_ssa.group(1), []).append(idx)
            m_load = _LLVM_LOAD_BFLOAT_RE.match(line)
            if m_load:
                bfloat_loads.append((idx, m_load.group("var")))

        for def_idx, var_name in bfloat_loads:
            occ_lines = ssa_lines.get(var_name, [])
            if len(occ_lines) < 2 or occ_lines.count(def_idx) != 1:
                continue
            use_indices = [idx for idx in occ_lines if idx != def_idx]
            if not use_indices:
                continue
            all_pure_stores = True
            for u_idx in use_indices:
                m_store = _LLVM_STORE_BFLOAT_RE.match(lines[u_idx])
                if not m_store or m_store.group("val") != var_name or use_indices.count(u_idx) != 1:
                    all_pure_stores = False
                    break
            if not all_pure_stores:
                continue

            m_def = _LLVM_LOAD_BFLOAT_RE.match(lines[def_idx])
            assert m_def is not None
            lines[def_idx] = f"{m_def.group('indent')}{var_name} = load i16, {m_def.group('rest')}"
            for u_idx in use_indices:
                m_st = _LLVM_STORE_BFLOAT_RE.match(lines[u_idx])
                assert m_st is not None
                lines[u_idx] = f"{m_st.group('indent')}store i16 {var_name}, {m_st.group('rest')}"

    return "\n".join(lines) + ("\n" if llvm_ir.endswith("\n") else "")


def _resolve_llvm_opt_level(opt_level: str | None = None) -> str:
    level = (
        os.environ.get("TILELANG_RISCV_LLVM_OPT_LEVEL", "2")
        if opt_level is None
        else str(opt_level)
    ).strip().lower()
    if level in {"off", "none", ""}:
        return "0"
    if level not in {"0", "1", "2", "3", "s", "z"}:
        raise ValueError(f"Unsupported TILELANG_RISCV_LLVM_OPT_LEVEL: {level!r}")
    return level


_LLVM_ANY_LOAD_RE = re.compile(r"^\s*(?P<var>%[\w\d_.$-]+)\s*=\s*load\s+")
_LLVM_ANY_STORE_RE = re.compile(r"^\s*store\s+\S+\s+(?P<val>%[\w\d_.$-]+)\s*,\s*ptr\s+")
_LLVM_ATTR_DEF_RE = re.compile(r"^attributes\s+#(?P<id>\d+)\s*=\s*\{(?P<body>.*)\}\s*$")


def _mark_broadcast_no_builtin_memcpy(llvm_ir: str) -> str:
    """Protect broadcast-reuse loads (reused across >=2 stores or an inner loop) from memcpy splitting."""
    lines = llvm_ir.splitlines()
    existing_attrs: dict[int, str] = {}
    max_attr_id = -1
    for line in lines:
        m_attr = _LLVM_ATTR_DEF_RE.match(line)
        if m_attr:
            attr_id = int(m_attr.group("id"))
            existing_attrs[attr_id] = m_attr.group("body").strip()
            if attr_id > max_attr_id:
                max_attr_id = attr_id

    extra_attr_defs: list[str] = []
    for fn_start, fn_end in _iter_llvm_functions(lines):
        load_blocks: dict[str, int] = {}
        store_counts: dict[str, int] = {}
        cross_block_store = False
        block_id = 0
        for idx in range(fn_start + 1, fn_end):
            line = lines[idx]
            stripped = line.strip()
            if stripped and not stripped.startswith(";") and (
                stripped.endswith(":") or re.match(r"^\d+:\s*(;.*)?$", stripped)
            ):
                block_id += 1
                continue
            m_load = _LLVM_ANY_LOAD_RE.match(line)
            if m_load:
                load_blocks[m_load.group("var")] = block_id
            m_store = _LLVM_ANY_STORE_RE.match(line)
            if m_store:
                val = m_store.group("val")
                store_counts[val] = store_counts.get(val, 0) + 1
                if val in load_blocks and load_blocks[val] != block_id:
                    cross_block_store = True

        if not cross_block_store and not any(
            store_counts.get(v, 0) >= 2 for v in load_blocks
        ):
            continue

        header = lines[fn_start]
        if '"no-builtin-memcpy"' in header:
            continue
        open_idx = header.find("(")
        close_idx = _find_matching_paren(header, open_idx) if open_idx != -1 else -1
        if close_idx == -1:
            continue
        prefix = header[: close_idx + 1]
        suffix = header[close_idx + 1 :]
        brace_idx = suffix.rfind("{")
        if brace_idx == -1:
            continue
        between = suffix[:brace_idx]
        tail = suffix[brace_idx:]

        m_grp = re.search(r"#(\d+)\b", between)
        if m_grp:
            old_id = int(m_grp.group(1))
            old_body = existing_attrs.get(old_id, "")
            if '"no-builtin-memcpy"' in old_body:
                continue
            max_attr_id += 1
            new_body = f'{old_body} "no-builtin-memcpy"'.strip()
            extra_attr_defs.append(f"attributes #{max_attr_id} = {{ {new_body} }}")
            new_between = between[: m_grp.start()] + f"#{max_attr_id}" + between[m_grp.end() :]
            lines[fn_start] = prefix + new_between + tail
        else:
            max_attr_id += 1
            extra_attr_defs.append(f'attributes #{max_attr_id} = {{ "no-builtin-memcpy" }}')
            bang_idx = between.find("!")
            if bang_idx != -1:
                new_between = between[:bang_idx].rstrip() + f" #{max_attr_id} " + between[bang_idx:]
            else:
                new_between = between.rstrip() + f" #{max_attr_id} "
            lines[fn_start] = prefix + new_between + tail

    if extra_attr_defs:
        lines.extend(extra_attr_defs)
    return "\n".join(lines) + ("\n" if llvm_ir.endswith("\n") else "")


def _optimize_llvm_ir(
    llvm_ir: str,
    *,
    opt_level: str | None = None,
    triple: str = DEFAULT_RISCV_TRIPLE,
    mattr: str | None = None,
) -> str:
    """Run LLVM `opt -O<level>` middle-end passes when available and enabled."""
    level = _resolve_llvm_opt_level(opt_level)
    if level == "0":
        return llvm_ir
    opt_tool = resolve_tool("opt", required=False)
    if opt_tool is None:
        return llvm_ir
    prepared = _mark_broadcast_no_builtin_memcpy(llvm_ir)
    cmd = [str(opt_tool), f"-mtriple={triple}"]
    resolved_mattr = os.environ.get("TILELANG_RISCV_MATTR") if mattr is None else mattr
    if resolved_mattr:
        cmd.append(f"-mattr={resolved_mattr}")
    cmd.extend([f"-O{level}", "-S"])
    return _run_checked(cmd, input_text=prepared).stdout


def emit_llvm_ir(
    value: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    pipeline: Pipeline | None = None,
    non_restrict_params: set[str] | None = None,
    opt_level: str | None = None,
    triple: str = DEFAULT_RISCV_TRIPLE,
    mattr: str | None = None,
) -> str:
    llvm_dialect_mlir = lower_to_llvm_dialect_mlir(value, pipeline=pipeline)
    proc = _run_checked([str(resolve_tool("mlir-translate")), "--mlir-to-llvmir"], input_text=llvm_dialect_mlir)
    llvm_ir = _annotate_llvm_memref_ptr_attrs(proc.stdout, non_restrict_params=non_restrict_params)
    llvm_ir = _rewrite_pure_bfloat_copies_to_i16(llvm_ir)
    llvm_ir = _optimize_llvm_ir(llvm_ir, opt_level=opt_level, triple=triple, mattr=mattr)
    return _write_text_if_requested(llvm_ir, path)


def _emit_llc_artifact(
    value: Any,
    *,
    filetype: str,
    triple: str = DEFAULT_RISCV_TRIPLE,
    path: str | os.PathLike[str] | None = None,
    pipeline: Pipeline | None = None,
    non_restrict_params: set[str] | None = None,
    opt_level: str | None = None,
    mattr: str | None = None,
) -> bytes | str:
    llvm_ir = emit_llvm_ir(
        value,
        pipeline=pipeline,
        non_restrict_params=non_restrict_params,
        opt_level=opt_level,
        triple=triple,
        mattr=mattr,
    )
    resolved_opt = _resolve_llvm_opt_level(opt_level)
    llc_opt = "2" if resolved_opt in {"s", "z"} else resolved_opt
    resolved_mattr = os.environ.get("TILELANG_RISCV_MATTR") if mattr is None else mattr
    with tempfile.TemporaryDirectory(prefix="tilelang-riscv-") as temp_dir:
        temp_dir_path = Path(temp_dir)
        ll_path = temp_dir_path / "kernel.ll"
        out_path = temp_dir_path / f"kernel.{'s' if filetype == 'asm' else 'o'}"
        ll_path.write_text(llvm_ir)
        llc_cmd = [
            str(resolve_tool("llc")),
            f"-mtriple={triple}",
            f"-O{llc_opt}",
        ]
        if resolved_mattr:
            llc_cmd.append(f"-mattr={resolved_mattr}")
        llc_cmd.extend([f"-filetype={filetype}", str(ll_path), "-o", str(out_path)])
        _run_checked(llc_cmd)
        if filetype == "asm":
            text = out_path.read_text()
            if path is not None:
                Path(path).write_text(text)
            return text
        data = out_path.read_bytes()
        if path is not None:
            Path(path).write_bytes(data)
        return data


def emit_asm(
    value: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    triple: str = DEFAULT_RISCV_TRIPLE,
    pipeline: Pipeline | None = None,
    non_restrict_params: set[str] | None = None,
    opt_level: str | None = None,
) -> str:
    return _emit_llc_artifact(
        value,
        filetype="asm",
        triple=triple,
        path=path,
        pipeline=pipeline,
        non_restrict_params=non_restrict_params,
        opt_level=opt_level,
    )


def emit_object(
    value: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    triple: str = DEFAULT_RISCV_TRIPLE,
    pipeline: Pipeline | None = None,
    non_restrict_params: set[str] | None = None,
    opt_level: str | None = None,
) -> bytes:
    return _emit_llc_artifact(
        value,
        filetype="obj",
        triple=triple,
        path=path,
        pipeline=pipeline,
        non_restrict_params=non_restrict_params,
        opt_level=opt_level,
    )


__all__ = [
    "DEFAULT_RISCV_TRIPLE",
    "build_debug_pipeline",
    "emit_asm",
    "emit_llvm_ir",
    "emit_mlir",
    "emit_object",
    "lower_to_llvm_dialect_mlir",
]
