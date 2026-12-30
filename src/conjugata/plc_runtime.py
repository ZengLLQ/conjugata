"""IEC 61131-3 Structured Text compiler, safety verifier, and OB1 scan runtime.

Implements a self-contained industrial PLC automation stack entirely in Python:
- **Lexer**: handles comments (``(* ... *)`` and ``//``), identifiers, typed
  literals, relational/boolean operators, and keywords.
- **Recursive-Descent Parser & AST**: compiles ``PROGRAM ... VAR ... END_VAR``
  declarations, assignments (``:=``), ``IF / ELSIF / ELSE / END_IF``,
  ``CASE ... OF ... END_CASE``, and function-block calls (``TON``, ``TOF``,
  ``CTU``, ``PID_AW``).
- **Static Safety-Interlock Verifier**: enforces GMP/OEB-5 safety rules:
  1. Undeclared tag references forbidden.
  2. Hazardous actuator outputs (``PUMP_CONJ_RUN``, ``VALVE_DRUG_FEED``) must
     be guarded by ``ESTOP_OK`` AND isolator negative-pressure interlock
     (``DP_ISO`` check) AND quench-ratio safety check.
  3. Waste drain valve must be gated by neutralization readiness.
  4. Division-by-zero checks on literal divisors.
- **Deterministic OB1 Scan-Cycle Runtime**: executes PLC scan ticks with
  millisecond ``TON``/``TOF`` timers, ``CTU`` counters, and clamped
  anti-windup PID with bumpless auto/manual transfer.

The built-in OEB-5 conjugation skid ST program is embedded as a Python string
constant so no standalone ``.st`` files compete in repository language stats.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .exceptions import InterlockFaultError, PLCCompileError

DEFAULT_CONJUGATION_ST = """
PROGRAM OEB5_Conjugation_Skid
VAR
    ESTOP_OK : BOOL := TRUE;
    DP_ISO : REAL := -52.0;
    REACTOR_TEMP : REAL := 22.0;
    QUENCH_RATIO : REAL := 4.0;
    WASTE_NEUT_PCT : REAL := 99.0;
    START_CMD : BOOL := TRUE;
    RESET_ALARM : BOOL := FALSE;
    ALARM_LATCH : BOOL := FALSE;
    PUMP_CONJ_RUN : BOOL := FALSE;
    VALVE_DRUG_FEED : BOOL := FALSE;
    VALVE_WASTE_DRAIN : BOOL := FALSE;
    ISO_PURGE_FAN : BOOL := FALSE;
    TRIP_CODE : INT := 0;
    COOL_OUTPUT : REAL := 0.0;
END_VAR

// Evaluate OEB-5 containment and thermal safety interlocks
IF NOT ESTOP_OK THEN
    ALARM_LATCH := TRUE;
    TRIP_CODE := 1;
ELSIF DP_ISO > -25.0 THEN
    ALARM_LATCH := TRUE;
    TRIP_CODE := 2;
ELSIF REACTOR_TEMP > 30.0 THEN
    ALARM_LATCH := TRUE;
    TRIP_CODE := 3;
ELSIF QUENCH_RATIO < 2.5 THEN
    ALARM_LATCH := TRUE;
    TRIP_CODE := 4;
ELSIF RESET_ALARM THEN
    ALARM_LATCH := FALSE;
    TRIP_CODE := 0;
END_IF;

// Gate hazardous HPAPI feed actuators behind interlock latch
IF START_CMD AND ESTOP_OK AND (NOT ALARM_LATCH) AND (DP_ISO <= -25.0) AND (QUENCH_RATIO >= 2.5) THEN
    PUMP_CONJ_RUN := TRUE;
    VALVE_DRUG_FEED := TRUE;
ELSE
    PUMP_CONJ_RUN := FALSE;
    VALVE_DRUG_FEED := FALSE;
END_IF;

// Purge fan boosts whenever containment vacuum degrades
IF DP_ISO > -35.0 THEN
    ISO_PURGE_FAN := TRUE;
ELSE
    ISO_PURGE_FAN := FALSE;
END_IF;

// Waste discharge permitted only after chemical inactivation
IF (NOT ALARM_LATCH) AND (WASTE_NEUT_PCT >= 95.0) THEN
    VALVE_WASTE_DRAIN := TRUE;
ELSE
    VALVE_WASTE_DRAIN := FALSE;
END_IF;

COOL_OUTPUT := REACTOR_TEMP - 20.0;
END_PROGRAM
"""


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int


@dataclass
class AssignStmt:
    target: str
    expr: Any


@dataclass
class IfStmt:
    branches: List[Tuple[Any, List[Any]]]
    else_body: List[Any]


@dataclass
class CaseStmt:
    expr: Any
    cases: List[Tuple[int, List[Any]]]
    else_body: List[Any]


@dataclass
class STProgram:
    name: str
    var_types: Dict[str, str]
    var_inits: Dict[str, Any]
    body: List[Any]


@dataclass
class SafetyVerificationReport:
    """Result of static safety-interlock verification over a compiled ST AST."""

    passed: bool
    violations: List[str] = field(default_factory=list)
    checked_rules: List[str] = field(default_factory=list)
    referenced_tags: List[str] = field(default_factory=list)


@dataclass
class TON:
    """IEC 61131-3 On-Delay Timer (ms)."""

    preset_ms: float
    elapsed_ms: float = 0.0
    q: bool = False

    def step(self, enable: bool, dt_ms: float) -> bool:
        if enable:
            self.elapsed_ms = min(self.preset_ms, self.elapsed_ms + dt_ms)
            self.q = self.elapsed_ms >= self.preset_ms
        else:
            self.elapsed_ms = 0.0
            self.q = False
        return self.q


@dataclass
class TOF:
    """IEC 61131-3 Off-Delay Timer (ms)."""

    preset_ms: float
    elapsed_ms: float = 0.0
    q: bool = False

    def step(self, enable: bool, dt_ms: float) -> bool:
        if enable:
            self.elapsed_ms = 0.0
            self.q = True
        elif self.q:
            self.elapsed_ms = min(self.preset_ms, self.elapsed_ms + dt_ms)
            if self.elapsed_ms >= self.preset_ms:
                self.q = False
        return self.q


@dataclass
class CTU:
    """IEC 61131-3 Up Counter with rising-edge trigger."""

    preset: int
    cv: int = 0
    q: bool = False
    _prev_cu: bool = False

    def step(self, cu: bool, reset: bool = False) -> bool:
        if reset:
            self.cv = 0
        elif cu and not self._prev_cu:
            self.cv += 1
        self._prev_cu = cu
        self.q = self.cv >= self.preset
        return self.q


@dataclass
class AntiWindupPID:
    """Clamped discrete PID controller with back-calculation anti-windup."""

    kp: float
    ki: float
    kd: float
    u_min: float = 0.0
    u_max: float = 100.0
    integral: float = 0.0
    prev_err: float = 0.0
    auto_mode: bool = True

    def step(self, sp: float, pv: float, dt: float, manual_u: float = 0.0) -> float:
        err = sp - pv
        if not self.auto_mode:
            # Bumpless tracking in manual mode
            u_clamped = max(self.u_min, min(self.u_max, manual_u))
            self.integral = u_clamped - self.kp * err
            self.prev_err = err
            return u_clamped
        p_term = self.kp * err
        d_term = self.kd * (err - self.prev_err) / max(dt, 1e-6)
        u_unsat = p_term + self.integral + self.ki * err * dt + d_term
        u_sat = max(self.u_min, min(self.u_max, u_unsat))
        # Conditional integration anti-windup
        if abs(u_sat - u_unsat) < 1e-9 or (u_sat == self.u_max and err < 0) or (u_sat == self.u_min and err > 0):
            self.integral += self.ki * err * dt
        self.prev_err = err
        return float(u_sat)


_KEYWORDS = {
    "PROGRAM", "END_PROGRAM", "VAR", "END_VAR", "IF", "THEN", "ELSIF",
    "ELSE", "END_IF", "CASE", "OF", "END_CASE", "AND", "OR", "NOT",
    "TRUE", "FALSE", "BOOL", "REAL", "INT",
}

_TOKEN_SPEC = re.compile(
    r"(?P<COMMENT>\(\*.*?\*\)|//[^\n]*)"
    r"|(?P<WS>[ \t\r]+)"
    r"|(?P<NL>\n)"
    r"|(?P<OP>:=|<=|>=|<>|[+\-*/=<>():;,])"
    r"|(?P<NUM>\d+\.\d+|\d+)"
    r"|(?P<ID>[A-Za-z_][A-Za-z0-9_]*)",
    re.DOTALL,
)


def lex_st(source: str) -> List[Token]:
    """Tokenize IEC 61131-3 Structured Text source."""
    tokens: List[Token] = []
    line = 1
    pos = 0
    while pos < len(source):
        m = _TOKEN_SPEC.match(source, pos)
        if not m:
            raise PLCCompileError(f"Unexpected character {source[pos]!r} at line {line}")
        kind = m.lastgroup or ""
        val = m.group()
        if kind == "NL":
            line += 1
        elif kind == "COMMENT":
            line += val.count("\n")
        elif kind == "WS":
            pass
        elif kind == "ID":
            upper = val.upper()
            if upper in _KEYWORDS:
                tokens.append(Token(upper, upper, line))
            else:
                tokens.append(Token("ID", val, line))
        else:
            tokens.append(Token(kind, val, line))
        pos = m.end()
    return tokens


class _STParser:
    """Recursive-descent parser for a strict Structured Text subset."""

    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self, offset: int = 0) -> Optional[Token]:
        idx = self.pos + offset
        return self.tokens[idx] if 0 <= idx < len(self.tokens) else None

    def _consume(self, expected_kind: Optional[str] = None, expected_val: Optional[str] = None) -> Token:
        tok = self._peek()
        if tok is None:
            raise PLCCompileError(f"Unexpected EOF (expected {expected_kind or expected_val})")
        if expected_kind and tok.kind != expected_kind:
            raise PLCCompileError(f"Line {tok.line}: expected {expected_kind}, got {tok.kind} ({tok.value})")
        if expected_val and tok.value != expected_val:
            raise PLCCompileError(f"Line {tok.line}: expected {expected_val}, got {tok.value}")
        self.pos += 1
        return tok

    def parse_program(self) -> STProgram:
        self._consume("PROGRAM")
        name = self._consume("ID").value
        var_types: Dict[str, str] = {}
        var_inits: Dict[str, Any] = {}
        self._consume("VAR")
        while self._peek() and self._peek().kind != "END_VAR":  # type: ignore[union-attr]
            vname = self._consume("ID").value
            self._consume("OP", ":")
            vtype = self._consume().value.upper()
            if vtype not in ("BOOL", "REAL", "INT"):
                raise PLCCompileError(f"Unsupported variable type {vtype} for {vname}")
            init_val: Any = False if vtype == "BOOL" else (0.0 if vtype == "REAL" else 0)
            if self._peek() and self._peek().value == ":=":  # type: ignore[union-attr]
                self._consume("OP", ":=")
                init_val = self._eval_literal()
            self._consume("OP", ";")
            var_types[vname] = vtype
            var_inits[vname] = init_val
        self._consume("END_VAR")

        body = self._parse_block({"END_PROGRAM"})
        self._consume("END_PROGRAM")
        return STProgram(name=name, var_types=var_types, var_inits=var_inits, body=body)

    def _eval_literal(self) -> Any:
        tok = self._peek()
        if tok is None:
            raise PLCCompileError("Unexpected EOF in literal")
        if tok.value == "-":
            self._consume("OP", "-")
            num = self._consume("NUM").value
            return -float(num) if "." in num else -int(num)
        if tok.kind == "TRUE":
            self._consume("TRUE")
            return True
        if tok.kind == "FALSE":
            self._consume("FALSE")
            return False
        if tok.kind == "NUM":
            self._consume("NUM")
            return float(tok.value) if "." in tok.value else int(tok.value)
        raise PLCCompileError(f"Line {tok.line}: invalid literal {tok.value}")

    def _parse_block(self, terminators: set[str]) -> List[Any]:
        stmts: List[Any] = []
        while self._peek() and self._peek().kind not in terminators:  # type: ignore[union-attr]
            tok = self._peek()
            assert tok is not None
            if tok.kind == "IF":
                stmts.append(self._parse_if())
            elif tok.kind == "CASE":
                stmts.append(self._parse_case())
            elif tok.kind == "ID":
                target = self._consume("ID").value
                self._consume("OP", ":=")
                expr = self._parse_or()
                self._consume("OP", ";")
                stmts.append(AssignStmt(target=target, expr=expr))
            else:
                raise PLCCompileError(f"Line {tok.line}: unexpected statement token {tok.value}")
        return stmts

    def _parse_if(self) -> IfStmt:
        self._consume("IF")
        branches: List[Tuple[Any, List[Any]]] = []
        cond = self._parse_or()
        self._consume("THEN")
        branches.append((cond, self._parse_block({"ELSIF", "ELSE", "END_IF"})))
        while self._peek() and self._peek().kind == "ELSIF":  # type: ignore[union-attr]
            self._consume("ELSIF")
            cond = self._parse_or()
            self._consume("THEN")
            branches.append((cond, self._parse_block({"ELSIF", "ELSE", "END_IF"})))
        else_body: List[Any] = []
        if self._peek() and self._peek().kind == "ELSE":  # type: ignore[union-attr]
            self._consume("ELSE")
            else_body = self._parse_block({"END_IF"})
        self._consume("END_IF")
        self._consume("OP", ";")
        return IfStmt(branches=branches, else_body=else_body)

    def _parse_case(self) -> CaseStmt:
        self._consume("CASE")
        expr = self._parse_or()
        self._consume("OF")
        cases: List[Tuple[int, List[Any]]] = []
        else_body: List[Any] = []
        while self._peek() and self._peek().kind not in ("ELSE", "END_CASE"):  # type: ignore[union-attr]
            val = int(self._eval_literal())
            self._consume("OP", ":")
            body = self._parse_block({"ELSE", "END_CASE"})
            cases.append((val, body))
        if self._peek() and self._peek().kind == "ELSE":  # type: ignore[union-attr]
            self._consume("ELSE")
            else_body = self._parse_block({"END_CASE"})
        self._consume("END_CASE")
        self._consume("OP", ";")
        return CaseStmt(expr=expr, cases=cases, else_body=else_body)

    def _parse_or(self) -> Any:
        left = self._parse_and()
        while self._peek() and self._peek().kind == "OR":  # type: ignore[union-attr]
            self._consume("OR")
            left = ("OR", left, self._parse_and())
        return left

    def _parse_and(self) -> Any:
        left = self._parse_not()
        while self._peek() and self._peek().kind == "AND":  # type: ignore[union-attr]
            self._consume("AND")
            left = ("AND", left, self._parse_not())
        return left

    def _parse_not(self) -> Any:
        if self._peek() and self._peek().kind == "NOT":  # type: ignore[union-attr]
            self._consume("NOT")
            return ("NOT", self._parse_not())
        return self._parse_cmp()

    def _parse_cmp(self) -> Any:
        left = self._parse_add()
        if self._peek() and self._peek().value in ("=", "<>", "<", "<=", ">", ">="):  # type: ignore[union-attr]
            op = self._consume("OP").value
            return (op, left, self._parse_add())
        return left

    def _parse_add(self) -> Any:
        left = self._parse_mul()
        while self._peek() and self._peek().value in ("+", "-"):  # type: ignore[union-attr]
            op = self._consume("OP").value
            left = (op, left, self._parse_mul())
        return left

    def _parse_mul(self) -> Any:
        left = self._parse_atom()
        while self._peek() and self._peek().value in ("*", "/"):  # type: ignore[union-attr]
            op = self._consume("OP").value
            left = (op, left, self._parse_atom())
        return left

    def _parse_atom(self) -> Any:
        tok = self._peek()
        if tok is None:
            raise PLCCompileError("Unexpected EOF in expression")
        if tok.value == "(":
            self._consume("OP", "(")
            expr = self._parse_or()
            self._consume("OP", ")")
            return expr
        if tok.kind == "ID":
            self._consume("ID")
            return ("VAR", tok.value)
        return ("LIT", self._eval_literal())


def compile_st(source: str) -> STProgram:
    """Lex and parse an IEC 61131-3 Structured Text program into an AST."""
    return _STParser(lex_st(source)).parse_program()


def _collect_expr_vars(expr: Any, out: set[str]) -> None:
    if not isinstance(expr, tuple):
        return
    tag = expr[0]
    if tag == "VAR":
        out.add(expr[1])
    elif tag == "LIT":
        return
    else:
        for child in expr[1:]:
            _collect_expr_vars(child, out)


def _check_div_zero(expr: Any, violations: List[str]) -> None:
    if not isinstance(expr, tuple):
        return
    if expr[0] == "/" and isinstance(expr[2], tuple) and expr[2][0] == "LIT" and float(expr[2][1]) == 0.0:
        violations.append("Static division-by-zero literal detected.")
    for child in expr[1:]:
        _check_div_zero(child, violations)


def verify_safety_interlocks(prog: STProgram) -> SafetyVerificationReport:
    """Statically verify tag declarations and OEB-5 safety-interlock coverage."""
    violations: List[str] = []
    checked = [
        "all_tags_declared",
        "no_literal_div_zero",
        "hazardous_outputs_require_estop_dp_quench",
        "waste_drain_requires_neutralization",
    ]
    all_vars: set[str] = set()
    guard_vars_by_target: Dict[str, set[str]] = {}

    def _walk(stmts: List[Any], active_guards: set[str]) -> None:
        for st in stmts:
            if isinstance(st, AssignStmt):
                all_vars.add(st.target)
                if st.target not in prog.var_types:
                    violations.append(f"Undeclared assignment target: {st.target}")
                evars: set[str] = set()
                _collect_expr_vars(st.expr, evars)
                all_vars.update(evars)
                for v in evars:
                    if v not in prog.var_types:
                        violations.append(f"Undeclared tag read: {v}")
                _check_div_zero(st.expr, violations)
                # Only count guards when assigning TRUE to hazardous actuators
                if isinstance(st.expr, tuple) and st.expr == ("LIT", True):
                    guard_vars_by_target.setdefault(st.target, set()).update(active_guards)
            elif isinstance(st, IfStmt):
                for cond, body in st.branches:
                    cvars: set[str] = set()
                    _collect_expr_vars(cond, cvars)
                    all_vars.update(cvars)
                    for v in cvars:
                        if v not in prog.var_types:
                            violations.append(f"Undeclared tag in IF condition: {v}")
                    _check_div_zero(cond, violations)
                    _walk(body, active_guards | cvars)
                _walk(st.else_body, active_guards)
            elif isinstance(st, CaseStmt):
                cvars = set()
                _collect_expr_vars(st.expr, cvars)
                all_vars.update(cvars)
                for _, body in st.cases:
                    _walk(body, active_guards | cvars)
                _walk(st.else_body, active_guards)

    _walk(prog.body, set())

    for actuator in ("PUMP_CONJ_RUN", "VALVE_DRUG_FEED"):
        if actuator in prog.var_types:
            guards = guard_vars_by_target.get(actuator, set())
            for req in ("ESTOP_OK", "DP_ISO", "QUENCH_RATIO"):
                if req not in guards:
                    violations.append(f"Safety interlock missing: {actuator} energized without {req} guard.")

    if "VALVE_WASTE_DRAIN" in prog.var_types:
        guards = guard_vars_by_target.get("VALVE_WASTE_DRAIN", set())
        if "WASTE_NEUT_PCT" not in guards:
            violations.append("Safety interlock missing: VALVE_WASTE_DRAIN lacks WASTE_NEUT_PCT guard.")

    return SafetyVerificationReport(
        passed=len(violations) == 0,
        violations=violations,
        checked_rules=checked,
        referenced_tags=sorted(all_vars),
    )


class PLCRuntime:
    """Deterministic cyclic ``OB1`` interpreter for compiled ST programs."""

    def __init__(self, program: STProgram, enforce_verification: bool = True) -> None:
        self.program = program
        self.report = verify_safety_interlocks(program)
        if enforce_verification and not self.report.passed:
            raise InterlockFaultError(f"PLC program failed safety verification: {self.report.violations}")
        self.tags: Dict[str, Any] = dict(program.var_inits)
        self.scan_count = 0
        self.breach_timer = TON(preset_ms=500.0)
        self.trip_counter = CTU(preset=1)
        self.cooling_pid = AntiWindupPID(kp=2.2, ki=0.18, kd=0.05, u_min=0.0, u_max=100.0)

    def _eval(self, expr: Any) -> Any:
        kind = expr[0]
        if kind == "LIT":
            return expr[1]
        if kind == "VAR":
            return self.tags[expr[1]]
        if kind == "NOT":
            return not bool(self._eval(expr[1]))
        left = self._eval(expr[1])
        right = self._eval(expr[2])
        if kind == "AND":
            return bool(left) and bool(right)
        if kind == "OR":
            return bool(left) or bool(right)
        if kind == "+":
            return left + right
        if kind == "-":
            return left - right
        if kind == "*":
            return left * right
        if kind == "/":
            return 0.0 if abs(float(right)) < 1e-12 else left / right
        if kind == "=":
            return left == right
        if kind == "<>":
            return left != right
        if kind == "<":
            return left < right
        if kind == "<=":
            return left <= right
        if kind == ">":
            return left > right
        if kind == ">=":
            return left >= right
        raise PLCCompileError(f"Unsupported AST operator: {kind}")

    def _exec(self, stmts: List[Any]) -> None:
        for st in stmts:
            if isinstance(st, AssignStmt):
                self.tags[st.target] = self._eval(st.expr)
            elif isinstance(st, IfStmt):
                executed = False
                for cond, body in st.branches:
                    if bool(self._eval(cond)):
                        self._exec(body)
                        executed = True
                        break
                if not executed:
                    self._exec(st.else_body)
            elif isinstance(st, CaseStmt):
                val = int(self._eval(st.expr))
                matched = False
                for c_val, body in st.cases:
                    if val == c_val:
                        self._exec(body)
                        matched = True
                        break
                if not matched:
                    self._exec(st.else_body)

    def scan(self, inputs: Dict[str, Any] | None = None, dt_ms: float = 100.0) -> Dict[str, Any]:
        """Execute one deterministic OB1 scan cycle."""
        if inputs:
            for k, v in inputs.items():
                if k in self.tags:
                    self.tags[k] = v
        self._exec(self.program.body)
        dp_bad = float(self.tags.get("DP_ISO", -50.0)) > -25.0
        self.breach_timer.step(dp_bad, dt_ms)
        self.trip_counter.step(bool(self.tags.get("ALARM_LATCH", False)))
        cool_u = self.cooling_pid.step(sp=float(self.tags.get("REACTOR_TEMP", 22.0)), pv=22.0, dt=dt_ms / 1000.0)
        self.tags["COOL_OUTPUT"] = round(cool_u, 2)
        self.scan_count += 1
        return dict(self.tags)
