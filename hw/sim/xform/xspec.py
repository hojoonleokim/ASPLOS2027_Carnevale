#!/usr/bin/env python3
"""Read, write, and check the files with the rewrite rules (xspec)."""

from __future__ import annotations

import sys

XSPEC_MAGIC = "xspec 1"
DEFAULT_STRIDE = 0x10

RULE_KINDS = ("prng", "fuse64")

# instructions that no rule may use
DENY_LIST = frozenset(
    """
BAR EXIT BRA BSSY BSYNC RET CALL DEPBAR LDGDEPBAR MEMBAR ERRBAR NANOSLEEP
YIELD LDG STG LDGSTS LD ST LDL STL LDS STS LDSM STSM RED ATOM ATOMG ATOMS
REDG REDAS STAS UTMALDG UTMASTG UBLKCP SYNCS WARPGROUP ARRIVES IGMMA HGMMA
IMMA HMMA ELECT
""".split()
)

FUSE64_ROLES = frozenset(("WTREESTEP", "MSKAND", "MASKMUL", "B2A64"))

# follow= names the other marks of an instruction (before or after lead=): at most two; these roles may have none
FUSE64_FOLLOW_CAP = 2
FUSE64_FOLLOW_OPTIONAL = frozenset(("WTREESTEP",))

KERNEL_REQUIRED = ("name", "fp", "insts", "nregs", "trace", "module", "form")
KERNEL_OPTIONAL = ("kid",)

MAX_DST = 2
MAX_SRC = 5


class XSpecError(RuntimeError):
    pass


def parse_pcset(text):
    if text is None or str(text).strip().lower() == "none":
        return []
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            raise XSpecError("empty PC-set item in %r" % text)
        parts = item.split(":")
        try:
            if len(parts) == 1:
                out.append(_hex(parts[0]))
            elif len(parts) == 2:
                a, b = _hex(parts[0]), _hex(parts[1])
                out.extend(range(a, b + 1, DEFAULT_STRIDE))
            elif len(parts) == 3:
                a, b, st = _hex(parts[0]), _hex(parts[1]), _hex(parts[2])
                if st <= 0:
                    raise XSpecError("non-positive stride in %r" % item)
                out.extend(range(a, b + 1, st))
            else:
                raise XSpecError("malformed PC-set item %r" % item)
        except ValueError:
            raise XSpecError("malformed PC-set item %r" % item)
    return out


def _hex(tok):
    tok = tok.strip()
    if not tok.startswith("0x"):
        raise XSpecError("PC %r must be 0x-prefixed lower-case hex" % tok)
    return int(tok, 16)


def format_pcset(pcs):
    pcs = sorted(set(pcs))
    items = []
    i = 0
    n = len(pcs)
    while i < n:
        best_j, best_st = i, None
        if i + 2 < n:
            st = pcs[i + 1] - pcs[i]
            j = i + 1
            while j + 1 < n and pcs[j + 1] - pcs[j] == st:
                j += 1
            if j - i + 1 >= 3:
                best_j, best_st = j, st
        if best_st is None:
            items.append("0x%x" % pcs[i])
            i += 1
        else:
            if best_st == DEFAULT_STRIDE:
                items.append("0x%x:0x%x" % (pcs[i], pcs[best_j]))
            else:
                items.append("0x%x:0x%x:0x%x" % (pcs[i], pcs[best_j], best_st))
            i = best_j + 1
    return ",".join(items)


class Rule(object):
    def __init__(self, kind, tokens):
        if kind not in RULE_KINDS:
            raise XSpecError("unknown rule kind %r" % kind)
        self.kind = kind
        self.tokens = list(tokens)

    def get(self, key, default=None):
        for k, v in self.tokens:
            if k == key:
                return v
        return default

    def getall(self, key):
        return [v for k, v in self.tokens if k == key]

    def has(self, key):
        return any(k == key for k, _ in self.tokens)

    @property
    def label(self):
        return self.get("label")

    def resolved_pcs(self):
        acc = set()
        for v in self.getall("pcs"):
            acc.update(parse_pcset(v))
        return sorted(acc)

    def occupied_pcs(self):
        acc = set(self.resolved_pcs())
        if self.kind == "fuse64":
            if self.get("lead"):
                acc.add(_hex(self.get("lead")))
            for t in (self.get("follow") or "").split(","):
                if t.strip():
                    acc.add(_hex(t))
        return acc

    def text(self):
        return " ".join([self.kind] + ["%s=%s" % (k, v) for k, v in self.tokens])

    def __eq__(self, other):
        return isinstance(other, Rule) and self.kind == other.kind and self.tokens == other.tokens

    def __ne__(self, other):
        return not self.__eq__(other)

    def __repr__(self):
        return "Rule(%s)" % self.text()


class XSpec(object):
    def __init__(self, kernel=None, rules=None):
        self.kernel = dict(kernel or {})
        self.rules = list(rules or [])

    def add_rule(self, rule):
        self.rules.append(rule)

    def kernel_text(self):
        order = [k for k in KERNEL_REQUIRED if k in self.kernel]
        order += [k for k in KERNEL_OPTIONAL if k in self.kernel]
        order += [k for k in self.kernel if k not in order]
        return "kernel " + " ".join("%s=%s" % (k, self.kernel[k]) for k in order)

    def __eq__(self, other):
        return isinstance(other, XSpec) and self.kernel == other.kernel and self.rules == other.rules

    def __ne__(self, other):
        return not self.__eq__(other)


def write(spec, header_comments=()):
    lines = [XSPEC_MAGIC]
    for c in header_comments:
        lines.append("# " + c)
    lines.append(spec.kernel_text())
    for r in spec.rules:
        lines.append(r.text())
    return "\n".join(lines) + "\n"


def parse(text):
    kernel = None
    rules = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if lineno == 1 or kernel is None and line.startswith("xspec"):
            if line == XSPEC_MAGIC:
                continue
            if line.startswith("xspec"):
                raise XSpecError("line %d: unsupported magic %r" % (lineno, line))
        tok = line.split()
        head = tok[0]
        if head == "kernel":
            if kernel is not None:
                raise XSpecError("line %d: a second kernel line" % lineno)
            kernel = {}
            for t in tok[1:]:
                k, v = _kv(t, lineno)
                if k in kernel:
                    raise XSpecError("line %d: duplicate kernel token %r" % (lineno, k))
                kernel[k] = v
            continue
        if head not in RULE_KINDS:
            raise XSpecError("line %d: unknown rule kind %r" % (lineno, head))
        if kernel is None:
            raise XSpecError("line %d: rule before the kernel line" % lineno)
        toks = [_kv(t, lineno) for t in tok[1:]]
        rules.append(Rule(head, toks))
    if kernel is None:
        raise XSpecError("no kernel line")
    return XSpec(kernel, rules)


def _kv(tok, lineno):
    if "=" not in tok:
        raise XSpecError("line %d: token %r is not key=value" % (lineno, tok))
    k, _, v = tok.partition("=")
    if not k or not v:
        raise XSpecError("line %d: malformed token %r" % (lineno, tok))
    return k, v


def validate(spec, view=None):
    for k in KERNEL_REQUIRED:
        if k not in spec.kernel:
            raise XSpecError("kernel line is missing %s=" % k)
    fp = spec.kernel["fp"]
    if len(fp) != 16 or any(c not in "0123456789abcdef" for c in fp):
        raise XSpecError("fp=%s must be 16 lower-case hex digits" % fp)
    int(spec.kernel["insts"])
    int(spec.kernel["nregs"])
    if spec.kernel["form"] != "ptxas":
        raise XSpecError("form=%s (expected ptxas)" % spec.kernel["form"])

    if view is not None:
        if "%016x" % view.fingerprint != fp:
            raise XSpecError("fp mismatch: spec=%s trace=%016x" % (fp, view.fingerprint))
        if int(spec.kernel["insts"]) != view.n_insts:
            raise XSpecError("insts mismatch: spec=%s trace=%d" % (spec.kernel["insts"], view.n_insts))
        if spec.kernel["name"] not in view.kernel_name:
            raise XSpecError(
                "name=%s is not a substring of the traced name %s" % (spec.kernel["name"], view.kernel_name)
            )

    labels = set()
    owner = {}
    for r in spec.rules:
        lab = r.label
        if lab is None:
            raise XSpecError("%s rule without label=" % r.kind)
        if lab in labels:
            raise XSpecError("duplicate label %r" % lab)
        labels.add(lab)
        if r.get("action") != r.kind:
            raise XSpecError("rule %s: action=%s (expected %s)" % (r.label, r.get("action"), r.kind))

        pcs = r.resolved_pcs()
        if r.has("pcs"):
            if not r.has("n"):
                raise XSpecError("rule %s: PC set without n=" % r.label)
            if int(r.get("n")) != len(pcs):
                raise XSpecError("rule %s: mis-keyed range (n=%s, resolved %d)" % (r.label, r.get("n"), len(pcs)))
        _validate_kind(r, pcs, view)

        for pc in r.occupied_pcs():
            prev = owner.get(pc)
            if prev is not None:
                if prev.get("action") != r.get("action"):
                    raise XSpecError(
                        "overlapping PC 0x%x with different actions: %s(%s) vs "
                        "%s(%s)" % (pc, prev.label, prev.get("action"), r.label, r.get("action"))
                    )
                raise XSpecError("double claim of PC 0x%x by %s and %s" % (pc, prev.label, r.label))
            owner[pc] = r
    return True


def _validate_kind(r, pcs, view):
    if r.kind == "prng":
        for key in ("lead", "part", "words", "rounds", "dsts", "ops", "action"):
            if not r.has(key):
                raise XSpecError("prng rule %s is missing %s=" % (r.label, key))
        lead = _hex(r.get("lead"))
        if lead not in pcs:
            raise XSpecError("prng %s: lead 0x%x is not in its PC set" % (r.label, lead))
        if lead != min(pcs):
            raise XSpecError("prng %s: lead 0x%x is not the lowest PC (0x%x)" % (r.label, lead, min(pcs)))
        words = int(r.get("words"))
        if not 1 <= words <= 4:
            raise XSpecError("prng %s: words=%d outside 1..4" % (r.label, words))
        rounds = int(r.get("rounds"))
        if rounds != 10:
            raise XSpecError("prng %s: rounds=%d (expected 10)" % (r.label, rounds))
        dsts = _regs(r.get("dsts"), r.label, "dsts")
        if not 1 <= len(dsts) <= MAX_DST:
            raise XSpecError("prng %s: %d dsts (MAX_DST=%d)" % (r.label, len(dsts), MAX_DST))
        srcs = _regs(r.get("srcs", ""), r.label, "srcs") if r.get("srcs") else []
        if len(srcs) > MAX_SRC:
            raise XSpecError("prng %s: %d srcs (MAX_SRC=%d)" % (r.label, len(srcs), MAX_SRC))
        if r.has("part"):
            a, _, b = r.get("part").partition("/")
            if not b or not (1 <= int(a) <= int(b)):
                raise XSpecError("prng %s: malformed part=%s" % (r.label, r.get("part")))
            if int(b) > 1 and not r.has("pair"):
                raise XSpecError("prng %s: part=%s without pair=" % (r.label, r.get("part")))
        ops = set(r.get("ops").split(","))
        _check_ops(r, ops, pcs, view)
    elif r.kind == "fuse64":
        for key in ("role", "lead", "dsts"):
            if not r.has(key):
                raise XSpecError("fuse64 %s is missing %s=" % (r.label, key))
        if r.get("role") not in FUSE64_ROLES:
            raise XSpecError("fuse64 %s: unknown role %s" % (r.label, r.get("role")))
        role = r.get("role")
        if not r.has("follow") and role not in FUSE64_FOLLOW_OPTIONAL:
            raise XSpecError("fuse64 %s is missing follow=" % r.label)
        follow = [t for t in (r.get("follow") or "").split(",") if t]
        lo = 0 if role in FUSE64_FOLLOW_OPTIONAL else 1
        if not lo <= len(follow) <= FUSE64_FOLLOW_CAP:
            raise XSpecError(
                "fuse64 %s: %d follow PCs (%d..%d, role %s)" % (r.label, len(follow), lo, FUSE64_FOLLOW_CAP, role)
            )
        dsts = _regs(r.get("dsts"), r.label, "dsts")
        if not 1 <= len(dsts) <= MAX_DST:
            raise XSpecError("fuse64 %s: %d dsts (MAX_DST=%d)" % (r.label, len(dsts), MAX_DST))
        if len(set(dsts)) != len(dsts):
            raise XSpecError(
                "fuse64 %s: dsts=%s names one register twice "
                "(the scoreboard reserves it twice and aborts)" % (r.label, r.get("dsts"))
            )
        if view is not None:
            for t in [r.get("lead")] + follow:
                inst = view.insts.get(_hex(t))
                if inst is None:
                    raise XSpecError("fuse64 %s: pc %s is not in the trace" % (r.label, t))
                if inst.base in DENY_LIST:
                    raise XSpecError("fuse64 %s: deny-listed member %s at %s" % (r.label, inst.base, t))


def _check_ops(r, ops, pcs, view):
    bad = ops & DENY_LIST
    if bad:
        raise XSpecError("rule %s: deny-listed mnemonic(s) %s in ops=" % (r.label, sorted(bad)))
    if view is None:
        return
    for pc in pcs:
        inst = view.insts.get(pc)
        if inst is None:
            raise XSpecError("rule %s: pc 0x%x is not in the trace" % (r.label, pc))
        if inst.base in DENY_LIST:
            raise XSpecError("rule %s: deny-listed member %s at pc 0x%x" % (r.label, inst.base, pc))
        if inst.memwidth > 0:
            raise XSpecError("rule %s: member pc 0x%x carries memory addresses" % (r.label, pc))
        if inst.mem_space != 0:
            raise XSpecError("rule %s: member pc 0x%x has mem_space=%d" % (r.label, pc, inst.mem_space))
        if inst.base not in ops:
            raise XSpecError("rule %s: PC map drift -- pc 0x%x is %s, ops=%s" % (r.label, pc, inst.opcode, sorted(ops)))


def _regs(text, label, key):
    out = []
    for t in text.split(","):
        t = t.strip()
        if not t:
            continue
        if not t.startswith("R"):
            raise XSpecError("rule %s: %s=%s is not a register list" % (label, key, text))
        out.append(int(t[1:]))
    return out


def kernel_line(view, module, form, kid=None):
    k = {
        "name": view.kernel_name,
        "fp": "%016x" % view.fingerprint,
        "insts": str(view.n_insts),
        "nregs": str(view.nregs),
        "trace": "v%d" % view.trace_version,
        "module": module,
        "form": form,
    }
    if kid is not None:
        k["kid"] = str(kid)
    return k


def prng_rule(
    label,
    lead,
    pcs,
    dsts,
    srcs,
    rounds,
    words,
    sig,
    bb,
    ops,
    part=None,
    pair=None,
    cls=None,
):
    t = [("label", label)]
    if cls:
        t.append(("class", cls))
    t.append(("lead", "0x%x" % lead))
    t.append(("part", part or "1/1"))
    if pair:
        t.append(("pair", pair))
    t.append(("words", str(words)))
    t.append(("rounds", str(rounds)))
    t.append(("dsts", ",".join("R%d" % r for r in dsts)))
    if srcs:
        t.append(("srcs", ",".join("R%d" % r for r in srcs)))
    t.append(("key_src", "uniform"))
    t.append(("sig", "m0:%d,m1:%d,xor:%d" % sig))
    t.append(("bb", str(bb)))
    t.append(("ops", ",".join(sorted(ops))))
    t.append(("pcs", format_pcset(pcs)))
    t.append(("n", str(len(set(pcs)))))
    t.append(("action", "prng"))
    return Rule("prng", t)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="validate an xspec file")
    ap.add_argument("spec")
    ap.add_argument("--trace", help="cross-check fp/insts against this traceg")
    args = ap.parse_args(argv)
    try:
        spec = parse(open(args.spec).read())
        view = None
        if args.trace:
            from sass_static_view import build_static_view

            view = build_static_view(args.trace)
        validate(spec, view)
    except XSpecError as exc:
        print("FATAL  %s: %s" % (args.spec, exc))
        return 1
    print("OK  %s  (%d rules)" % (args.spec, len(spec.rules)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
