"""Argument count and type checking for built-in calls (see specs.py for kinds)."""

from .values import Num, Solid, Vec, type_name


def _kind(item):
    return item if isinstance(item, str) else item[0]


def expand_sig(sig, n):
    """Spell out a signature with a trailing '*' for n arguments, or None."""
    if sig and _kind(sig[-1]).endswith("*"):
        fixed, rep = list(sig[:-1]), sig[-1]
        if n < len(fixed):
            return None
        rep = rep[:-1] if isinstance(rep, str) else (rep[0][:-1], rep[1])
        return fixed + [rep] * (n - len(fixed))
    return list(sig) if len(sig) == n else None


def describe(kind):
    word = {"N": "number", "V": "vector"}[kind.rstrip("*")]
    return f"{word}, ..." if kind.endswith("*") else word


class ArgChecks:
    """Mixin for Translator. Needs self.error(msg) and self.const_vec(v)."""

    def expect_count(self, name, args, lo, hi=None):
        hi = lo if hi is None else hi
        if lo <= len(args) <= (hi if hi >= 0 else len(args)):
            return
        if hi < 0:
            want = f"at least {lo}"
        elif lo == hi:
            want = str(lo)
        else:
            want = f"{lo} to {hi}"
        s = "" if want == "1" else "s"
        raise self.error(f"{name}() takes {want} argument{s}, got {len(args)}")

    def solid(self, name, v, what="argument"):
        if not isinstance(v, Solid):
            raise self.error(f"{name}() {what} should be a solid, got a {type_name(v)}")
        return v

    def check_arg(self, name, kind, label, v):
        if kind == "S":
            return self.solid(name, v, label)

        if kind.startswith("N"):
            if not isinstance(v, Num):
                raise self.error(f"{name}() {label} should be a number, got a {type_name(v)}")
            if v.value is not None:
                if kind == "N+" and v.value <= 0:
                    raise self.error(f"{name}() {label} has to be bigger than 0")
                if kind == "N0" and v.value < 0:
                    raise self.error(f"{name}() {label} can't be negative")
                if kind == "N!0" and v.value == 0:
                    raise self.error(f"{name}() {label} can't be 0")
            return v

        if kind.startswith("VN") and isinstance(v, Num):
            v = (self.const_vec((v.value,) * 3) if v.value is not None
                 else Vec(None, f"vec3f({v.expr})"))
        if not isinstance(v, Vec):
            raise self.error(f"{name}() {label} should be a vector {{x, y, z}}, "
                             f"got a {type_name(v)}")
        if v.value is not None:
            if kind == "V+" and min(v.value) <= 0:
                raise self.error(f"{name}() {label} has to be bigger than 0 on every axis")
            if kind == "Vn" and not any(v.value):
                raise self.error(f"{name}() {label} can't be {{0, 0, 0}}")
            if kind == "VN!0" and 0.0 in v.value:
                raise self.error(f"{name}() {label} can't be 0 on any axis")
        return v

    def check_args(self, name, sig, args):
        full = expand_sig(sig, len(args))
        if full is None:
            star = bool(sig) and _kind(sig[-1]).endswith("*")
            self.expect_count(name, args, len(sig) - star, -1 if star else len(sig))
        return [self.check_arg(name, kind, label, a) for (kind, label), a in zip(full, args)]
