from course import *
from urllib.parse import unquote
import re


def commit(r, d, groups=None):
    stage = d / "stage"
    checked = js(d / "qa.json")
    made = js(d / "products.json")
    allowed = {p for p in made if not groups or any(p.startswith(x) for x in groups)}
    receipt = d / "installed.json"
    prev = js(receipt) if receipt.exists() else {}
    problems = [
        x for x in checked["errors"] if x[0] in allowed and x[2] not in ("code?",)
    ]
    if problems:
        raise RuntimeError(repr(problems[:2]))
    for name in sorted(allowed):
        f = stage / name
        dest = r / name
        if (
            not dest.resolve().is_relative_to(r.resolve())
            or dest.is_symlink()
            or not f.resolve().is_relative_to(stage.resolve())
        ):
            raise ValueError(name)
        if f.suffix not in [".md", ".pdf", ".png"] or digest(f) != made[name]:
            raise ValueError(name)
        if dest.exists() and digest(dest) not in (made[name], prev.get(name)):
            raise FileExistsError(
                "User edits or untracked destination, retained: " + name
            )
        if name.endswith(".md"):
            if name not in checked["stats"]:
                raise RuntimeError("Not checked " + name)
            text = f.read_text(encoding="utf8")
            if "[[FIG" in text or re.search(
                r"(?i)<(?:script|iframe|object|img|style|embed|link)\b|!\[.*?\]\(https?:|javascript:",
                text,
            ):
                raise ValueError("Unsafe or unresolved markup: " + name)
            for h in re.findall(
                r"\]\(([^)\n]+\.(?:png|pdf|zip|csv|pkl|ipynb|py|md))\)", text, re.I
            ):
                p = (dest.parent / unquote(h)).resolve()
                if (
                    not p.is_relative_to(r.resolve())
                    or not p.is_file()
                    and p.relative_to(r.resolve()).as_posix() not in allowed
                ):
                    raise ValueError((name, h))
    count = 0
    for name in sorted(allowed, key=lambda x: (x.endswith(".md"), x)):
        f = stage / name
        dest = r / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists():
            with dest.open("xb") as fh:
                fh.write(f.read_bytes())
            count += 1
        elif digest(dest) != made[name]:
            if digest(dest) != prev[name]:
                raise RuntimeError("Changed during copy " + name)
            dest.write_bytes(f.read_bytes())
            count += 1
        if digest(dest) != made[name]:
            raise IOError(name)
        prev[name] = made[name]
    dump(receipt, prev)
    print(
        "installed",
        count,
        "checked",
        len(allowed),
        "total md",
        sum(n.endswith(".md") for n in prev),
    )


if __name__ == "__main__":
    commit(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
