"""Local course pipeline."""

import argparse, sys, json, os, shutil, subprocess, hashlib, time
from pathlib import Path
import course, assemble, install
from course import js, dump, digest, valid

HOME = Path(__file__).resolve().parent
REPO = Path("E:/CodexRuntime/XToObsidian")


def cache_root(r):
    return (
        Path("D:/DevCache/tmp/course-md")
        / hashlib.sha256(str(r).lower().encode()).hexdigest()[:14]
    )


def main():
    ap = argparse.ArgumentParser(
        description="Local course materials."
    )
    ap.add_argument(
        "action",
        choices=["scan", "translate", "check", "install", "verify"],
        nargs="?",
        default="scan",
    )
    ap.add_argument("--root", type=Path, default=HOME.parent.parent)
    ap.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    ap.add_argument("--repo", type=Path, default=REPO)
    args = ap.parse_args()
    r = args.root.resolve()
    d = cache_root(r)
    if not r.is_dir():
        raise SystemExit("Course directory does not exist")
    if not any((r / x).is_dir() for x in course.KINDS):
        raise SystemExit("No course folders found")
    profile = r / "配套资料" / ".workflow"
    if not profile.resolve().is_relative_to(r):
        raise SystemExit("Unsafe folder")
    receipt = profile / "installed.json"
    sources = {f.relative_to(r).as_posix(): digest(f) for f in course.collect(r)}
    baseline = (
        js(profile / "sources.json") if (profile / "sources.json").exists() else {}
    )
    diff = sorted(
        key
        for key in sources.keys() | baseline.keys()
        if sources.get(key) != baseline.get(key)
    )
    if diff:
        print("New / changed / removed source files:", diff)
    if args.action == "verify":
        records = js(receipt)
        changed = [
            s for s, h in records.items() if not (r / s).is_file() or digest(r / s) != h
        ]
        print(len(records), "tracked files. Changes or missing:", changed)
        if changed or diff:
            sys.exit(2)
        return
    args.root = r
    args.cache = d
    args.translate = args.action == "translate"
    tasks = course.prepare(r, d)
    catalog = js(d / "inventory.json")
    pending = []
    for kind, key, f, ids in tasks:
        folder = d / key / str(ids[0])
        saved = profile / "blocks" / key / (str(ids[0]) + ".json")
        if valid(saved, ids):
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(saved, folder / "output.json")
        elif not valid(folder / "output.json", ids):
            pending.append((key, f.name, ids[0]))
    print(
        "PDF",
        len(catalog),
        "pages",
        sum(o["total"] for o in catalog),
        "pending blocks",
        len(pending),
        "temporary files",
        d,
    )
    if args.action == "scan":
        for f in sorted({v[1] for v in pending}):
            print("New / pending:", f)
        return
    if any(f not in sources for f in diff):
        raise SystemExit(
            "Source files removed or renamed. Reconcile sources.json and local links before rebuilding."
        )
    if pending and args.translate:
        try:
            course.process(args)
        finally:
            for _, key, _, ids in tasks:
                f = d / key / str(ids[0]) / "output.json"
                if valid(f, ids):
                    dest = profile / "blocks" / key / (str(ids[0]) + ".json")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dest)
    elif pending:
        raise SystemExit("Missing translation blocks. Run translate first.")
    for name in ("sections.json", "fixes.json", "titles.json", "installed.json"):
        dump(d / name, js(profile / name) if (profile / name).exists() else {})
    assemble.main(r, d)
    # 在临时稿上复用已验收的修改。新稿复核后再做公式、链接和安装检查。
    subprocess.run(
        ["node", str(args.repo / "scripts/review-stage.mjs"), str(d), str(profile)],
        cwd=args.repo, check=True,
    )
    report = js(d / "quality.json")
    if len(report["report"]) != sum(c["key"] not in course.FROZEN for c in catalog):
        raise RuntimeError("Incomplete source coverage")
    subprocess.run(
        ["node", "--input-type=module", "-", str(r), str(d)],
        input=(HOME / "validate.mjs").read_bytes(),
        cwd=args.repo,
        check=True,
    )
    qa = js(d / "qa.json")
    print(
        "Output", d / "stage", "review", d / "quality.json", "Markdown", d / "qa.json"
    )
    reviewed = (
        js(profile / "reviewed.json") if (profile / "reviewed.json").exists() else []
    )
    flags = report["issues"] + qa["errors"]
    pending = [v for v in flags if v not in reviewed]
    if pending:
        print("Verify these items against the sources", pending[:4])
        raise SystemExit("Review issues before installing. Source files retained.")
    if args.action != "install":
        return
    for _, key, _, ids in tasks:
        f = d / key / str(ids[0]) / "output.json"
        dest = profile / "blocks" / key / (str(ids[0]) + ".json")
        if not valid(dest, ids):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    if not (profile / "reviewed.json").exists() and flags:
        raise SystemExit("Review required.")
    if sources != {f.relative_to(r).as_posix(): digest(f) for f in course.collect(r)}:
        raise RuntimeError("Sources changed during build.")
    install.commit(r, d)
    profile.mkdir(exist_ok=True)
    dump(profile / "sources.json", sources)
    dump(receipt, js(d / "installed.json"))


if __name__ == "__main__":
    main()
