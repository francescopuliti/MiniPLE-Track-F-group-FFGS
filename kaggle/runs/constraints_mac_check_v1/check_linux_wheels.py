"""For every name==version in a constraints file, check on PyPI that a file installable on
Linux x86_64 / CPython 3.12 exists (a compatible wheel, or an sdist for pure-Python packages)."""
import json, re, sys, urllib.request
from packaging.tags import Tag, cpython_tags, compatible_tags
from packaging.utils import parse_wheel_filename, canonicalize_name

plats = [f"manylinux_2_{m}_x86_64" for m in range(39, 16, -1)] + ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
ok_tags = set(cpython_tags((3, 12), platforms=plats)) | set(compatible_tags((3, 12), "cp312", platforms=plats))
pins = [l.split("#")[0].strip() for l in open(sys.argv[1])]
pins = [p for p in pins if p]
bad = []
for pin in pins:
    name, ver = pin.split("==")
    url = f"https://pypi.org/pypi/{canonicalize_name(name)}/{ver}/json"
    try:
        data = json.load(urllib.request.urlopen(url, timeout=30))
    except Exception as e:
        bad.append((pin, f"not on PyPI: {e}")); print(f"{pin:40s} MISSING"); continue
    files = [f for f in data["urls"] if not f.get("yanked")]
    wheel = None
    for f in files:
        if f["filename"].endswith(".whl"):
            _, _, _, tags = parse_wheel_filename(f["filename"])
            if tags & ok_tags:
                wheel = f["filename"]; break
    sdist = next((f["filename"] for f in files if f["packagetype"] == "sdist"), None)
    yanked = any(f.get("yanked") for f in data["urls"])
    kind = f"wheel {wheel}" if wheel else (f"sdist only {sdist}" if sdist else "NOTHING FOR LINUX")
    if not wheel and not sdist: bad.append((pin, kind))
    print(f"{pin:40s} {kind}{'  (some files yanked)' if yanked else ''}")
print("\nproblems:", bad if bad else "none")
