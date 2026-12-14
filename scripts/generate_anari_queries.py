#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate or check barney's ANARI object/parameter query snapshot.

This is run by hand (not by the build) whenever a json file in
barney/anari/json changes. The result is one checked-in, backend
independent pair of files in barney/anari/generated_queries/. Its
namespace is the BARNEY_NS macro, so every backend compiles it into its
own namespace.

The list of extensions is _not_ taken from the generated code: each
device builds it in C++ (barney/anari/Extensions.cpp), so it can differ
per backend and per build. The generated query_extensions() is therefore
stripped; this script checks that Extensions.cpp still starts with the
generated list, in the same order, because the generated sourceExtension
info (as ANARI_INT32) is an index into that list.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CONFIG_INCLUDE = '#ifndef BARNEY_NS\n#include "barneyDeviceConfig.h"\n#endif\n'


def generated_extensions(cpp):
    match = re.search(r"const char \*\* query_extensions\(\) \{.*?\n\}\n", cpp, re.S)
    if not match:
        sys.exit("generated code has no query_extensions() - did the generator change?")
    return match, re.findall(r'"([A-Za-z0-9_]+)"', match.group(0))


def postprocess(name, content, extensions_cpp):
    text = content.decode()
    if "namespace BARNEY_NS {" not in text:
        sys.exit(f"{name}: expected 'namespace BARNEY_NS {{' in generated code")
    text = text.replace("#include <anari/anari.h>\n", "#include <anari/anari.h>\n" + CONFIG_INCLUDE, 1)
    if name.endswith(".h"):
        text = re.sub(r"const int extension_count = \d+;\n", "", text)
        text = text.replace("const char ** query_extensions();\n", "")
    else:
        match, generated = generated_extensions(text)
        ours = re.findall(r'"(ANARI_[A-Za-z0-9_]+)"', extensions_cpp.read_text())
        if ours[:len(generated)] != generated:
            sys.exit(f"{extensions_cpp}: the extension list must start with exactly\n  "
                     + "\n  ".join(generated))
        text = text[:match.start()] + text[match.end():]
    return text.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("code_gen", type=Path, help="ANARI SDK share/anari/code_gen directory")
    parser.add_argument("--check", action="store_true", help="compare without changing snapshots")
    args = parser.parse_args()
    code_gen = args.code_gen.resolve()
    generator = code_gen / "generate_queries.py"
    if not generator.is_file():
        parser.error(f"missing generator: {generator}")

    anari = Path(__file__).resolve().parents[1] / "barney" / "anari"
    json = anari / "json"
    destination = anari / "generated_queries"
    stale = []
    with tempfile.TemporaryDirectory(prefix="barney-queries-") as tmp:
        subprocess.run([
            sys.executable, str(generator), "--prefix", "generated",
            "--json", str(code_gen), "--json", str(json),
            "--device", str(json / "barney_device.json"),
            "--namespace", "BARNEY_NS", "--output", tmp,
        ], check=True)
        for name in ("generated_queries.cpp", "generated_queries.h"):
            content = postprocess(name, (Path(tmp) / name).read_bytes(),
                                  anari / "Extensions.cpp")
            target = destination / name
            if target.is_file() and target.read_bytes() == content:
                continue
            if args.check:
                stale.append(str(target.relative_to(anari)))
            else:
                destination.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                print(f"Updated {target.relative_to(anari)}")
    if stale:
        print("Out-of-date queries:\n" + "\n".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
