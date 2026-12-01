"""Adapt the frozen E1 evaluator to CUDA without changing its numerical expressions."""

import hashlib
from pathlib import Path
import re
import sys


source_file, output = map(Path, sys.argv[1:])
source = source_file.read_text(encoding="utf-8")
digest = hashlib.sha256(source.encode()).hexdigest()
if digest != "b9cf38e886518832a46ac3942b8cb2881eac8b83372b5a43e02f9e76c69e57ef":
    raise SystemExit(f"Unexpected frozen E1 evaluator SHA256 (LF): {digest}")
header = source_file.parents[1] / "include/e1.h"
header_digest = hashlib.sha256(header.read_text(encoding="utf-8").encode()).hexdigest()
if header_digest != "09d616a013f0db15c6f2cecc02c2d8cbe7dc4d413025a43522f2380eecc5336e":
    raise SystemExit(f"Unexpected frozen E1 interface SHA256 (LF): {header_digest}")
core = source.split("namespace {\n", 1)[1].split("\n}\nE1_API e1_u32", 1)[0]
core = re.sub(r"(?m)^(double |bool |void |V )", r"E1_HD \1", core)
core = core.replace("double& operator[", "E1_HD double& operator[")
core = core.replace("} double operator[", "} E1_HD double operator[")
core = re.sub(r"#if defined\(__clang__\).*?#endif", "    return ::sqrt(x);", core, count=1, flags=re.S)

# Namespace-scope arrays cannot be indexed from both host and device.
# Function-local constexpr arrays preserve the original constants.
constants = "\n".join(re.findall(r"(?m)^const double [AB]\[.*$", core))
core = core.replace(constants + "\n", "")
for name in ("forward", "jacobian", "initial"):
    local_constants = constants.splitlines()[0] if name == "jacobian" else constants
    core, count = re.subn(
        rf"(?m)^(E1_HD .* {name}\([^\n]+\{{)$",
        r"\1\n    " + local_constants.replace("const double", "constexpr double").replace("\n", "\n    "),
        core,
    )
    assert count == 1, name

# A row is thread-local. The kernel commits its requested output lanes once.
for name in ("reset", "evaluate"):
    pattern = rf"(?ms)^E1_HD void {name}\([^\n]+\{{.*?^\}}"
    match = re.search(pattern, core)
    assert match
    block = match.group().replace("E1Output& o,e1_u64 i", "Row& o")
    block = block.replace("e1_u64 i,bool forced,E1Output& o", "bool forced,Row& o")
    block = block.replace("reset(o,i)", "reset(o)")
    block = re.sub(r"o\.(\w+)\[i\]", r"o.\1", block)
    core = core[:match.start()] + block + core[match.end():]

# Identical arithmetic with alternative register and dispatch choices.
core = core.replace("E1_HD void tent(", "template<bool RegisterTent>\nE1_HD void tent(")
core = core.replace("    f=values[k]+(z-k/4.)*slopes[k];", """    const double slope = RegisterTent ? (k==0?3.:(k==1?1.:(k==2?-3.:-1.))) : slopes[k];
    const double base = RegisterTent ? (k==0?0.:(k==1?.75:(k==2?1.:.25))) : values[k];
    f=base+(z-k/4.)*slope;""")
core = core.replace("?slopes[k]:0.;", "?slope:0.;")
core = core.replace(" tent(", " tent<RegisterTent>(").replace(";tent(", ";tent<RegisterTent>(")
core = core.replace("void tent<RegisterTent>(", "void tent(")
for declaration in ("V forward(", "void jacobian(", "V initial("):
    core = core.replace("E1_HD " + declaration, "template<bool RegisterTent>\nE1_HD " + declaration)
core = core.replace("V fy=forward(id,y)", "V fy=forward<RegisterTent>(id,y)")
declaration, evaluate = core.split("E1_HD void evaluate(", 1)
evaluate = evaluate.replace("m.model_id", "map")
evaluate = evaluate.replace("    reset(o);", "    const e1_u32 map = Mode == 2 ? E1_STRONG : m.model_id;\n    reset(o);")
for method in ("initial", "forward", "jacobian"):
    evaluate = evaluate.replace(f"{method}(map", f"{method}<Mode == 2>(map")
evaluate = evaluate.replace(
    "if(!solve3(J,r,step))",
    "if(!(Mode == 0 ? solve3(J,r,step) : scalar_solve3<Mode != 2>(J,r,step)))",
)
core = declaration + "template<int Mode>\nE1_HD void evaluate(" + evaluate
core = core.replace(
    "template<bool RegisterTent>\nE1_HD V initial(",
    '#include "scalar_pivot.inc"\ntemplate<bool RegisterTent>\nE1_HD V initial(',
)
assert "o.iterations[i]" not in core and "reset(o)" in core
output.write_text(f"// E1 evaluator.cpp SHA256 (LF): {digest}\n" + core + "\n", encoding="utf-8")
