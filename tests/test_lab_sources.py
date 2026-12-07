"""Lab sources compile in principle: CUDA files type-check with g++ against mock CUDA headers (launch
configurations stripped), and Python lab scripts byte-compile. Skips the CUDA part when g++ is absent."""
import py_compile
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MOCK = Path(__file__).resolve().parent / "mockcuda"
CU = sorted(ROOT.glob("courses/*/labs/*/*.cu"))
PY = sorted(p for p in ROOT.glob("courses/*/labs/**/*.py"))


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize("src", CU, ids=lambda p: str(p.relative_to(ROOT)))
def test_cuda_source_type_checks(src):
    text = re.sub(r"<<<[^;]*?>>>\s*\(", "(", src.read_text())       # kernel<<<...>>>(args) -> kernel(args)
    common = src.parent.parent / "common"
    with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as f:
        f.write(text)
        tmp = f.name
    cmd = ["g++", "-std=c++17", "-fsyntax-only", "-Wno-unknown-pragmas", f"-I{MOCK}", f"-I{common}", f"-I{src.parent}", "-x", "c++", tmp]
    res = subprocess.run(cmd, capture_output=True, text=True)
    Path(tmp).unlink()
    assert res.returncode == 0, res.stderr[-3000:]


@pytest.mark.parametrize("src", PY, ids=lambda p: str(p.relative_to(ROOT)))
def test_python_lab_compiles(src):
    py_compile.compile(str(src), doraise=True, cfile=str(Path(tempfile.gettempdir()) / (src.stem + ".pyc")))
