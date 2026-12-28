"""The sample code printed in the README and in the quickstart runs and finds the true coefficients."""
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

ROOT = Path(__file__).resolve().parents[1]


def readme_code() -> str:
    section = (ROOT / "README.md").read_text(encoding="utf-8").split("## Quick Start", 1)[1]
    return re.search(r"```python\n(.*?)```", section, re.S).group(1)


def quickstart_code() -> str:
    text = (ROOT / "docs" / "quickstart.rst").read_text(encoding="utf-8")
    blocks = re.findall(r"\.\. code-block:: python\n\n((?:   .*\n|\n)+)", text)
    return "".join(textwrap.dedent(block) for block in blocks[:2])


@pytest.mark.filterwarnings("ignore:compute_orthogonal_basis:UserWarning")
@pytest.mark.parametrize("code", [readme_code, quickstart_code])
def test_printed_code_finds_the_true_coefficients(code):
    names = {}
    exec(compile(code(), code.__name__, "exec"), names)
    plt.close("all")
    for name in ("beta", "ax", "ay", "gamma1", "gamma2"):
        true = float(names["d"][f"{name}_true"])
        assert names["result"][name] == pytest.approx(true, rel=0.02), name
