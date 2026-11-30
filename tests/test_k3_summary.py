# ==============================================================================
# ФАЙЛ: test_k3_summary.py
# НАЗНАЧЕНИЕ: Тесты сводки отчётов K3-v2 (парсер scripts/k3_summary.py).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты агрегатора отчётов K3-v2: парсинг протокола/моделей/вердиктов."""

import importlib.util
import os

_REPORT = (
    "K3-v2 (frozen) | protocol=v2 lang=en root=X nodes=100 edges=99 q=5 "
    "max_depth=3 seeds=[0] epochs=1\n"
    "критерий/правила: docs/K3_V2_CRITERION.md\n"
    "\n"
    "model                  MRR(mean±std)     H@1\n"
    "berk_visib          0.1234±0.0100   0.050\n"
    "poincare            0.0656±0.0100   0.026\n"
    "\n"
    "(A) fair/no-leak  berk_visib   vs poincare  dMRR=+0.0100 CI95_low=+0.0010 => WEAK  [train]\n"
    "[legacy, НЕЧЕСТНО] berk_oracle vs poincare: dMRR=+0.1813 => PASS\n"
)


def _load_module():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "scripts", "k3_summary.py")
    spec = importlib.util.spec_from_file_location("k3_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_k3_v2_report(tmp_path):
    mod = _load_module()
    rep = tmp_path / "k3v2_report.txt"
    rep.write_text(_REPORT, encoding="utf-8")

    meta = mod.parse(str(rep))
    assert meta["protocol"] == "v2" and meta["lang"] == "en" and meta["root"] == "X"
    assert meta["nodes"] == 100 and meta["epochs"] == 1
    assert meta["models"] == {"berk_visib": 0.1234, "poincare": 0.0656}
    assert len(meta["verdicts"]) == 2
    assert "WEAK" in meta["verdicts"][0] and "[legacy]" in meta["verdicts"][1]
