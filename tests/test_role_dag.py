# ==============================================================================
# ФАЙЛ: test_role_dag.py
# НАЗНАЧЕНИЕ: Тесты ролевого DAG (частичный порядок) и расстояния наборов ролей.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``role_dag``: containment-aware метрика валентности (MERU-идея)."""

from src.role_dag import RoleDAG, role_set_distance


def test_role_dag_distance():
    d = RoleDAG()
    assert d.distance("agent", "agent") == 0.0
    assert d.distance("agent", "arg") == 0.5            # arg — предок agent (совместимы)
    assert d.distance("adj", "location") == 0.5          # adj — предок location
    assert d.distance("agent", "patient") == 1.0         # сиблинги под arg (конусы дизъюнктны)
    assert d.distance("location", "instrument") == 1.0   # сиблинги под adj
    assert d.distance("agent", "location") == 1.0


def test_role_set_distance():
    assert role_set_distance(["agent", "patient"], ["agent", "patient"]) == 0.0
    assert role_set_distance(["agent"], ["patient"]) == 1.0
    assert role_set_distance(["arg"], ["agent"]) == 0.5           # широкая роль покрывает узкую
    assert role_set_distance(["adj"], ["location"]) == 0.5
    assert role_set_distance(["agent"], ["agent", "patient"]) == 1.0  # лишняя роль -> 1
    assert role_set_distance(["instrument"], ["location"]) == 1.0     # сиблинги несравнимы
    assert role_set_distance([], []) == 0.0
