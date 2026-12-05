# ==============================================================================
# ФАЙЛ: cli.py
# НАЗНАЧЕНИЕ: CLI распределённого протокола: master (split/merge/info) и worker (train-part).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Единая точка входа ``fractal-ai`` (см. ``pyproject.toml``).

Роли (см. `docs/PARALLEL.md`):

    fractal-ai split --source models/model_en --k 3 --out work         # МАСТЕР: нарезать части
    fractal-ai split --source models/model_en --k 60 --out work60       #   k > ветвления корня → иерархически
    fractal-ai train-part --part work/part_0 --epochs 20                # ВОРКЕР: обучить часть
    fractal-ai merge --parts-dir work --out work/merged                 # МАСТЕР: слить (проверив манифест)
    fractal-ai info --model work/merged                                 # любая машина
    fractal-ai classify --model work/merged --word cat --level 2

Воркеру нужен только установленный пакет (``numpy``) и каталог части: ни онтологии, ни ``data/``,
ни остальных исходников. ``merge`` проверяет манифест (состав, ``sha256``, ``schema_version``,
``code_version``) — смешать части разных версий молча нельзя.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from src.berkovich_encoder import BerkovichEncoder
from src.berkovich_model import BerkovichModel
from src.padic_object import build_padic_tree
from src.parallel import (MANIFEST_NAME, hierarchical_split, merge_by_plan,
                          verify_manifest, write_manifest)
from src.runner import add_worker_subparsers

__all__ = ["main", "build_parser"]


def _bfs(child_of_parent, root, limit):
    order, seen, i = [root], {root}, 0
    while i < len(order) and len(order) < limit:
        p = order[i]
        i += 1
        for c in child_of_parent.get(p, ()):
            if c not in seen:
                seen.add(c)
                order.append(c)
                if len(order) >= limit:
                    break
    return order


def _model_from_ontology(args) -> BerkovichModel:
    """Собрать НЕобученную модель из онтологии (нужны данные; только на стороне мастера).

    Импорт онтологии — **ленивый** (внутри функции): воркер-профиль этот импорт не выполняет.
    """
    from src.ontology_io import Ontology, load_ruwordnet, load_wordnet
    from src.tree_ops import single_parent

    onto = (load_ruwordnet(args.db, pos_marker=(args.ru_pos or None))
            if args.lang == "ru" else load_wordnet(args.data_dir))
    sp = single_parent(onto.parents)
    child: dict = {}
    for c, p in sp.items():
        if p is not None:
            child.setdefault(p, []).append(c)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    if args.root in sp:
        root_id = args.root
    else:
        cands = sorted(n for n in onto.node_ids
                       if any(args.root.lower() in w for w in onto.labels.get(n, ())))
        root_id = cands[0] if cands else (roots[0] if roots else onto.node_ids[0])
    nodes = _bfs(child, root_id, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="model", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t = build_padic_tree(sub, synthetic_root=False)
    dim = max(2, t.max_depth)
    enc = BerkovichEncoder(t.n_nodes, dim=dim, q=t.q, seed=args.seed)
    return BerkovichModel(t, enc, lang=args.lang, root=root_id, glosses=onto.glosses)


def cmd_split(args) -> int:
    """МАСТЕР: нарезать модель на ``k`` частей + манифест (или собрать из онтологии).

    Если ``k > ветвления корня`` (или задан ``--hierarchical``) — иерархическое разбиение
    (``hierarchical_split``): дерево раскрывается вглубь, план кладётся в манифест.
    """
    if args.build:
        src = _model_from_ontology(args)
        parent = None
    elif args.source:
        src = BerkovichModel.load(args.source, strict=args.strict)
        parent = args.source
    else:
        raise ValueError("укажите --source <модель> или --build (сборка из онтологии)")
    arity = len(src.tree.children[0]) if src.tree.n_nodes else 0
    hier = bool(getattr(args, "hierarchical", False)) or int(args.k) > arity
    if hier:
        parts, plan = hierarchical_split(src, int(args.k), seed=args.seed)
        kind = "hierarchical"
    else:
        parts, plan = src.split_into_models(int(args.k), seed=args.seed), None
        kind = "split"
    os.makedirs(args.out, exist_ok=True)
    for g, p in enumerate(parts):
        p.save(os.path.join(args.out, f"part_{g}"))
    man = write_manifest(args.out, parts, kind=kind, parent=parent, plan=plan)
    own = {f"part_{g}" for g in range(len(parts))}
    stale = []
    try:
        stale = sorted(name for name in os.listdir(args.out)
                       if os.path.isdir(os.path.join(args.out, name)) and name not in own)
    except OSError:
        stale = []
    if stale:
        print(f"[warn] в {args.out} остались каталоги от прошлых прогонов: {', '.join(stale)} — "
              f"манифест их не учитывает (merge и train-all их игнорируют), "
              f"но лучше удалить или резать в чистый каталог", file=sys.stderr)
    print(json.dumps({"out": args.out, "k": len(parts), "hierarchical": bool(plan),
                      "sizes": [int(p.tree.n_nodes) for p in parts],
                      "manifest": os.path.join(args.out, MANIFEST_NAME),
                      "code_version": man["code_version"], "q": man["q"], "dim": man["dim"]},
                     ensure_ascii=False))
    return 0


def cmd_merge(args) -> int:
    """МАСТЕР: слить части (с проверкой манифеста) и сохранить объединённую модель.

    Если манифест содержит план (``kind='hierarchical'``) — слияние идёт по нему (``merge_by_plan``),
    иначе — плоское ``BerkovichModel.merge``.
    """
    man = verify_manifest(args.parts_dir, require_same_code=not args.allow_code_mismatch)
    parts = {e["path"]: BerkovichModel.load(os.path.join(args.parts_dir, e["path"]),
                                            strict=args.strict)
             for e in man["parts"]}
    plan = man.get("plan")
    if plan and plan.get("kind") == "hierarchical":
        merged = merge_by_plan(plan, parts)
    else:
        merged = BerkovichModel.merge([parts[e["path"]] for e in man["parts"]])
    merged.save(args.out)
    # Контроль точности: внутричастовая d_B неизменна. Сопоставление по id узлов —
    # корректно и для плоского, и для вложенного слияния (части лежат не одним блоком).
    # Проверка на ВЫБОРКЕ пар (по умолчанию 20 000): полный перебор O(n²) на большой части
    # (например k=1: 1000 узлов ≈ 500 000 пар ≈ 100 с) не нужен для поиска грубых расхождений;
    # `--check-sample 0` — полный перебор.
    try:
        sample = int(getattr(args, "check_sample", 20000) or 0)
    except (TypeError, ValueError):
        sample = 20000
    idx = merged.tree.index()
    dev = 0.0
    checked = 0
    rng = np.random.default_rng(0)
    for e in man["parts"]:
        p = parts[e["path"]]
        n = int(p.tree.n_nodes)
        total = n * (n - 1) // 2
        if sample > 0 and total > sample:
            pairs = set()
            while len(pairs) < sample:                 # детерминированная выборка пар
                a = int(rng.integers(0, n))
                b = int(rng.integers(0, n))
                if a != b:
                    pairs.add((a, b) if a < b else (b, a))
            iterable = pairs
        else:
            iterable = ((a, b) for a in range(n) for b in range(a + 1, n))
        for a, b in iterable:
            ia, ib = idx[p.tree.ids[a]], idx[p.tree.ids[b]]
            dev = max(dev, abs(merged.hard_distance(ia, ib) - p.encoder.hard_distance(a, b)))
            checked += 1
    print(json.dumps({"out": args.out, "parts": len(parts), "hierarchical": bool(plan),
                      "n_nodes": int(merged.tree.n_nodes),
                      "max_abs_delta_dB_intra_part": dev,
                      "checked_pairs": checked,
                      "check_full": bool(sample == 0),
                      "info": merged.info()},
                     ensure_ascii=False))
    return 0


def cmd_classify(args) -> int:
    m = BerkovichModel.load(args.model, strict=args.strict)
    res = m.classify(args.word, level=args.level, context=args.context, wsd=bool(args.wsd))
    print(json.dumps({"word": args.word, "n_synsets": len(res), "results": res},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_place(args) -> int:
    m = BerkovichModel.load(args.model, strict=args.strict)
    res = m.place(args.word, level=args.level, k=int(args.k),
                  allow_inductive=not args.no_inductive, context=args.context, wsd=bool(args.wsd))
    print(json.dumps({"word": args.word, "results": res}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Парсер подкоманд: split / train-part / merge / info / classify / place."""
    ap = argparse.ArgumentParser(
        prog="fractal-ai",
        description="p-адический ИИ: параллельный протокол (split → train-part → merge)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("split", help="нарезать модель на k частей + манифест")
    sp.add_argument("--source", default=None, help="сохранённая модель (каталог)")
    sp.add_argument("--build", action="store_true", help="собрать модель из онтологии (нужны data/)")
    sp.add_argument("--data-dir", default=os.path.join("data", "wordnet"))
    sp.add_argument("--db", default=os.path.join("data", "ruwordnet", "ruwordnet.db"))
    sp.add_argument("--ru-pos", default="N")
    sp.add_argument("--lang", default="en", choices=["en", "ru"])
    sp.add_argument("--root", default="animal")
    sp.add_argument("--limit", type=int, default=1000)
    sp.add_argument("--k", type=int, default=2)
    sp.add_argument("--hierarchical", action="store_true",
                    help="иерархическое разбиение: k может превышать ветвление корня")
    sp.add_argument("--out", required=True)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--strict", action="store_true")
    sp.set_defaults(func=cmd_split)

    mg = sub.add_parser("merge", help="[МАСТЕР] слить части из каталога (проверка манифеста)")
    mg.add_argument("--parts-dir", required=True)
    mg.add_argument("--out", required=True)
    mg.add_argument("--allow-code-mismatch", action="store_true")
    mg.add_argument("--check-sample", type=int, default=20000,
                    help="пар для контроля точности (0 = все; на k=1 это ~100 с)")
    mg.add_argument("--strict", action="store_true")
    mg.set_defaults(func=cmd_merge)

    add_worker_subparsers(sub)                     # train-part / info (см. src/runner.py)

    cl = sub.add_parser("classify", help="слово -> узел(ы) + категория")
    cl.add_argument("--model", required=True)
    cl.add_argument("--word", required=True)
    cl.add_argument("--level", type=int, default=None)
    cl.add_argument("--context", default=None)
    cl.add_argument("--wsd", action="store_true")
    cl.add_argument("--strict", action="store_true")
    cl.set_defaults(func=cmd_classify)

    pl = sub.add_parser("place", help="разместить ЛЮБОЕ слово (новое -> индукция)")
    pl.add_argument("--model", required=True)
    pl.add_argument("--word", required=True)
    pl.add_argument("--level", type=int, default=None)
    pl.add_argument("--k", type=int, default=1)
    pl.add_argument("--no-inductive", action="store_true")
    pl.add_argument("--context", default=None)
    pl.add_argument("--wsd", action="store_true")
    pl.add_argument("--strict", action="store_true")
    pl.set_defaults(func=cmd_place)
    return ap


def main(argv=None) -> int:
    """Точка входа ``fractal-ai`` (см. ``pyproject.toml``)."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError) as exc:                  # понятные ошибки протокола
        print(f"[error] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
