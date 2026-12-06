#!/usr/bin/env python3
"""detour_reroute.py -- shorten detoured nets by routing them before the nets in their way.

A net routed after its neighbours has to go around their copper. When a net's
copper is much longer than the straight pad-to-pad span (its pad MST), the
nets whose tracks cross that straight span are usually why. Ripping the
detoured net alone and routing it again takes the same long way, because the
copper in its way is still there.

This tool does what a person does with a push-and-shove router: it clears the
detoured net and the nets crossing its straight span, routes the detoured net
first so it takes the short path, then routes the cleared nets around it.
A trial ships only when the board ends better:

  * no net that was fully connected before is broken after, and
  * the board's total copper (track length plus VIA_COST_MM per via) drops by
    at least MIN_GAIN_MM and by MIN_GAIN_FRACTION of the trial nets' copper,
    and the detoured net itself gets shorter.

Otherwise the trial is thrown away and the board is left as it was. Locked
copper (KiCad `locked`), nets with zones, and protected nets (routed diff
pairs, length-matched groups) are never cleared.

    python3 py_router/detour_reroute.py in.kicad_pcb out.kicad_pcb \\
        [--nets NET ...] [--min-ratio 2.0] [--max-trials 6] \\
        [--time-budget 180] -- <route.py options for the trial routes>

`--nets` limits which detoured nets are tried (default: every routed net);
the nets cleared around them may be any other net that is not fixed. The
options after `--` (layers, widths, clearances, grid) go to both trial
route.py calls. The last output line is `DETOUR_REROUTE_JSON: {...}`.
"""
from __future__ import annotations

#: #937 registry: which door(s) show this tool, and whether it changes
#: the board. Read by krt_registry.py -- by AST, never imported.
KRT_TOOL = {'scope': ['routing'], 'kind': 'actor'}

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from startup_checks import exit_on_error_if_main  # noqa: E402

exit_on_error_if_main(__name__)

from kicad_parser import parse_kicad_pcb  # noqa: E402
from improvement_gate import grade_nets  # noqa: E402
import protected_nets  # noqa: E402

ROUTE_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'route.py')

VIA_COST_MM = 2.0          # one via weighs like 2 mm of track
MIN_MST_MM = 3.0           # spans shorter than this are not worth a trial
MIN_EXCESS_MM = 5.0        # nor are detours adding less than this
MIN_GAIN_MM = 1.0
MIN_GAIN_FRACTION = 0.03
MAX_CLEARED_NETS = 6


Point = Tuple[float, float]


def _mst_edges(points: Sequence[Point]) -> List[Tuple[Point, Point]]:
    uniq = list(dict.fromkeys((round(x, 4), round(y, 4)) for x, y in points))
    n = len(uniq)
    if n < 2:
        return []
    in_tree = [False] * n
    dist = [math.inf] * n
    parent = [-1] * n
    dist[0] = 0.0
    edges = []
    for _ in range(n):
        u = min((i for i in range(n) if not in_tree[i]), key=lambda i: dist[i])
        in_tree[u] = True
        if parent[u] >= 0:
            edges.append((uniq[parent[u]], uniq[u]))
        for v in range(n):
            if not in_tree[v]:
                d = math.hypot(uniq[v][0] - uniq[u][0], uniq[v][1] - uniq[u][1])
                if d < dist[v]:
                    dist[v] = d
                    parent[v] = u
    return edges


def _cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (orient(c, d, a) * orient(c, d, b) < 0
            and orient(a, b, c) * orient(a, b, d) < 0)


class Board:
    """The numbers a trial is judged on, read from one board file."""

    def __init__(self, path: str):
        self.path = path
        self.pcb = parse_kicad_pcb(path)
        self.name = {nid: net.name for nid, net in self.pcb.nets.items()}
        self.id_of = {name: nid for nid, name in self.name.items()}
        self.length: Dict[int, float] = {}
        self.vias: Dict[int, int] = {}
        self.locked: Set[int] = set()
        for s in self.pcb.segments:
            self.length[s.net_id] = self.length.get(s.net_id, 0.0) + math.hypot(
                s.end_x - s.start_x, s.end_y - s.start_y)
            if getattr(s, 'locked', False):
                self.locked.add(s.net_id)
        for v in self.pcb.vias:
            self.vias[v.net_id] = self.vias.get(v.net_id, 0) + 1
            if getattr(v, 'locked', False):
                self.locked.add(v.net_id)
        self.zone_nets = {z.net_id for z in self.pcb.zones if z.net_id}
        try:
            prot = protected_nets.read_for_pcb_data(self.pcb, path)
        except Exception:
            prot = {}
        self.protected = {self.id_of[n] for n in prot if n in self.id_of}
        nets = [nid for nid, pads in (self.pcb.pads_by_net or {}).items() if nid and len(pads) >= 2]
        self.grades = grade_nets(self.pcb, nets)

    def pads(self, nid: int) -> List[Point]:
        return [(p.global_x, p.global_y) for p in (self.pcb.pads_by_net or {}).get(nid, [])]

    def cost(self, nid: int) -> float:
        return self.length.get(nid, 0.0) + VIA_COST_MM * self.vias.get(nid, 0)

    def total_cost(self) -> float:
        return sum(self.cost(nid) for nid in set(self.length) | set(self.vias) if nid)

    def connected(self) -> Set[int]:
        return {nid for nid, g in self.grades.items() if not g['broken']}

    def movable(self, nid: int) -> bool:
        return bool(nid) and nid not in self.locked and nid not in self.zone_nets and nid not in self.protected

    def detoured(self, scope: Optional[Set[str]], min_ratio: float) -> List[Tuple[float, int, float, float]]:
        out = []
        for nid, length in self.length.items():
            if not self.movable(nid) or nid not in self.connected():
                continue
            if scope is not None and self.name.get(nid) not in scope:
                continue
            mst = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in _mst_edges(self.pads(nid)))
            if mst < MIN_MST_MM or length < min_ratio * mst or length - mst < MIN_EXCESS_MM:
                continue
            out.append((length - mst, nid, length, mst))
        return sorted(out, reverse=True)

    def crossing(self, nid: int) -> List[int]:
        counts: Dict[int, int] = {}
        for a, b in _mst_edges(self.pads(nid)):
            lo_x, hi_x = min(a[0], b[0]), max(a[0], b[0])
            lo_y, hi_y = min(a[1], b[1]), max(a[1], b[1])
            for s in self.pcb.segments:
                o = s.net_id
                if o == nid or not self.movable(o):
                    continue
                if (max(s.start_x, s.end_x) < lo_x or min(s.start_x, s.end_x) > hi_x
                        or max(s.start_y, s.end_y) < lo_y or min(s.start_y, s.end_y) > hi_y):
                    continue
                if _cross(a, b, (s.start_x, s.start_y), (s.end_x, s.end_y)):
                    counts[o] = counts.get(o, 0) + 1
        return [o for o, _ in sorted(counts.items(), key=lambda kv: -kv[1])][:MAX_CLEARED_NETS]


def _route(args: List[str], env: Dict[str, str], timeout: float) -> Tuple[int, str]:
    try:
        res = subprocess.run([sys.executable, ROUTE_PY, *args], capture_output=True, text=True,
                             env=env, timeout=max(10.0, timeout))
        return res.returncode, (res.stdout or '')[-1500:] + (res.stderr or '')[-1500:]
    except subprocess.TimeoutExpired:
        return 124, 'timed out'


def _copy_board(src: str, dst: str) -> None:
    """Copy a board with its sibling project and rule files."""
    shutil.copyfile(src, dst)
    sb, db = os.path.splitext(src)[0], os.path.splitext(dst)[0]
    for ext in ('.kicad_pro', '.kicad_dru', '.kicad_prl'):
        if os.path.exists(sb + ext):
            shutil.copyfile(sb + ext, db + ext)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    route_args: List[str] = []
    if '--' in argv:
        i = argv.index('--')
        argv, route_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('input_file')
    ap.add_argument('output_file')
    ap.add_argument('--nets', nargs='+', default=None, help='Detoured nets to try (default: every routed net).')
    ap.add_argument('--min-ratio', type=float, default=2.0,
                    help='Try a net whose copper is at least this many times its pad MST (default 2.0).')
    ap.add_argument('--max-trials', type=int, default=6)
    ap.add_argument('--time-budget', type=float, default=180.0, help='Seconds for all trials (default 180).')
    ns = ap.parse_args(argv)

    started = time.time()
    work = tempfile.mkdtemp(prefix='krt-detour-', dir=os.path.dirname(os.path.abspath(ns.output_file)))
    current = os.path.join(work, 'current.kicad_pcb')
    _copy_board(ns.input_file, current)
    board = Board(current)
    scope = set(ns.nets) if ns.nets else None
    candidates = board.detoured(scope, ns.min_ratio)
    trials = []
    tried: Set[str] = set()
    env_keep = {**os.environ, 'KICAD_RIP_PREEXISTING': '0', 'KICAD_FINALIZE_RIP': '0'}

    while candidates and len(trials) < ns.max_trials:
        left = ns.time_budget - (time.time() - started)
        if left <= 15:
            break
        _, nid, length, mst = candidates.pop(0)
        net = board.name[nid]
        if net in tried:
            continue
        tried.add(net)
        cleared = [board.name[o] for o in board.crossing(nid)]
        if not cleared:
            continue
        group = [net, *cleared]
        trial = {'net': net, 'lengthMm': round(length, 2), 'mstMm': round(mst, 2), 'cleared': cleared}
        stripped = os.path.join(work, 'stripped.kicad_pcb')
        first = os.path.join(work, 'first.kicad_pcb')
        second = os.path.join(work, 'second.kicad_pcb')
        code, log = _route([current, stripped, '--nets', *group, '--undo'], dict(os.environ), left)
        if code == 0 and os.path.exists(stripped):
            # The detoured net goes first, alone, so the cleared span is its own.
            code, log = _route([stripped, first, '--nets', net, *route_args], dict(os.environ),
                               ns.time_budget - (time.time() - started))
        if code == 0 and os.path.exists(first):
            # The cleared nets route around it and may not rip it again.
            code, log = _route([first, second, '--nets', *cleared, *route_args], env_keep,
                               ns.time_budget - (time.time() - started))
        if code != 0 or not os.path.exists(second):
            trial.update(result='route_failed', log=log[-400:])
            trials.append(trial)
            continue
        after = Board(second)
        lost = sorted(board.name[n] for n in board.connected() - after.connected())
        before_group = sum(board.cost(board.id_of[n]) for n in group)
        gain = board.total_cost() - after.total_cost()
        own_after = after.length.get(after.id_of.get(net, -1), math.inf)
        trial.update(lengthAfterMm=round(own_after, 2) if math.isfinite(own_after) else None,
                     gainMm=round(gain, 2), lost=lost)
        if lost:
            trial['result'] = 'rejected_lost_connections'
        elif own_after >= length - 1e-3:
            trial['result'] = 'rejected_not_shorter'
        elif gain < max(MIN_GAIN_MM, MIN_GAIN_FRACTION * before_group):
            trial['result'] = 'rejected_no_gain'
        else:
            trial['result'] = 'kept'
            _copy_board(second, current)
            board = Board(current)
            candidates = [c for c in board.detoured(scope, ns.min_ratio) if board.name[c[1]] not in tried]
        trials.append(trial)
        print(f"{net}: {trial['result']} ({trial['lengthMm']} -> {trial.get('lengthAfterMm')} mm, "
              f"cleared {', '.join(cleared)})", flush=True)

    _copy_board(current, ns.output_file)
    shutil.rmtree(work, ignore_errors=True)
    kept = [t for t in trials if t.get('result') == 'kept']
    print('DETOUR_REROUTE_JSON: ' + json.dumps({
        'kept': len(kept), 'tried': len(trials), 'seconds': round(time.time() - started, 1), 'trials': trials,
    }), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
