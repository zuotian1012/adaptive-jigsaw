"""Selective verification using two independent routes around a puzzle square."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from adaptive_jigsaw.solvers.component_search import assemble
from adaptive_jigsaw.solvers.confidence import relative_costs
from autojigsaw.assembly import _as_board, _energy, static_search


def restrict(table, kinds):
    feasible = table.copy()
    borders = kinds == 2
    for side in range(4):
        for across in ((side+1) % 4, (side+3) % 4):
            mismatch = borders[:, across, None] != borders[None, :, across]
            feasible[side, mismatch] = np.inf
    return feasible


def inspect(board, table, kinds):
    if board is None:
        return None, []
    conflicts = []
    bound = 0.0
    for side in (1, 2):
        left = np.flatnonzero(kinds[:, side] != 2)
        right = np.flatnonzero(kinds[:, (side+2) % 4] != 2)
        matrix = table[side][np.ix_(left, right)]
        rows, cols = linear_sum_assignment(matrix)
        bound += matrix[rows, cols].sum()
        match = dict(zip(left[rows], right[cols]))
        pairs = (board[:, :-1], board[:, 1:]) if side == 1 else (board[:-1], board[1:])
        for first, second in zip(*[part.ravel() for part in pairs]):
            if match[first] != second:
                conflicts.append([int(first), side, int(second), int(match[first])])
    return max(0., _energy(board,table)-float(bound)), conflicts


def verify_routes(relative, kinds):
    strength = np.exp(-relative)
    adjusted = relative.copy()
    for side in (1, 2):
        for across in ((side+1) % 4, (side+3) % 4):
            via = strength[across] @ strength[side] @ strength[(across+2) % 4]
            penalty = -np.log(np.clip(via, 1e-6, 1.))
            penalty[kinds[:, across] == 2] = 0.
            adjusted[side] += .35 * penalty
        adjusted[(side+2) % 4] = adjusted[side].T
    return adjusted


def deliberate(geometry, values, table):
    kinds = geometry['kinds']
    grid = int(len(kinds)**.5)
    restricted = restrict(table, kinds)
    relative = relative_costs(restricted)
    first = assemble(kinds, relative)
    board = _as_board(first['pieces'],grid)
    gap, conflicts = inspect(board,restricted,kinds)
    trace = dict(actions=['assemble','check_assignment'], initial_gap=gap,
                 conflicts=conflicts, components=first['components'])
    if gap is not None and gap < 1e-7:
        trace['actions'].append('accept_optimal')
        return first, first, trace
    trace['actions'].append('verify_square_routes')
    evidence = verify_routes(relative,kinds)
    alternative = assemble(kinds,evidence)
    revised = _as_board(alternative['pieces'],grid)
    trace['alternative_components'] = alternative['components']
    if revised is not None and board is not None and np.array_equal(board,revised):
        trace['actions'].append('accept_agreement')
        return first, first, trace
    trace['actions'].append('reopen_search')
    searched, candidates, _ = static_search(geometry, values)
    memory = {}
    for name, proposal in [('initial',board),('revised',revised),*candidates]:
        if proposal is None or proposal.tobytes() in memory:
            continue
        cost = _energy(proposal,restricted)
        if np.isfinite(cost):
            memory[proposal.tobytes()] = (cost, name, proposal)
    if not memory:
        trace['actions'].append('no_legal_board')
        return first, searched, trace
    best_cost, source, best = min(memory.values(),key=lambda item:item[0])
    trace.update(winner=source, hypotheses=[(name,cost) for cost,name,_ in memory.values()],
                 changed_cells=int(np.count_nonzero(board!=best)) if board is not None else grid**2)
    trace['actions'].append('revise' if trace['changed_cells'] else 'retain')
    from autojigsaw.assembly import _as_pieces
    return first, dict(status='ok',pieces=_as_pieces(best)), trace
