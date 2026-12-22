"""Rank triggered puzzles using only first-pass information, before labels are known."""
def review_order(records, benefit, budget='time', tie_order=None):
    """records maps ID to grid, valid, conflicts, trigger. benefit maps ID to rescue score.
    For counts take the first K IDs. For time stop the queue at the deadline.
    tie_order may supply the existing hybrid ranking to reproduce archived ties.
    """
    if budget not in ('time','count'):
        raise ValueError(budget)
    ids=[k for k,r in records.items() if int(r['trigger'])]
    tie={k:i for i,k in enumerate(ids if tie_order is None else tie_order)}
    def priority(k):
        r=records[k]
        valid=int(r['valid'])
        return (int(r['grid']) if budget=='time' else 0,valid,
                -float(r['conflicts']) if valid else -float(benefit[k]),tie[k])
    return sorted(ids,key=priority)
