"""Adaptation schedule helper used by manifold_transfer posterior updates."""


def adaptation_due(count, last_update, warmup_count):
    if count <= 100 or count == warmup_count:
        return True
    if count <= 200:
        return count % 2 == 0
    return count - last_update >= max(10, count // 20)
