"""Agreement statistics between two judges."""
from __future__ import annotations


def cohen_kappa(pairs: list[tuple[int, int]], n_levels: int, weighted: bool = False) -> float | None:
    """Cohen's kappa; with weighted=True, quadratic weights (for ordered levels)."""
    n = len(pairs)
    if n == 0:
        return None
    obs = [[0.0] * n_levels for _ in range(n_levels)]
    for a, b in pairs:
        obs[a][b] += 1 / n
    row = [sum(obs[i]) for i in range(n_levels)]
    col = [sum(obs[i][j] for i in range(n_levels)) for j in range(n_levels)]

    def w(i, j):
        if weighted:
            return ((i - j) ** 2) / ((n_levels - 1) ** 2)
        return 0.0 if i == j else 1.0

    disagree_obs = sum(w(i, j) * obs[i][j] for i in range(n_levels) for j in range(n_levels))
    disagree_exp = sum(w(i, j) * row[i] * col[j] for i in range(n_levels) for j in range(n_levels))
    if disagree_exp == 0:
        return None  # both judges used a single level: kappa is undefined
    return 1 - disagree_obs / disagree_exp


def agreement_report(level_pairs: list[tuple[int, int]],
                     criterion_pairs: list[tuple[dict, dict]] | None = None) -> dict:
    """`level_pairs` are (reference level, our level), both 0-3."""
    n = len(level_pairs)
    if n == 0:
        return {"n_pairs": 0}
    confusion = [[0] * 4 for _ in range(4)]
    for a, b in level_pairs:
        confusion[a][b] += 1
    binary = [(int(a == 3), int(b == 3)) for a, b in level_pairs]
    tp = sum(1 for a, b in binary if a and b)
    ref_pos = sum(a for a, _ in binary)
    our_pos = sum(b for _, b in binary)
    same = total = 0
    for ref, ours in criterion_pairs or []:
        for name, level in (ref or {}).items():
            if ours and name in ours:
                total += 1
                same += int(ours[name] == level)
    return {
        "n_pairs": n,
        "level_exact_agreement": sum(1 for a, b in level_pairs if a == b) / n,
        "level_within_one": sum(1 for a, b in level_pairs if abs(a - b) <= 1) / n,
        "level_cohen_kappa": cohen_kappa(level_pairs, 4),
        "level_weighted_kappa": cohen_kappa(level_pairs, 4, weighted=True),
        "level_confusion": confusion,
        "perfect_vs_rest": {
            "agreement": sum(1 for a, b in binary if a == b) / n,
            "cohen_kappa": cohen_kappa(binary, 2),
            "precision": tp / our_pos if our_pos else None,
            "recall": tp / ref_pos if ref_pos else None,
            "reference_rate": ref_pos / n,
            "our_rate": our_pos / n,
        },
        "criterion_label_agreement": same / total if total else None,
        "n_criterion_labels": total,
    }
