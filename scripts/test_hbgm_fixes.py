"""Synthetic regressions for hierarchy, expiry, and gated assignment.

Run: python -B scripts/test_hbgm_fixes.py
Uses only NumPy/SciPy and synthetic detections; never loads dataset artifacts.
"""
import unittest

import numpy as np

from hbgm import ACTIVE, HBGM, LOST, OOCV, Track
from validate_paper_modules import BOX, E1, E2, FAR, bank_hierarchy, ids, step

CAPACITY = [3, 1, 1, 1, 1, 1, 1]


def optimal_assignment(cost, threshold):
    """Independent exhaustive oracle: maximize size, then minimize original cost."""
    best = (0, 0.0)

    def visit(row, used, size, total):
        nonlocal best
        if row == cost.shape[0]:
            if size > best[0] or (size == best[0] and total < best[1]):
                best = size, total
            return
        visit(row + 1, used, size, total)
        for col in range(cost.shape[1]):
            value = cost[row, col]
            if col not in used and np.isfinite(value) and value < threshold:
                visit(row + 1, used | {col}, size + 1, total + float(value))

    visit(0, set(), 0, 0.0)
    return best


class AssignmentTests(unittest.TestCase):
    def assert_assignment(self, cost, threshold):
        original = cost.copy()
        matches, unmatched_rows, unmatched_cols = HBGM(1)._assign(cost, threshold)
        np.testing.assert_equal(cost, original)
        rows, cols = [i for i, _ in matches], [j for _, j in matches]
        self.assertEqual(len(rows), len(set(rows)))
        self.assertEqual(len(cols), len(set(cols)))
        self.assertEqual(unmatched_rows, sorted(set(range(cost.shape[0])) - set(rows)))
        self.assertEqual(unmatched_cols, sorted(set(range(cost.shape[1])) - set(cols)))
        self.assertTrue(all(np.isfinite(cost[i, j]) and cost[i, j] < threshold for i, j in matches))
        size, total = optimal_assignment(cost, threshold)
        self.assertEqual(len(matches), size)
        self.assertAlmostEqual(sum(float(cost[i, j]) for i, j in matches), total, places=9)
        return matches

    def test_threshold_counterexample(self):
        matches = self.assert_assignment(np.array([[0.0, 0.79], [0.79, 0.81]]), 0.8)
        self.assertEqual(matches, [(0, 1), (1, 0)])

    def test_empty_blocked_and_exact_threshold(self):
        for shape in [(0, 0), (0, 3), (3, 0)]:
            with self.subTest(shape=shape):
                self.assert_assignment(np.empty(shape), 0.8)
        self.assert_assignment(np.full((3, 2), np.inf), np.inf)
        self.assert_assignment(np.array([[np.nan, np.inf], [-np.inf, 0.8]]), 0.8)
        self.assert_assignment(np.array([[0.8, 0.79], [0.81, np.nan]]), 0.8)

    def test_rectangular_cost_and_cardinality(self):
        matrices = [np.array([[0.2, 0.1, np.inf], [0.1, 0.4, 0.2]]),
                    np.array([[0.0, 0.4], [0.2, np.inf], [0.1, np.inf]]),
                    np.array([[-10.0, -1.0], [-1.0, np.inf]]), np.zeros((3, 4))]
        for matrix in matrices:
            for cost in [matrix, matrix.T]:
                with self.subTest(cost=cost.tolist()):
                    self.assert_assignment(cost, np.inf)

    def test_seeded_small_matrices_against_exhaustive_oracle(self):
        rng = np.random.default_rng(20261115)
        for rows in range(1, 5):
            for cols in range(1, 5):
                for trial in range(12):
                    cost = rng.integers(-10, 20, size=(rows, cols)).astype(float) / 10
                    cost[rng.random(cost.shape) < 0.3] = np.inf
                    threshold = 0.8 if trial % 2 else np.inf
                    with self.subTest(rows=rows, cols=cols, trial=trial):
                        self.assert_assignment(cost, threshold)

    def test_large_finite_costs_do_not_overflow(self):
        cost = np.array([[-1e308, 1e308], [0.0, np.inf]])
        with np.errstate(over="raise", invalid="raise"):
            self.assertEqual(HBGM(1)._assign(cost, np.inf)[0], [(0, 1), (1, 0)])


class ExpiryTests(unittest.TestCase):
    def test_inclusive_boundary_and_first_expired_frame(self):
        for fps in (1, 25):
            for offset in (0, 1):
                with self.subTest(fps=fps, offset=offset):
                    tr = HBGM(fps)
                    step(tr, 0, [(BOX, 0.9, 0, E1)])
                    before = ids(tr.tracks[0])
                    reappearance = int(5 * fps) + offset
                    for t in range(1, reappearance):
                        step(tr, t)
                    step(tr, reappearance, [(BOX, 0.9, 0, E1)])
                    after = ids(tr.tracks[0])
                    self.assertEqual(after[1:], before[1:])
                    self.assertEqual(after[0] == before[0], offset == 0)
                    self.assertEqual(tr.tracks[0].state, ACTIVE)

    def test_expiry_without_detection(self):
        tr = HBGM(1)
        step(tr, 0, [(BOX, 0.9, 0, E1)])
        for t in range(1, 6):
            step(tr, t)
        self.assertEqual(tr.tracks[0].state, LOST)
        step(tr, 6)
        self.assertEqual(tr.tracks[0].state, OOCV)

    def test_expiry_runs_between_keyframes(self):
        tr = HBGM(25, kf_sec=1.0, ema_sec=True)
        step(tr, 0, [(BOX, 0.9, 0, E1)])
        before = ids(tr.tracks[0])
        for t in range(1, 126):
            step(tr, t)
        for t in range(126, 150):
            step(tr, t, [(BOX, 0.9, 0, E1)])
            self.assertEqual(tr.tracks[0].state, OOCV)
        step(tr, 150, [(BOX, 0.9, 0, E1)])
        after = ids(tr.tracks[0])
        self.assertNotEqual(after[0], before[0])
        self.assertEqual(after[1:], before[1:])


class HierarchyTests(unittest.TestCase):
    def assert_hierarchy(self, rows):
        rows = np.asarray(rows).reshape(-1, 9)
        for col in (1, 2, 3):
            keys = [(int(r[0]), int(r[col])) for r in rows]
            self.assertEqual(len(keys), len(set(keys)), f"duplicate identity in column {col}")
        for child, parent in [(1, 2), (2, 3)]:
            for identity in np.unique(rows[:, child]):
                parents = np.unique(rows[rows[:, child] == identity, parent])
                self.assertEqual(len(parents), 1, f"child {identity} in column {child}: parents {parents}")

    def test_free_slot_migration_starts_new_children_preserving_history(self):
        tr = HBGM(1, iop_bank=CAPACITY)
        step(tr, 0, [(BOX, 0.9, 1, E1), (FAR, 0.9, 1, E2)])
        old_rows = list(tr.history)
        migrating = tr.tracks[1]
        before = ids(migrating)
        step(tr, 1, [(FAR, 0.9, 1, E2), (BOX, 0.9, 2, E1)])
        after = ids(migrating)
        self.assertEqual(after[2], 1)
        self.assertNotEqual(after[0], before[0])
        self.assertNotEqual(after[1], before[1])
        self.assertEqual(tr.history[:len(old_rows)], old_rows)
        self.assert_hierarchy(tr.outputs(1))

    def test_selected_stitching_preserves_repaired_hierarchy(self):
        passed, evidence = bank_hierarchy()
        self.assertTrue(passed, evidence)
        for key in ("rows_t_vis_icorp_iop", "rows_after_selected_stitching"):
            rows = [r + [0, 0, 1, 1, 0.9] for r in evidence[key]]
            self.assert_hierarchy(rows)

    def test_lost_holder_merge_inherits_complete_tuple(self):
        tr = HBGM(1, iop_bank=CAPACITY)
        step(tr, 0, [(BOX, 0.9, 1, E1), (FAR, 0.9, 1, E2)])
        holder, migrating = tr.tracks
        expected = ids(holder)
        step(tr, 1, [(FAR, 0.9, 1, E2)])
        self.assertEqual(ids(migrating), expected)
        self.assertNotIn(holder, tr.tracks)
        self.assert_hierarchy(tr.outputs(1))

    def test_occupied_capacity_slot_is_not_taken(self):
        tr = HBGM(1, iop_bank=CAPACITY)
        detections = [(BOX, 0.9, 1, E1), (FAR, 0.9, 1, E2)]
        step(tr, 0, detections)
        before = [ids(track) for track in tr.tracks]
        step(tr, 1, detections)
        self.assertEqual([ids(track) for track in tr.tracks], before)
        self.assert_hierarchy(tr.outputs(1))

    def test_class_consensus_parent_change_starts_new_children(self):
        tr = HBGM(1, iop_bank=CAPACITY, cls_pen=0.1)
        step(tr, 0, [(BOX, 0.9, 0, E1)])
        before = ids(tr.tracks[0])
        step(tr, 1, [(BOX, 0.99, 1, E1)])
        after = ids(tr.tracks[0])
        self.assertTrue(all(a != b for a, b in zip(before, after)))
        self.assert_hierarchy(tr.outputs(1))

    def test_oocv_recovery_with_reallocated_parent(self):
        tr = HBGM(1, iop_bank=CAPACITY)
        old = Track((1, 1, 1), np.array(BOX), np.array(E1), 0, 0, OOCV)
        holder = Track((2, 2, 1), np.array(FAR), np.array(E2), 0, 6, ACTIVE)
        tr.tracks = [old, holder]
        tr.next = dict(vis=2, icorp=2, iop=1)
        tr.slots = {0: {1: np.array(E2)}}
        tr.history = [(0, 1, 1, 1, *BOX, 0.9), (6, 2, 2, 1, *FAR, 0.9)]
        step(tr, 7, [(BOX, 0.9, 0, E1), (FAR, 0.9, 0, E2)])
        self.assertNotEqual(old.iop, 1)
        self.assertNotEqual(old.icorp, 1)
        self.assertNotEqual(old.vis, 1)
        self.assert_hierarchy(tr.outputs(1))

    def test_seeded_sequences_have_unique_nested_ids(self):
        for fps, keyframe, consensus in [(1, None, None), (25, None, None), (25, 1.0, 0.1)]:
            with self.subTest(fps=fps, keyframe=keyframe, consensus=consensus):
                rng = np.random.default_rng(11)
                tr = HBGM(fps, iop_bank=CAPACITY, kf_sec=keyframe, cls_pen=consensus, birth_conf=0.3)
                for t in range(200):
                    detections = []
                    for _ in range(int(rng.integers(0, 5))):
                        x = float(rng.integers(0, 5) * 30)
                        angle = float(rng.uniform(0, 2 * np.pi))
                        detections.append(([x, 0, x + 10, 10], float(rng.uniform(0.3, 1)),
                                           int(rng.integers(0, 3)), [np.cos(angle), np.sin(angle)]))
                    step(tr, t, detections)
                self.assert_hierarchy(tr.outputs(fps))


if __name__ == "__main__":
    unittest.main(verbosity=2)
