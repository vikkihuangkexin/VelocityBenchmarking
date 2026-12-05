"""Regression tests for simulation reference selection and cell alignment."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd

import angle_consistency as angle


class ReferenceAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.references = self.root / "references"
        self.references.mkdir()

    def write_result(self, names, coords):
        path = self.root / "result.h5ad"
        data = ad.AnnData(
            np.zeros((len(names), 1)),
            obs=pd.DataFrame({"milestone": ["Result label"] * len(names)}, index=names),
            obsm={"X_dimred": np.asarray(coords, dtype=float)},
        )
        data.layers["velocity"] = data.X.copy()
        data.write_h5ad(path)
        return path

    def run_simulation(self, path, dataset, **options):
        with (
            patch.object(angle, "compute_velocity_embeddings_generic", return_value=True),
            patch.object(angle, "analyze_simulation_velocity_consistency", return_value={"status": "success"}) as analyze,
        ):
            result = angle.run_unified_angle_consistency(
                data_type="sim", input_h5ad=path, output_dir=self.root / "output",
                method="Test", dataset=dataset, differentiation_paths=[["A", "B"]], **options,
            )
        self.assertEqual(result["status"], "success", result)
        return analyze.call_args.kwargs

    def test_ordinary_simulation_does_not_discover_a_reference(self):
        coords = [[1, 0], [2, 0]]
        path = self.write_result(["cell1", "cell2"], coords)
        with patch.object(angle, "resolve_reference_dir", side_effect=AssertionError("Unexpected reference discovery")):
            run = self.run_simulation(path, "bifurcating_test")

        np.testing.assert_array_equal(run["adata"].obsm["X_dimred"], coords)
        self.assertEqual(run["adata"].obs["milestone"].tolist(), ["Result label", "Result label"])
        self.assertIsNone(run["reference_dir"])
        self.assertFalse(run["use_gt_velocity_enhancement"])

    def test_explicit_reference_uses_correct_repeat(self):
        # Both plain cell names in the result identify the first repeat.
        coords = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        truth = np.arange(8).reshape(4, 2)
        np.savez(
            self.references / "my_simulation_reference_data.npz",
            cell_names=["cell1", "cell2", "cell1", "cell2"],
            cell_names_unique=["cell1", "cell2", "cell1-1", "cell2-1"],
            X_basis=coords, gt_dimred=truth,
        )
        path = self.write_result(["cell1", "cell2"], coords[:2])
        run = self.run_simulation(path, "my_simulation", topology_type="custom", reference_dir=str(self.references))
        np.testing.assert_array_equal(run["adata"].obsm["X_dimred"], coords[:2])
        np.testing.assert_array_equal(run["adata"].obsm["ground_truth_velocity_dimred"], truth[:2])
        self.assertTrue(run["use_gt_velocity_enhancement"])

    def test_reordered_duplicate_result_names_follow_coordinates(self):
        cells, indices, _ = angle.match_cell_indices(
            np.array(["cell1", "cell1"]), np.array(["cell1", "cell1", "cell2"]),
            np.array(["cell1", "cell1-1", "cell2"]),
            source_coordinates=(np.array([[1, 1], [0, 0]]),),
            reference_coordinates=np.array([[0, 0], [1, 1], [2, 1]]),
        )
        np.testing.assert_array_equal(cells, [0, 1])
        np.testing.assert_array_equal(indices, [1, 0])

    def test_repeated_plain_name_without_evidence_is_rejected(self):
        cells, indices, _ = angle.match_cell_indices(
            np.array(["cell1"]), np.array(["cell1", "cell1"]), np.array(["cell1", "cell1-1"]),
        )
        self.assertIsNone(cells)
        self.assertIsNone(indices)

    def test_special_topologies_still_discover_their_references(self):
        coords = np.array([[1, 0], [2, 0]])
        names = ["cell1", "cell2"]
        path = self.write_result(names, coords)
        lineage_dir = self.references / "lineage-tracing"
        lineage_dir.mkdir()
        np.savez(lineage_dir / "lineage-tracing_rep01_reference_data.npz",
                 X_basis=coords, cell_names=names, celltype=["cluster_1", "cluster_2"])
        bursting_dir = self.references / "Bursting-tree"
        bursting_dir.mkdir()
        np.savez(
            bursting_dir / "Bursting-tree_vary-all_cells1800_genes2000_reference_data.npz",
            X_basis=coords, gt_dimred=coords, cell_id=names, edge_id=["edge1", "edge1"],
            cell_time_ref=[0.0, 1.0], milestone_id=["m1", "m2"], lineage_id=["l1", "l1"],
            pop_raw=["p1", "p2"], milestone=["m1", "m2"],
        )
        with patch.object(angle, "resolve_reference_dir", return_value=str(self.references)) as resolve:
            lineage = self.run_simulation(path, "lineage-tracing_rep01")
            bursting = self.run_simulation(path, "Bursting-tree_vary-all_cells1800_genes2000")
        self.assertEqual(resolve.call_count, 2)
        self.assertEqual(lineage["adata"].obs["synthetic_celllabel"].tolist(), ["cluster_1", "cluster_2"])
        np.testing.assert_array_equal(lineage["adata"].obsm["X_umap"], coords)
        self.assertEqual(bursting["adata"].obs["edge_id"].tolist(), ["edge1", "edge1"])
        np.testing.assert_array_equal(bursting["adata"].obsm["ground_truth_velocity_dimred"], coords)


if __name__ == "__main__":
    unittest.main()
