"""Regression tests for finite gene filtering and the ATAC comparison modes."""

from pathlib import Path
import tempfile
import unittest

import anndata as ad
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from groundtruth_correlation import cosine_scores, gene_cosine_scores, read_manifest, score_sample


class GeneSpaceTests(unittest.TestCase):
    def test_shared_gene_mask_excludes_entirely_missing_cells_first(self):
        predicted = np.array([
            [1, 0, np.nan, 2],
            [0, -1, np.nan, np.inf],
            [np.nan, np.nan, np.nan, np.nan],
            [0, 0, np.nan, 9],
            [1, 1, np.nan, 3],
        ])
        truth = np.array([
            [1, 0, 7, 8],
            [0, 1, 7, 8],
            [1, 0, 7, 8],
            [1, 0, 7, 8],
            [1, 1, 7, np.nan],
        ])
        for pred_format, truth_format in (
            (np.asarray, np.asarray), (csr_matrix, csr_matrix),
            (csc_matrix, csr_matrix), (np.asarray, csr_matrix),
            (csr_matrix, np.asarray),
        ):
            with self.subTest(predicted=pred_format, truth=truth_format):
                scores, valid, zeros, missing, genes = gene_cosine_scores(
                    pred_format(predicted), truth_format(truth), chunk_rows=2,
                )
                np.testing.assert_allclose(scores, [1, 0, np.nan, np.nan, 1], atol=1e-14)
                np.testing.assert_array_equal(valid, [True, True, False, False, True])
                self.assertEqual((zeros, missing), (1, 1))
                self.assertEqual(genes, {"n_common_genes": 4, "n_invalid_genes": 2, "n_genes_scored": 2})

    def test_missing_truth_row_keeps_all_other_genes(self):
        predicted = np.array([[1., 0.], [1., 1.], [-1., 0.]])
        truth = np.array([[1., 0.], [np.nan, np.nan], [1., 0.]])
        scores, valid, zeros, missing, genes = gene_cosine_scores(csr_matrix(predicted), csr_matrix(truth))
        np.testing.assert_allclose(scores, [1, np.nan, 0])
        np.testing.assert_array_equal(valid, [True, False, True])
        self.assertEqual((zeros, missing, genes["n_invalid_genes"]), (0, 1, 0))

    def test_finite_data_keeps_previous_scores(self):
        predicted = np.array([[1., 2.], [0., 0.], [-1., 1.]])
        truth = np.array([[2., 1.], [1., 1.], [1., -1.]])
        for convert in (np.asarray, csr_matrix):
            original = cosine_scores(convert(predicted), convert(truth))
            updated = gene_cosine_scores(convert(predicted), convert(truth))
            np.testing.assert_array_equal(updated[0], original[0])
            np.testing.assert_array_equal(updated[1], original[1])
            self.assertEqual(updated[2:4], original[2:4])

    def test_no_finite_common_gene_has_an_explicit_error(self):
        predicted = np.array([[1., np.nan], [np.nan, 1.]])
        truth = np.ones((2, 2))
        with self.assertRaisesRegex(ValueError, "No finite common velocity genes"):
            gene_cosine_scores(csr_matrix(predicted), csr_matrix(truth))

    def test_atac_default_embedding_and_explicit_gene_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            adata = ad.AnnData(np.zeros((2, 3)))
            adata.layers["velocity_gv"] = np.array([[1., 0., np.nan], [-1., 0., np.nan]])
            adata.layers["true_velocity"] = np.array([[1., 0., 100.], [1., 0., 100.]])
            adata.obsm["X_tsne"] = np.array([[0., 0.], [1., 0.]])
            adata.obsm["gv_tsne"] = np.array([[1., 0.], [1., 0.]])
            adata.obsm["true_velocity_tsne"] = np.array([[1., 0.], [1., 0.]])
            adata.write_h5ad(folder / "result.h5ad")
            manifest = folder / "inputs.csv"
            manifest.write_text(
                "modality,method,dataset_id,path,score_space,vkey,gt_vkey,pred_embedding_key\n"
                "atac,GraphVelo,example,result.h5ad,,velocity_gv,,gv_tsne\n"
                "atac,GraphVelo,example,result.h5ad,gene,velocity_gv,true_velocity,\n",
                encoding="utf-8",
            )
            embedding, gene = read_manifest(manifest)
            self.assertEqual(embedding["score_space"], "embedding")
            self.assertEqual(embedding["coord_key"], "X_tsne")
            self.assertEqual(embedding["gt_embedding_key"], "true_velocity_tsne")
            embedding_total, embedding_cells = score_sample(embedding)
            gene_total, gene_cells = score_sample(gene)
            self.assertEqual(embedding_total["mean_cosine"], 1)
            self.assertEqual([cell["score"] for cell in embedding_cells], [1, 1])
            self.assertNotIn("n_invalid_genes", embedding_total)
            self.assertEqual(gene_total["mean_cosine"], 0.5)
            self.assertEqual(gene_total["n_invalid_genes"], 1)
            self.assertEqual([cell["score"] for cell in gene_cells], [1, 0])

    def test_embedding_still_rejects_partially_nonfinite_vectors(self):
        with self.assertRaisesRegex(ValueError, "partially non-finite rows"):
            cosine_scores(np.array([[1., np.nan]]), np.array([[1., 0.]]))


if __name__ == "__main__":
    unittest.main()
