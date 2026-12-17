"""Prepare integer cisTopic indices for large CSR peak matrices."""

import torch


def count_based_sampler(legacy_class, counts, topics, alpha, beta):
    # Binarization depends only on CSR indices. Ignore the count magnitudes.
    class CSRTopic(legacy_class):
        def sc_to_tensor(self):
            self.atac = torch.empty((2, counts.nnz), dtype=torch.long)
            row_sizes = torch.from_numpy(counts.indptr[1:] - counts.indptr[:-1]).long()
            self.atac[0] = torch.repeat_interleave(torch.arange(counts.shape[0]), row_sizes)
            self.atac[1] = torch.from_numpy(counts.indices)

        def create_region_batches(self, atac_cell_batches, cell_array):
            # Keep pointers integer even when the cumulative number of regions
            # across cell batches exceeds the exact integer range of float32.
            boundaries = atac_cell_batches.tolist()
            region_offsets = [0]
            region_parts, count_parts = [], []
            indices = torch.empty(counts.nnz, dtype=torch.int32)
            inverse = torch.empty_like(indices)
            repeated = torch.empty(counts.nnz, dtype=torch.long)
            for start, stop in zip(boundaries, boundaries[1:]):
                peaks, permutation = self.atac[1, start:stop].sort()
                regions, repetitions = peaks.unique_consecutive(return_counts=True)
                indices[start:stop] = permutation
                inverse[start:stop] = permutation.argsort()
                repeated[start:stop] = torch.repeat_interleave(
                    torch.arange(len(regions)), repetitions, output_size=stop - start
                )
                region_offsets.append(region_offsets[-1] + len(regions))
                region_parts.append(regions)
                count_parts.append(repetitions)
            return (torch.cat(region_parts), torch.tensor(region_offsets), torch.cat(count_parts),
                    repeated, indices, inverse)

    class Dimensions:
        shape = counts.shape

    return CSRTopic(Dimensions(), topics, alpha, beta)
