"""Pure-PyTorch stand-in for the KNN_CUDA package.

GauHuman imports `from knn_cuda import KNN`, but KNN_CUDA's download link now returns 404.
setup_gauhuman.py copies this file to GauHuman/knn_cuda/__init__.py so that import still works.
"""
import torch


# Find the k nearest reference points of each query point, like KNN_CUDA's KNN.
class KNN(torch.nn.Module):
    # chunk = how many query points to compare at once, to limit memory
    def __init__(self, k, transpose_mode=False, chunk=4096):
        super().__init__()
        self.k = k
        self.transpose_mode = transpose_mode
        self.chunk = chunk

    # returns the distances and indices of the k nearest ref points for each query point
    @torch.no_grad()
    def forward(self, ref, query):
        # Work in [B, N, D] layout; without transpose_mode, KNN_CUDA takes [B, D, N].
        if not self.transpose_mode:
            ref, query = ref.transpose(1, 2), query.transpose(1, 2)
        ref = ref.contiguous().float()
        query = query.contiguous().float()

        # Compare each chunk of queries with every reference point, using exact distances, and keep the k nearest.
        dists, idxs = [], []
        for start in range(0, query.shape[1], self.chunk):
            d = torch.cdist(query[:, start:start + self.chunk], ref,
                            compute_mode="donot_use_mm_for_euclid_dist")
            dist, idx = d.topk(self.k, dim=-1, largest=False, sorted=True)
            dists.append(dist)
            idxs.append(idx)
        dist, idx = torch.cat(dists, 1), torch.cat(idxs, 1)

        # Return them in the layout they came in.
        if not self.transpose_mode:
            dist, idx = dist.transpose(1, 2), idx.transpose(1, 2)
        return dist, idx
