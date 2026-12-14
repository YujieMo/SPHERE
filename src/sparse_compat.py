"""Pure-PyTorch CSR fallback for ``torch_sparse``.

When ``torch-sparse`` is installed, SPHERE uses its native C++/CUDA CSR kernels.
On newer PyTorch/CUDA stacks where prebuilt ``torch-sparse`` wheels are absent,
calling :func:`ensure_torch_sparse` transparently registers a drop-in pure-PyTorch
implementation backed by ``torch.sparse.mm`` over CSR tensors with exact autograd.
"""
import sys
import types


def ensure_torch_sparse():
    """Ensure ``torch_sparse`` is importable, installing a pure-PyTorch shim if needed."""
    try:
        import torch_sparse  # noqa: F401
        return True
    except ImportError:
        pass

    import torch

    class _FastCSRMM(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, csr_f, csr_t):
            ctx.csr_t = csr_t
            return torch.sparse.mm(csr_f, x)

        @staticmethod
        def backward(ctx, grad_out):
            return torch.sparse.mm(ctx.csr_t, grad_out), None, None

    class SparseTensor:
        def __init__(self, row=None, col=None, value=None, sparse_sizes=None, _coo=None):
            if _coo is not None:
                self._coo = _coo.coalesce()
            else:
                idx = torch.stack([row.long(), col.long()], dim=0)
                val = (
                    torch.ones(row.numel(), dtype=torch.float32, device=row.device)
                    if value is None
                    else value.float()
                )
                sz = (
                    tuple(sparse_sizes)
                    if sparse_sizes is not None
                    else (int(row.max()) + 1, int(col.max()) + 1)
                )
                self._coo = torch.sparse_coo_tensor(idx, val, size=sz, device=row.device).coalesce()
            self._csr_cache = None

        def _get_csr_pair(self):
            if self._csr_cache is None:
                c = self._coo
                csr_f = c.to_sparse_csr()
                idx_t = torch.stack([c.indices()[1], c.indices()[0]], dim=0)
                csr_t = (
                    torch.sparse_coo_tensor(
                        idx_t, c.values(), size=(c.size(1), c.size(0)), device=c.device
                    )
                    .coalesce()
                    .to_sparse_csr()
                )
                self._csr_cache = (csr_f, csr_t)
            return self._csr_cache

        @classmethod
        def from_torch_sparse_coo_tensor(cls, a):
            return cls(_coo=a.coalesce())

        def coalesce(self):
            return SparseTensor(_coo=self._coo.coalesce())

        def set_diag(self, values=None):
            c = self._coo
            n = min(c.size(0), c.size(1))
            r, col, v = c.indices()[0], c.indices()[1], c.values()
            mask = r != col
            ar = torch.arange(n, dtype=torch.long, device=c.device)
            dv = torch.ones(n, dtype=v.dtype, device=c.device) if values is None else values.to(c.device)
            nr = torch.cat([r[mask], ar])
            nc = torch.cat([col[mask], ar])
            nv = torch.cat([v[mask], dv])
            return SparseTensor(
                _coo=torch.sparse_coo_tensor(torch.stack([nr, nc], 0), nv, size=c.size(), device=c.device)
            )

        def fill_value(self, v):
            c = self._coo
            return SparseTensor(
                _coo=torch.sparse_coo_tensor(
                    c.indices(), torch.full_like(c.values(), float(v)), size=c.size(), device=c.device
                )
            )

        def to(self, *args, **kwargs):
            return SparseTensor(_coo=self._coo.to(*args, **kwargs))

        def cuda(self, *args, **kwargs):
            return SparseTensor(_coo=self._coo.cuda(*args, **kwargs))

        def cpu(self):
            return SparseTensor(_coo=self._coo.cpu())

        def t(self):
            c = self._coo
            idx = torch.stack([c.indices()[1], c.indices()[0]], dim=0)
            return SparseTensor(
                _coo=torch.sparse_coo_tensor(
                    idx, c.values().clone(), size=(c.size(1), c.size(0)), device=c.device
                )
            )

        def sizes(self):
            return list(self._coo.size())

        def sparse_sizes(self):
            return tuple(self._coo.size())

        def size(self, dim=None):
            return self._coo.size() if dim is None else self._coo.size(dim)

        def device(self):
            return self._coo.device

        def coo(self):
            c = self._coo
            return c.indices()[0], c.indices()[1], c.values()

        def nnz(self):
            return int(self._coo._nnz())

        def to_torch_sparse_coo_tensor(self):
            return self._coo

        def __matmul__(self, other):
            return _ts_matmul(self, other)

    def _ts_sum(adj, dim=1):
        c = adj._coo
        row, col, val = c.indices()[0], c.indices()[1], c.values()
        if dim == 1:
            out = torch.zeros(c.size(0), dtype=val.dtype, device=val.device)
            out.scatter_add_(0, row, val)
            return out
        out = torch.zeros(c.size(1), dtype=val.dtype, device=val.device)
        out.scatter_add_(0, col, val)
        return out

    def _ts_mul(adj, vec):
        c = adj._coo
        row, col, val = c.indices()[0], c.indices()[1], c.values()
        if vec.ndim == 2 and vec.size(1) == 1:
            nval = val * vec.squeeze(1)[row]
        elif vec.ndim == 2 and vec.size(0) == 1:
            nval = val * vec.squeeze(0)[col]
        else:
            nval = val * vec[row]
        return SparseTensor(_coo=torch.sparse_coo_tensor(c.indices(), nval, size=c.size(), device=c.device))

    def _ts_matmul(adj, x):
        if x.is_cuda:
            csr_f, csr_t = adj._get_csr_pair()
            return _FastCSRMM.apply(x, csr_f, csr_t)
        return torch.sparse.mm(adj._coo, x)

    def _ts_eye(n, device=None):
        ar = torch.arange(n, dtype=torch.long, device=device)
        return SparseTensor(row=ar, col=ar, sparse_sizes=(n, n))

    mod = types.ModuleType('torch_sparse')
    mod.SparseTensor = SparseTensor
    mod.sum = _ts_sum
    mod.mul = _ts_mul
    mod.matmul = _ts_matmul
    mod.eye = _ts_eye
    sys.modules['torch_sparse'] = mod

    # Ensure SciPy sparse indexing works seamlessly when passed PyTorch index tensors.
    try:
        import scipy.sparse._index as _sp_idx

        _orig_getitem = _sp_idx.IndexMixin.__getitem__

        def _patched_getitem(self, key):
            def _conv(k):
                if isinstance(k, torch.Tensor):
                    return k.detach().cpu().numpy()
                if isinstance(k, tuple):
                    return tuple(_conv(x) for x in k)
                return k

            return _orig_getitem(self, _conv(key))

        _sp_idx.IndexMixin.__getitem__ = _patched_getitem
    except Exception:
        pass

    return False
