import numpy as np


def normalize_window_6xL(x_6xL: np.ndarray) -> np.ndarray:
    x = np.asarray(x_6xL, dtype=np.float32)
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((x - mean) / std).astype(np.float32)


def _conv1d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int, padding: int) -> np.ndarray:
    if padding > 0:
        x_pad = np.pad(x, ((0, 0), (padding, padding)), mode='constant', constant_values=0.0).astype(np.float32)
    else:
        x_pad = x.astype(np.float32)
    _, _, k = w.shape
    l_out = (x_pad.shape[1] - k) // stride + 1
    idx = np.arange(l_out)[:, None] * stride + np.arange(k)[None, :]
    patches = x_pad[:, idx]
    return (np.einsum('oik,ilk->ol', w, patches) + b[:, None]).astype(np.float32)


def _maxpool1d_np(x: np.ndarray, kernel_size: int, stride: int) -> np.ndarray:
    _, l = x.shape
    l_out = (l - kernel_size) // stride + 1
    idx = np.arange(l_out)[:, None] * stride + np.arange(kernel_size)[None, :]
    return np.max(x[:, idx], axis=2).astype(np.float32)


def _adaptive_avg_pool1d_np(x: np.ndarray, out_len: int) -> np.ndarray:
    c, l = x.shape
    out = np.empty((c, out_len), dtype=np.float32)
    for i in range(out_len):
        s = (i * l) // out_len
        e = ((i + 1) * l + out_len - 1) // out_len
        out[:, i] = np.mean(x[:, s:e], axis=1)
    return out


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    ez = np.exp(z)
    return (ez / np.sum(ez)).astype(np.float32)


class FusedEdgeCNNv7NumPy:
    def __init__(self, wd: dict):
        self.wd = wd

    def predict_proba_single(self, x_norm: np.ndarray) -> np.ndarray:
        d = self.wd
        h = _conv1d_np(x_norm, d['w1'], d['b1'], int(d['s1']), int(d['p1']))
        h = np.maximum(h, 0.0)
        h = _maxpool1d_np(h, int(d['mp1_k']), int(d['mp1_s']))

        h = _conv1d_np(h, d['w2'], d['b2'], int(d['s2']), int(d['p2']))
        h = np.maximum(h, 0.0)
        h = _maxpool1d_np(h, int(d['mp2_k']), int(d['mp2_s']))

        h = _conv1d_np(h, d['w3'], d['b3'], int(d['s3']), int(d['p3']))
        h = np.maximum(h, 0.0)
        h = _adaptive_avg_pool1d_np(h, int(d['pool3_out']))

        logits = d['fc_w'] @ h.reshape(-1) + d['fc_b']
        return _softmax_np(logits)


class FusedEnsemblePredictor:
    def __init__(self, npz_path: str, threshold: float = 0.84, early_exit_threshold: float | None = None):
        npz = np.load(npz_path)
        n_models = int(npz['n_models'])
        self.expected_win = int(npz['window_size']) if 'window_size' in npz else 150
        self.sample_rate_hz = int(npz['sample_rate_hz']) if 'sample_rate_hz' in npz else 100

        self.members = []
        keys = [
            'w1', 'b1', 's1', 'p1', 'mp1_k', 'mp1_s',
            'w2', 'b2', 's2', 'p2', 'mp2_k', 'mp2_s',
            'w3', 'b3', 's3', 'p3', 'pool3_out', 'fc_w', 'fc_b',
        ]
        for idx in range(n_models):
            wd = {k: npz[f'm{idx}_{k}'] for k in keys}
            self.members.append(FusedEdgeCNNv7NumPy(wd))
        npz.close()

        self.n_models = len(self.members)
        self.num_classes = int(self.members[0].wd['fc_b'].shape[0])
        self.threshold = float(threshold)
        self.ee_target = float(early_exit_threshold) if early_exit_threshold is not None else self.threshold
        self.ee_step1 = max(0.0, self.n_models * self.ee_target - (self.n_models - 1))
        self.ee_step2 = max(0.0, self.n_models * self.ee_target - max(0, self.n_models - 2))

    def predict_window(self, raw_window: np.ndarray, use_early_exit: bool = True):
        arr = np.asarray(raw_window, dtype=np.float32)
        if arr.shape == (self.expected_win, 6):
            x_6xL = arr.T
        elif arr.shape == (6, self.expected_win):
            x_6xL = arr
        else:
            raise ValueError(
                f"Ожидалось окно ({self.expected_win}, 6) или (6, {self.expected_win}) "
                f"под {self.sample_rate_hz} Гц, получено {arr.shape}"
            )

        x_norm = normalize_window_6xL(x_6xL)
        acc = np.zeros(self.num_classes, dtype=np.float32)
        for idx, member in enumerate(self.members):
            acc += member.predict_proba_single(x_norm)
            ran = idx + 1
            remaining = self.n_models - ran
            if use_early_exit and remaining > 0:
                max_possible = (float(np.max(acc[1:])) + remaining) / self.n_models
                if max_possible < self.ee_target:
                    probs_partial = (acc / ran).astype(np.float32)
                    return 0, float(probs_partial[0]), probs_partial, ran

        probs = (acc / self.n_models).astype(np.float32)
        cls_id = int(np.argmax(probs))
        return cls_id, float(probs[cls_id]), probs, self.n_models
