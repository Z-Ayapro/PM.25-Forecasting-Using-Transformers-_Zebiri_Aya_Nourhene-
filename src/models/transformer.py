"""Small encoder-only Transformer. Days without a record are masked, so their values can never influence the output."""
import copy, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

MAX_LEN = 60


class Layer(nn.Module):
    """pre-norm encoder layer: attention, then feed-forward of width 2 x d_model with GELU"""
    def __init__(self, d, heads, p):
        super().__init__(); self.h, self.p = heads, p; self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d); self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d); self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d)); self.drop = nn.Dropout(p)

    def forward(self, x, keep):
        B, L, D = x.shape; q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=self.p if self.training else 0.0); x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, L, D))); return x + self.drop(self.ff(self.n2(x)))


class PM25Transformer(nn.Module):
    def __init__(self, channels, d_model=64, num_heads=4, num_layers=2, dropout=.1, calendar=2):
        super().__init__(); self.proj = nn.Linear(channels, d_model); self.pos = nn.Parameter(torch.randn(MAX_LEN, d_model) * .02); self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(Layer(d_model, num_heads, dropout) for _ in range(num_layers)); self.norm = nn.LayerNorm(d_model); self.head = nn.Sequential(nn.Linear(d_model + calendar, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x, mask, cal):
        L = x.shape[1]; h = self.drop(self.proj(x) + self.pos[-L:]); keep = ~mask[:, None, None, :]        # position is counted back from day t
        for l in self.layers: h = l(h, keep)
        return self.head(torch.cat([self.norm(h[:, -1]), cal], -1)).squeeze(-1)


def predict(net, X, M, K, batch=256):
    net.eval()
    with torch.no_grad(): return torch.cat([net(X[i:i + batch], M[i:i + batch], K[i:i + batch]) for i in range(0, len(X), batch)]).numpy()


def train(hp, tr, epochs, seed, T, val=None, report=None):
    """tr = (X, mask, calendar, scaled y) tensors. With val = (X, mask, calendar, function(prediction) -> RMSE): early stopping, best weights restored.
    Returns (net, best epoch, best RMSE)"""
    torch.manual_seed(seed); hp = dict(hp); lr = hp.pop("learning_rate"); X, M, K, y = tr; net = PM25Transformer(X.shape[-1], calendar=K.shape[-1], **hp); opt = torch.optim.AdamW(net.parameters(), lr=lr); g = torch.Generator().manual_seed(seed); best = (np.inf, 0, None); micro = T.get("micro_batch", 128)
    for ep in range(1, epochs + 1):
        net.train()
        for b in torch.randperm(len(X), generator=g).split(T["batch_size"]):
            opt.zero_grad(set_to_none=True)
            for c in b.split(micro): (Fn.mse_loss(net(X[c], M[c], K[c]), y[c], reduction="sum") / len(b)).backward()      # same gradient as the whole batch, less memory traffic
            nn.utils.clip_grad_norm_(net.parameters(), T["clip"]); opt.step()
        if val:
            r = val[3](predict(net, *val[:3]))
            if r < best[0]: best = (r, ep, copy.deepcopy(net.state_dict()))
            if report: report(best[0], ep)
            if ep - best[1] >= T["patience"]: break
    if val: net.load_state_dict(best[2]); return net, best[1], best[0]
    return net, epochs, None
