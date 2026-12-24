"""Median imputation and standardisation. fit() must receive training samples only; transform() never re-estimates anything.
A channel that is absent or constant in training (the gases before 2018) carries no learned meaning, so it stays neutral for every later sample."""
import numpy as np
from src.features import CHANNELS
from src import config as C

N_RAW = len(C.VARIABLES)                   # the other channels are 0/1 indicators and sin/cos: not scaled


class WindowPrep:
    """for the Transformer: statistics come from day t of the training samples, so overlapping windows are not counted several times"""
    def fit(self, X, mask, y):
        d = X[:, -1, :N_RAW].astype("float64"); self.dead = np.isnan(d).all(0); self.median = np.where(self.dead, 0, np.nanmedian(np.where(self.dead, 0, d), 0)); d = np.where(np.isnan(d), self.median, d)
        self.mean, self.std = d.mean(0), np.maximum(d.std(0), 1e-12); I = X[:, -1, N_RAW:]; self.frozen = {N_RAW + j: I[0, j] for j in range(I.shape[1]) if (I[:, j] == I[0, j]).all()}; self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y)); return self

    def transform(self, X, mask):
        Z = X.copy(); d = Z[..., :N_RAW]; d = np.where(np.isnan(d), self.median, d); Z[..., :N_RAW] = (d - self.mean) / self.std; Z[..., np.where(self.dead)[0]] = 0
        for j, v in self.frozen.items(): Z[..., j] = v
        Z[mask] = 0; return Z

    def scale_y(self, y): return (y - self.y_mean) / self.y_std
    def unscale_y(self, z): return np.maximum(z * self.y_std + self.y_mean, 0)


class TabularPrep:
    """same rule for the tabular comparators; every PM2.5 history feature that can be absent also gets a flag"""
    def fit(self, F):
        self.columns = [c for c in F if F[c].nunique() > 1]; self.median = F[self.columns].median(); self.flags = [c for c in self.columns if c.startswith("pm25__") and F[c].isna().any()]
        return self.fit_scaler(F)

    def fit_scaler(self, F):
        Z = self._fill(F); self.mean, self.std = Z.mean(), Z.std(ddof=0).replace(0, 1); return self

    def _fill(self, F):
        Z = F[self.columns].fillna(self.median).astype("float64")
        for c in self.flags: Z[c + "_absent"] = F[c].isna().astype(float)
        return Z

    def transform(self, F): return (self._fill(F) - self.mean) / self.std
