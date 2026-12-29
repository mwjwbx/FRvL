"""Energy on complete Fourier shells and a pointwise wake periodogram."""

import numpy as np


def shells(reference, prediction):
    """Return k, reference energy, reconstructed energy and relative velocity error.

    Arrays are vorticities [x,y,time] on a unit periodic square. The mean
    velocity is undetermined. Omit k=0 and incomplete shells near the corners.
    """
    ref, pred = (np.asarray(x, dtype=np.float64) for x in (reference, prediction))
    if (
        ref.ndim != 3
        or ref.shape != pred.shape
        or len(ref) != ref.shape[1]
        or len(ref) < 4
        or not ref.shape[2]
        or not np.isfinite(ref).all()
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Expected matching finite [n,n,time] fields")
    n = len(ref)
    q = np.fft.fftfreq(n) * n
    q2 = q[:, None] ** 2 + q[None, :] ** 2
    bins = np.floor(np.sqrt(q2) + 0.5).astype(int)
    k = np.arange(1, (n + 1) // 2)

    def energies(omega):
        mode = np.mean(abs(omega) ** 2, axis=-1) / np.where(q2 == 0, np.inf, 8 * np.pi**2 * q2)
        return np.bincount(bins.ravel(), weights=mode.ravel())[k]

    a, b = [np.fft.fft2(x, axes=(0, 1), norm="forward") for x in [ref, pred]]
    e = energies(a)
    err = np.sqrt(np.divide(energies(b - a), e, where=e > 0, out=np.full_like(e, np.nan)))
    return k, e, energies(b), err


def wake(signal, dt, diameter, inlet):
    """One-sided PSD, dominant nonzero frequency and Strouhal number.

    Pass a 1D signal over the desired interval. The nominal cylinder diameter
    and inlet speed must use the same length and time units as the solver.
    """
    y = np.asarray(signal, dtype=np.float64)
    if (
        y.ndim != 1
        or y.size < 4
        or not np.isfinite(y).all()
        or not np.isfinite([dt, diameter, inlet]).all()
        or min(dt, diameter, inlet) <= 0
    ):
        raise ValueError("Expected a finite signal and positive physical parameters")
    window = np.hanning(y.size)
    psd = dt * abs(np.fft.rfft(window * (y - y.mean()))) ** 2 / np.sum(window**2)
    psd[1 : (y.size + 1) // 2] *= 2
    if np.ptp(y) == 0 or not np.any(psd[1:]):
        raise ValueError("No oscillatory signal")
    freq = np.fft.rfftfreq(y.size, dt)
    peak = freq[1 + np.argmax(psd[1:])]
    return freq, psd, peak, peak * diameter / inlet
