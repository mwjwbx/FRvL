"""Field and spatial-mean errors, noise sensitivity, kinetic energy and wake spectra."""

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


def wake_region(field, dt, diameter=0.16, center=(0.2, 0.5)):
    """Mean of pointwise one-sided spectra between one and four diameters downstream.

    Input vorticity has shape [X,Y,time] over the selected interval. The
    indexed unit square includes x=i/n and y=j/n. Include observed sites.
    """
    w = np.asarray(field, dtype=np.float64)
    if w.ndim != 3 or w.shape[2] < 4 or not np.isfinite(w).all():
        raise ValueError("Expected finite vorticity [X,Y,T] on the unit square")
    if min(dt, diameter) <= 0 or not np.isfinite([dt, diameter, *center]).all():
        raise ValueError("Check physical parameters")
    x, y = np.indices(w.shape[:2]) / np.array(w.shape[:2])[:, None, None]
    keep = (
        (x >= center[0] + diameter)
        & (x <= center[0] + 4 * diameter)
        & (abs(y - center[1]) <= diameter)
    )
    if not keep.any():
        raise ValueError("No grid sites in the specified wake")
    from scipy.signal import periodogram

    f, p = periodogram(
        w[keep],
        fs=1 / dt,
        window=np.hanning(w.shape[2]),
        detrend="constant",
        scaling="density",
        axis=-1,
    )
    return f, p.mean(axis=0), int(keep.sum())

def mean_vorticity_error(reference, prediction):
    """Absolute discrepancy of spatial means per frame and its time average.

    Both arrays contain [x, y, time] vorticity on the same uniform periodic
    grid. Use the target time interval only. Spatial errors can cancel.
    """
    ref, pred = (np.asarray(a, dtype=np.float64) for a in (reference, prediction))
    if (
        ref.ndim != 3 or ref.shape != pred.shape or not ref.size
        or not np.isfinite(ref).all() or not np.isfinite(pred).all()
    ):
        raise ValueError("Expected matching finite [x,y,time] vorticity arrays")
    err = np.abs(pred.mean(axis=(0, 1)) - ref.mean(axis=(0, 1)))
    return err, float(err.mean())


def post_history_error(reference, prediction, *, history, frames=50, valid=None):
    """Joint relative L2 on the next frames of an aligned pair, time last.

    history counts leading frames to exclude from both arrays. The optional
    spatial boolean mask selects the valid fluid domain at all times.
    """
    ref, pred = map(np.asarray, (reference, prediction))
    if ref.ndim < 2 or ref.shape != pred.shape:
        raise ValueError("Expected matching space-time arrays")
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer))
           for n in (history, frames)):
        raise ValueError("History and frame counts must be integers")
    if history < 0 or frames < 1 or history + frames > ref.shape[-1]:
        raise ValueError("Requested interval is unavailable")
    t = slice(history, history + frames)
    x, y = (a[..., t].astype(np.float64, copy=False) for a in (ref, pred))
    if valid is not None:
        mask = np.asarray(valid)
        if mask.dtype != np.bool_ or mask.shape != ref.shape[:-1]:
            raise ValueError("Expected a boolean mask over spatial indices")
        x, y = x[mask], y[mask]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite entry in evaluated domain")
    scale = np.linalg.norm(x)
    if scale == 0:
        raise ValueError("Relative error requires a nonzero reference")
    return float(np.linalg.norm(y - x) / scale)


def noise_response(errors):
    """Medians and signed percent changes for [noise level, trial] errors.

    The first row contains the baseline noise level. Call once per flow,
    sensor layout and inference method to avoid mixing denominators.
    """
    x = np.asarray(errors, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected nonnegative finite errors by level and trial")
    medians = np.median(x, axis=1)
    if medians[0] == 0:
        raise ValueError("Baseline median must be positive")
    return medians, 100 * (medians / medians[0] - 1)


def refine_wake_piv(prediction, acquired, *, lag=5, weight=20.0):
    """Offline recurrence correction for decoded wake fields, time last.

    Preserve decoded fields at acquisition times. Fit missing times by
    penalizing squared deviations from the reconstruction and squared
    second differences over the specified lag. Uses both past and future
    frames. Calibrate the lag and weight for each flow before evaluation.
    """
    pred = np.asarray(prediction, dtype=np.float64)
    sampled = np.asarray(acquired)
    if pred.ndim < 2 or not pred.size or not np.isfinite(pred).all():
        raise ValueError("Expected finite decoded fields with time last")
    n = pred.shape[-1]
    if sampled.dtype != np.bool_ or sampled.shape != (n,) or not sampled.any():
        raise ValueError("Pass one boolean per frame and at least one acquisition")
    if not isinstance(lag, (int, np.integer)) or lag < 1 or 2 * lag >= n:
        raise ValueError("The interval must span more than twice the chosen lag")
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Penalty must be finite and nonnegative")
    if sampled.all() or weight == 0:
        return pred.copy()
    eye = np.eye(n)
    diff = eye[2 * lag:] - 2 * eye[lag:-lag] + eye[:-2 * lag]
    hess = eye + weight * diff.T @ diff
    operator = eye.copy()
    free = ~sampled
    operator[free] = np.linalg.solve(
        hess[free][:, free], eye[free] - hess[free][:, sampled] @ eye[sampled]
    )
    return pred @ operator.T
