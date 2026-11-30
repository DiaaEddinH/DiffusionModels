import numpy as np
from numpy.typing import NDArray
from collections.abc import Callable
from numpy.random import Generator

def _split_complex(x: NDArray) -> NDArray:
    """Return ``x`` unchanged if real, else stack (real, imag) on a new last axis.
    """    
    if np.iscomplexobj(x):
        return np.stack([x.real, x.imag], axis=-1)
    return x

def binning_sampler(
        data: NDArray,
        observable: Callable[[NDArray], NDArray | float],
        n_bins: int = 100,
        block_size: int = 1,
        rng: Generator | int | None = None
    ) -> NDArray:
    """
    Generate bootstrap replicates of an observable (ie The output of callable :py:exc:`observable` with :py:data:`data`as input.)
    Each replicate is built by drawing non-overlapping blocks of :py:data:`block_size` consecutive samples (remainders are discarded)
    and applying :py:data:`observable` to it.

    :param data: Input data (N, ...) where first axis indexes samples.
    :type data: NDArray
    :param observable: Function mapping each resampled dataset of shape (N', ...) to a scalar or array.
    :type observable: Callable[[NDArray], NDArray | floa]
    :param n_bins: Number of bootstrap resamples, defaults to 100
    :type n_bins: int, optional
    :param block_size: Number of consecutive samples per resampled block, defaults to 1
    :type block_size: int, optional
    :param rng: Random generator or seed for reproducibility, defaults to None
    :type rng: Generator | int | None, optional
    :raises: ValueError: If ``block_size`` is not in ``[1, N]`` or ``n_bins < 1``.
    :return: Observable evaluated on each resample, shape (n_bins, ...)
    :rtype: NDArray
    """
    data = np.asarray(data)
    n_samples = len(data)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    if not 1 <= block_size <=n_samples:
        raise ValueError(f"block_size must satisfy 1 <= block_size <= {n_samples}, got {block_size}.")

    rng = np.random.default_rng(rng)
    n_blocks = n_samples // block_size
    blocks = data[: n_blocks * block_size].reshape(n_blocks, block_size, *data.shape[1:])

    bins = []
    for _ in range(n_bins):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        sample = blocks[idx].reshape(n_blocks * block_size, *data.shape[1:])
        bins.append(
            np.asarray(observable(sample))
        )

    return np.asarray(bins)


def bootstrap_estimator(
        data: NDArray,
        observable: Callable[[NDArray], NDArray | float],
        n_bins: int = 100,
        block_size: int = 1,
        rng: Generator | int | None = None
        ) -> NDArray:
    """
    Estimate an bootstrapped observable and standard error of the data.
    If the observable is complex, real and imaginary parts are returned in shape (..., 2) and the
    error is computed separately for each.

    :param data: Input data (N, ...) where first axis indexes samples.
    :type data: NDArray
    :param observable: Function mapping each resampled dataset of shape (N', ...) to a scalar or array.
    :type observable: Callable[[NDArray], NDArray | floa]
    :param n_bins: Number of bootstrap resamples, defaults to 100
    :type n_bins: int, optional
    :param block_size: Number of consecutive samples per resampled block, defaults to 1
    :type block_size: int, optional
    :param rng: Random generator or seed for reproducibility, defaults to None
    :type rng: Generator | int | None, optional
    :raises ValueError: If ``n_bins < 2`` or ``block_size`` is invalid.
    :return: Tuple ``(estimate, error)``, each with the shape of the observable
        (plus a trailing axis of size 2 if complex).
    :rtype: tuple[NDArray, NDArray]
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2 to estimate error, got {n_bins}.")
    data = np.asarray(data)
    bins = _split_complex(
        binning_sampler(data, observable, n_bins, block_size, rng)
    )
    
    mean = np.mean(bins, axis=0)
    err = np.std(bins, axis=0, ddof=1)
    return mean, err


def bootstrap(
        data: NDArray,
        n_bins: int = 100,
        block_size: int = 1,
        rng: Generator | int | None = None
        ) -> NDArray:
    """
    Bootstrap estimate of the sample mean and its standard error.

    Wrapper around :py:func:`bootstrap_estimator` with the observable ``np.mean(d, axis=0)``.

    :param data: Input data (N, ...) where first axis indexes samples.
    :type data: NDArray
    :param observable: Function mapping each resampled dataset of shape (N', ...) to a scalar or array.
    :type observable: Callable[[NDArray], NDArray | floa]
    :param n_bins: Number of bootstrap resamples, defaults to 100
    :type n_bins: int, optional
    :param block_size: Number of consecutive samples per resampled block, defaults to 1
    :type block_size: int, optional
    :param rng: Random generator or seed for reproducibility, defaults to None
    :type rng: Generator | int | None, optional
    :raises ValueError: If ``n_bins < 2`` or ``block_size`` is invalid.
    :return: Tuple ``(estimate, error)``, each with the shape of the observable
        (plus a trailing axis of size 2 if complex).
    :rtype: tuple[NDArray, NDArray]
    """

    return bootstrap_estimator(
        data, lambda d: np.mean(d, axis=0), n_bins=n_bins, block_size=block_size, rng=rng
    )

# def bootstrap(data: NDArray, n_boot: int=100, rng: Generator|int|None=None):
#     """Bootstrap of the mean observable (compat wrapper)."""
#     return bootstrap_estimator(data, lambda d: np.mean(d, axis=0), n_bins=n_boot, rng=rng)