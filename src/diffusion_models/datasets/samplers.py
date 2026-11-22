import torch
from collections.abc import Iterator
from torch.utils.data import Sampler
from diffusion_models.datasets.datasets import MultiResolutionDataset

class EpochShuffleSampler(Sampler):
    """
    Sampler that randomly shuffles dataset indices at each epoch.
    
    Wraps a :class:`MultiResolutionDataset` and generates a random permutation
    of its indices for each epoch. The active dataset is updated through
    :meth:`set_epoch`, allowing the sampler to work with different datasets across epochs.

    Shuffling can be made deterministic for a given seed and epoch, allowing reproducible sample ordering across training runs.


    Parameters
    ----------
    dataset : MultiResolutionDataset
        Dataset whose indices are sampled. The active underlying dataset
        is selected at the beginning of each epoch.
    seed : int, default=4811
        Base random seed used for generating permutations.

    Attributes
    ----------
    dataset : MultiResolutionDataset
        Dataset being sampled.
    seed : int
        Base random seed.
    _epoch : int
        Current epoch, initially zero.

    Notes
    -----
    Calling `set_epoch` updates both the sampler's epoch and the active
    dataset's resolution.

    Each call to `__iter__` generates a new random permutation of all
    indices in the active dataset. Every sample is therefore visited
    exactly once per epoch, assuming iteration completes.

    Warning
    -------
    This is NOT a distributed sampler. In distributed training, each process would generate the same permutation.

    Examples
    --------
    >>> sampler = EpochShuffleSampler(dataset, seed=42)
    >>> sampler.set_epoch(0)
    >>> indices = list(iter(sampler))
    """    
    def __init__(self, dataset: MultiResolutionDataset, seed: int = 4811):
        super().__init__()
        self.dataset = dataset
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int):
        """
        Set current epoch and update the active dataset.

        :param epoch: Current training epoch. Determines both the active dataset and the random permutation of indices.
        :type epoch: int
        """        
        self._epoch = epoch
        self.dataset.set_epoch(epoch)

    def __len__(self) -> int:
        """
        Return the number of samples in the active dataset.
        """        
        return len(self.dataset)

    def __iter__(self) -> Iterator[int]:
        """
        Generate a random permutation of the active dataset indices.

        :yield: Iterator over a random permutation of all valid dataset
            indices. The permutation is deterministic for a given
            combination of seed and epoch.
        :rtype: Iterator[int]
        """    
        g = torch.Generator()
        g.manual_seed(self.seed + self._epoch)
        indices = torch.randperm(len(self.dataset), generator=g).tolist()
        return iter(indices)