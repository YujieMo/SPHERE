"""Dataset loaders for SPHERE standard benchmarks (ACM, DBLP, Aminer, IMDB)."""
from .standard import GraphData, load_standard_dataset

__all__ = ['GraphData', 'load_standard_dataset']
