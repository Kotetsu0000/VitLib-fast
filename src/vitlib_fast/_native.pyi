"""
Native implementation details for vitlib-fast.
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__: list[str] = ['dilate_disk', 'membrane_map', 'membrane_range', 'nuclear_eval', 'nwg', 'openmp', 'planned_workers']
def dilate_disk(img: typing.Any, radius: typing.SupportsInt | typing.SupportsIndex = 1) -> numpy.typing.NDArray[numpy.uint8]:
    """
    Dilate a binary image with an integer-radius disk.
    """
def membrane_map(pred_img: typing.Any, ans_img: typing.Any, threshold: typing.SupportsInt | typing.SupportsIndex, del_area: typing.SupportsInt | typing.SupportsIndex, symmetric: bool, radius: typing.SupportsInt | typing.SupportsIndex, eval_size: typing.SupportsInt | typing.SupportsIndex, map_step: typing.SupportsInt | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.float64]:
    """
    Create a dense membrane F-measure map.
    """
def membrane_range(pred_img: typing.Any, ans_img: typing.Any, radius: typing.SupportsInt | typing.SupportsIndex, thresholds: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], min_area: typing.SupportsInt | typing.SupportsIndex, max_area: typing.Any, step_area: typing.SupportsInt | typing.SupportsIndex, symmetric: bool) -> numpy.typing.NDArray[numpy.float64]:
    """
    Evaluate membrane metrics for threshold and area candidates.
    """
def nuclear_eval(pred_labels: typing.Annotated[numpy.typing.ArrayLike, numpy.int32], pred_stats: typing.Annotated[numpy.typing.ArrayLike, numpy.int32], pred_centroids: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], areas: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], care_labels: typing.Annotated[numpy.typing.ArrayLike, numpy.int32], care_stats: typing.Annotated[numpy.typing.ArrayLike, numpy.int32], care_centroids: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], no_labels: typing.Annotated[numpy.typing.ArrayLike, numpy.int32], no_centroids: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], mode: str, distance: typing.SupportsInt | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.float64]:
    """
    Evaluate labeled nuclear components for a set of area thresholds.
    """
def nwg(img: typing.Any, symmetric: bool = False) -> numpy.typing.NDArray[numpy.uint8]:
    """
    Apply NWG thinning to one uint8 binary image.
    """
def planned_workers(height: typing.SupportsInt | typing.SupportsIndex, width: typing.SupportsInt | typing.SupportsIndex, tasks: typing.SupportsInt | typing.SupportsIndex) -> int:
    """
    Return the memory-bounded native worker count.
    """
openmp: bool
