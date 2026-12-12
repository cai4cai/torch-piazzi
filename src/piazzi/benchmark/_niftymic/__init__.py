"""A PyTorch port of NiftyMIC 0.9's volumetric reconstruction, for benchmarking slice-to-volume registration.

NiftyMIC (Ebner et al., NeuroImage 2020, BSD licence) reconstructs a fetal brain volume from stacks of thick slices;
this port follows its default ``niftymic_reconstruct_volume`` step by step, with the ITK, SimpleITK and NiftyReg
algorithms it calls, so that its slice-to-volume registration can be run by NiftyMIC's own optimiser or by piazzi's.
"""

from ._image import Image, read_nifti_itk, write_nifti_itk
from ._pipeline import Reconstruction, read_stacks, reconstruct_volume
from ._stacks import Stack

__all__ = ["Image", "Reconstruction", "Stack", "read_nifti_itk", "read_stacks", "reconstruct_volume", "write_nifti_itk"]
