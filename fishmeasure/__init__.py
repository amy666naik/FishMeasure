"""FishMeasure: species identification and length measurement of fish from catch photos.

The package is organised around four questions a catch-monitoring programme has to answer:

1. Where is each fish?            -> class-agnostic instance segmentation (``models``)
2. Which species is it?           -> crop classifier on a merged taxonomy (``models``)
3. How long is it?                -> plane calibration + mask geometry (``calibration``, ``measure``)
4. How much do photo conditions
   and errors matter?             -> perturbation experiments, statistics and
                                     fisheries indicators (``perturb``, ``stats``, ``fisheries``)
"""

__version__ = "0.1.0"

from .calibration import Calibration, MarkerBoard
from .measure import LengthResult, measure_mask

__all__ = ["Calibration", "MarkerBoard", "LengthResult", "measure_mask", "__version__"]
