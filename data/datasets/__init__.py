import importlib.util
import os
import sys

# the two BOP toolkit modules the loaders need come with the repository; an installed
# bop_toolkit_lib takes precedence
if importlib.util.find_spec('bop_toolkit_lib') is None:
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..',
                                 'reconstruction', 'third_party'))

from .toyl       import TOYLDataset
from .nocs       import NOCSDataset
from .bop        import LINEMODDataset, YCBVDataset
from .ho3d       import Ho3dDataset
from .ycbineoat  import YcbineoatDataset
from .base_pose  import PoseAnchorDataset, PosePairDataset
