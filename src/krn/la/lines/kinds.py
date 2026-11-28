from .log_softmax import LogSoftmax
from .mean_abs import MeanAbs
from .norm import Norm
from .range import Range
from .rms import Rms
from .softmax import Softmax
from .unit import Unit

type Scale = Unit | Rms | Norm | MeanAbs | Range | Softmax | LogSoftmax
