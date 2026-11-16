from burst_detection.enums import FrequencyBand, ThresholdMethod, TFRMethod
from burst_detection.threshold import TimeDomainThresholding, FrequencyDomainThresholding
from config import get_parameters
import numpy as np
from burst_detection.data_utils import Data
from burst_detection.io_utils import load_mat_file

from read_trc_file import TRCFile

if __name__ == "__main__":
    freq_band = FrequencyBand.BETA.frequency_range()
    threshold_meth = TimeDomainThresholding()
    data, fs = load_mat_file("data/sub-0002_SomMotA_4_R.mat")
    # threshold_meth.detect_bursts(data=data, fs=fs, frequency_band=freq_band, threshold_method=ThresholdMethod.SD, high_thresh=3, low_thresh=1)
    # threshold_meth.plot_bursts(data_range=(66500, 68500), show=True)

    thresh_freq = FrequencyDomainThresholding()
    thresh_freq.detect_bursts(
        data=data,
        fs=fs,
        frequency_band=(1, 50),
        tfr_method=TFRMethod.SUPERLET,
        **get_parameters("median"),
        superlet_order=(1, 5),
        burst_frequency_band=freq_band
    )
    thresh_freq.plot_bursts(data_range=(66500, 68500), show=True, colorbar=False)
