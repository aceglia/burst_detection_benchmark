from burst_detection.io_utils import load_mat_file
from burst_detection.enums import BoscType, FrequencyBand, TFRMethod
from burst_detection.bosc import Bosc
from burst_detection.general_detector import BurstDetector

if __name__ == "__main__":
    path = r"data/sub-0002_SomMotA_4_R.mat"
    data, fs = load_mat_file(path)
    bosc = Bosc()
    bosc.detect_bursts(
        data,
        fs,
        bosc_type=BoscType.FOOOF,
        tfr_method=TFRMethod.MORLET,
        power_threshold=95,
        min_duration=3,
        wavelet_cycles=7,
        frequency_band=(1, 50),
        burst_frequency_band=FrequencyBand.BETA.frequency_range(),
        freq_to_exclude=[]
    )
    bosc.plot_bursts(data_range=(66500, 68500), show=True, colorbar=False)
