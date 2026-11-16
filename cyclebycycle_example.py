from burst_detection.waveform import CycleByCycleDetection
import numpy as np
from burst_detection.io_utils import load_mat_file
from burst_detection.enums import FrequencyBand, BurstMethod


if __name__ == "__main__":


    path = r"data/sub-0002_SomMotA_4_R.mat"
    signal, fs = load_mat_file(path)
    signal = signal[66000:70_000]  # Select a specific segment of the data for analysis
    cycle_by_cycle_detector = CycleByCycleDetection()
    cycle_by_cycle_detector.detect_bursts(signal, fs, frequency_band=FrequencyBand.BETA.frequency_range(), 
                                          amp_fraction=0.3, amp_consistency=0.1, period_consistency=0.5, 
                                          monotonicity=0.8, min_n_cycles=3, center_extrema="trough", 
                                          burst_method=BurstMethod.CYCLES, burst_fraction_threshold=0.5)
    cycle_by_cycle_detector.plot_bursts(data_range=(500, 2500), show=True)