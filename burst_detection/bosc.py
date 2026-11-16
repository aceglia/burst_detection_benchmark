from .enums import FrequencyBand, BoscType, TFRMethod
from .process_utils import compute_tfr, bandpass_filter, bosc_bg_fit, exclude_rhythmic_peaks, check_signal_dims
from .plot_utils import plot_bursts
import numpy as np
from .burst_detection_utils import bosc_burst_det
from .common import BurstDetectionMethod
from .data_utils import Data


class Bosc(BurstDetectionMethod):
    def __init__(self):
        super().__init__()
        self.bursts = []
        self.is_bursts_computed = False
        # if self.step is not None and log_freqs is False:
        #     self.n_freqs_steps = int((self.frequency_band[1] - self.frequency_band[0]) / self.step) + 1
        # init other attributes
        self.n_cycles = None
        self.tfr_padding = None
        self.tfr_raw = None
        self.detection_padding = None
        self.reference_padding = None
        self.background = None

    def detect_bursts(
        self,
        data: np.ndarray,
        fs: float,
        burst_frequency_band: tuple, # for burst detection
        frequency_band: tuple, # for preparing tfr and filtering
        bosc_type: BoscType = BoscType.EXTENDED,
        tfr_method: TFRMethod = TFRMethod.MORLET,
        power_threshold=95,  # percentile threshold for power in percent
        min_duration=3,  # in number of cycle
        wavelet_cycles=7,
        normalization_method=None,
        superlet_order=(1, 5),
        step=None, 
        n_freqs_steps=None,
        freq_to_exclude=(),
    ) -> np.ndarray:
        """
        Detects bursts using the BOSC method.

        Parameters:
        -----------
        data: Data
            Data object containing the raw EEG/MEG time series and sampling frequency.
        burst_frequency_band: tuple
            Frequency band for burst detection (e.g., (13, 30) for beta).
        frequency_band: tuple
            Frequency band for preparing TFR and filtering (e.g., (1, 50)).
        bosc_type: BoscType
            Type of BOSC method to use (e.g., BoscType.EXTENDED or BoscType.FOOOF).
        tfr_method: TFRMethod
            Method for time-frequency representation (e.g., TFRMethod.MORLET).
        power_threshold: float
            Percentile threshold for power (in percent) to detect bursts.
        min_duration: int
            Minimum duration of bursts in number of cycles.
        wavelet_cycles: int
            Number of cycles for wavelet transform (if applicable).
        normalization_method: str or None
            Method for normalization (e.g., 'median', 'papto', or None).
        freq_to_exclude: list of tuples
            List of frequency ranges to exclude from burst detection (e.g., [(8, 15)]).
    
        Returns:
        --------
        self.tfr: np.ndarray
            Time-frequency representation of the signal.
        """
        super().detect_bursts(frequency_band=frequency_band, step=step, n_freqs_steps=n_freqs_steps)
        self.burst_frequency_band = burst_frequency_band
        data = check_signal_dims(data)
        self.data = data
        self.fs = fs
        if not isinstance(min_duration, int) or min_duration <= 0:
            raise ValueError("min_duration must be a positive integer representing the number of cycles.")
        self.tfr_raw, self.tfr = compute_tfr(
            data,
            tfr_method,
            self.fs,
            fmin=self.frequency_vector[0],
            fmax=self.frequency_vector[-1],
            wavelet_cycles=wavelet_cycles,
            normalization_method=normalization_method,
            superlet_order=superlet_order,
            frequency_vector=self.frequency_vector,
        )
        excluded = np.zeros_like(self.frequency_vector, dtype=bool)
        if len(freq_to_exclude) > 0 and bosc_type == BoscType.EXTENDED:
            # freqs, tfr, excluded = exclude_rhythmic_peaks(self.frequency_vector, self.tfr, freq_to_exclude, wavelet_cycles=n_cycles)
            print("NOT IMPLEMENTED: Excluding frequency ranges is not yet implemented for EXTENDED BoscType.")
            freqs, tfr = self.frequency_vector, self.tfr
        elif len(freq_to_exclude) > 0 and bosc_type != BoscType.EXTENDED:
            print(
                "WARNING: You specified frequency range to exclude but didn't choose the EXTENDED bosc type. It will be ignored."
            )
            freqs, tfr = self.frequency_vector, self.tfr
        else:
            freqs, tfr = self.frequency_vector, self.tfr

        background_power = bosc_bg_fit(tfr.transpose(2, 3, 0, 1).reshape(tfr.shape[2], -1), freqs, bosc_type.value)

        common_idx = (self.frequency_vector >= burst_frequency_band[0]) & (
            self.frequency_vector <= burst_frequency_band[1]
        )
        self.tfr = self.tfr[..., common_idx, :]
        self.frequency_vector = self.frequency_vector[common_idx]
        background_power = background_power[common_idx[excluded == False]]
        self.bursts = bosc_burst_det(
            self.tfr,
            freqs=self.frequency_vector,
            fs=self.fs,
            power_threshold=power_threshold,
            n_cycles=min_duration,
            background_power=background_power,
        )
        self.is_bursts_computed = True
        return self.tfr

    def plot_bursts(self, data_range=None, show=True, colorbar=False):
        if self.tfr is None:
            raise RuntimeError("Bursts have not been computed yet. Call detect_bursts() first.")
        return plot_bursts(
            signal=bandpass_filter(self.data, self.burst_frequency_band[0], self.burst_frequency_band[1], self.fs),
            bursts=self.bursts,
            fs=self.fs,
            time=np.arange(self.data.shape[-1]) / self.fs,
            frequency_vector=self.frequency_vector,
            tfr=self.tfr,
            tfr_plot=True,
            data_range=data_range,
            show=show,
            colorbar=colorbar,
        )

    def get_bursts_features(self):
        if self.bursts is None:
            raise RuntimeError("Bursts have not been computed yet. Call detect_bursts() first.")
        burst_group = self.bursts
        return burst_group

