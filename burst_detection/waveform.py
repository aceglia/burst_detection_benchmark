from bycycle import Bycycle
import numpy as np
from .enums import FrequencyBand, BurstMethod
from .burst import Burst, BurstGroup
from .plot_utils import plot_bursts
from .process_utils import bandpass_filter, compute_tfr, check_signal_dims
from .common import BurstDetectionMethod


class CycleByCycleConfig:
    def __init__(self, burst_method: BurstMethod = BurstMethod.CYCLES):
        self.amp_fraction = 0.3
        self.amp_consistency = 0.1
        self.period_consistency = 0.5
        self.monotonicity = 0.8
        self.min_n_cycles = 3
        self.center_extrema = "trough"
        self.burst_method = burst_method
        self.burst_fraction_threshold = 0.5  # Used only for BurstMethod.AMP

    def get_thresholds(self):
        if self.burst_method == BurstMethod.CYCLES:
            return {
                "amp_fraction": self.amp_fraction,
                "amp_consistency": self.amp_consistency,
                "period_consistency": self.period_consistency,
                "monotonicity": self.monotonicity,
                "min_n_cycles": self.min_n_cycles,
            }
        elif self.burst_method == BurstMethod.AMP:
            return {"burst_fraction_threshold": self.burst_fraction_threshold, "min_n_cycles": self.min_n_cycles}
        else:
            raise ValueError(f"Unsupported burst method: {self.burst_method}")

    def __call__(self):
        return self.get_thresholds()


class CycleByCycleDetection(BurstDetectionMethod):
    def __init__(self):
        super().__init__()
        self.bursts = []
        self.is_bursts_computed = False
        self.fs = None
        self.signal = None

    def detect_bursts(
        self,
        data: np.ndarray,
        fs: float,
        frequency_band,
        amp_fraction=0.3,
        amp_consistency=0.1,
        period_consistency=0.5,
        monotonicity=0.8,
        min_n_cycles=3,
        center_extrema="trough",
        burst_method=BurstMethod.CYCLES,
        burst_fraction_threshold=0.5
    ) -> np.ndarray:
        self.signal = check_signal_dims(data)
        self.frequency_band = frequency_band
        self.burst_method = burst_method
        self.fs = fs
        bm = Bycycle(
            center_extrema=center_extrema,
            burst_method=burst_method.value,
            thresholds=self.get_thresholds(
                amp_fraction=amp_fraction,
                amp_consistency=amp_consistency,
                period_consistency=period_consistency,
                monotonicity=monotonicity,
                min_n_cycles=min_n_cycles,
                burst_fraction_threshold=burst_fraction_threshold,
            ),
        )
        # self.tfr = compute_tfr(
        #     data=self.signal,
        #     fs=self.fs,
        #     fmin=self.frequency_band[0],
        #     fmax=self.frequency_band[1],
        #     n_cycles=7,
        #     frequency_vector=np.linspace(
        #         self.frequency_band[0],
        #         self.frequency_band[1],
        #         int((self.frequency_band[1] - self.frequency_band[0]) / 1) + 1,
        #     ),
        # )
        self.bursts = {}
        for i in range(self.signal.shape[0]):
            self.bursts[i] = {}
            for j in range(self.signal.shape[1]):
                self.bursts[i][j] = BurstGroup(self.signal[i, j], self.fs, freq_range=self.frequency_band)
                bm.fit(self.signal[i, j], self.fs, self.frequency_band)
                bm.df_features[bm.df_features["is_burst"]]
                side_e = "peak" if "sample_trough" in bm.df_features.columns else "trough"
                features = bm.df_features[bm.df_features["is_burst"]]
                if features.empty:
                    continue
                self.bursts[i][j].bursts = self._merge_burst_intervals(features, self.fs, side_e)
                # self.bursts = freq_span_computation(self.tfr, (0, len(self.signal) / self.fs), self.fs, np.linspace(
                #         self.frequency_band[0],
                #         self.frequency_band[1],
                #         int((self.frequency_band[1] - self.frequency_band[0]) / 1) + 1,
                #     ), self.bursts)
        self.is_bursts_computed = True
        return self.bursts

    # TODO: provide a way to compute the frequency span of the burst based on the tfr and the time span.
    def _merge_burst_intervals(
        self,
        df_features,
        fs,
        side_e,
    ):
        start, end = df_features[f"sample_last_{side_e}"].values, df_features[f"sample_next_{side_e}"].values
        sample = "trough" if side_e == "peak" else "peak"
        diff = end[:-1] - start[1:]
        merge = diff == 0

        group_starts = start[np.r_[0, np.where(~merge)[0] + 1]]
        group_ends = end[np.r_[np.r_[0, np.where(~merge)[0] + 1][1:] - 1, len(start) - 1]]
        time_peak = [self._return_sample_peak(st, en, df_features, fs, sample) for st, en in zip(group_starts, group_ends)]
        return [self._burst_from_intervals(s, e, tp, fs) for s, e, tp in zip(group_starts, group_ends, time_peak)]

    def get_thresholds(self, amp_fraction=0.3, amp_consistency=0.1, period_consistency=0.5, monotonicity=0.8, min_n_cycles=3, burst_fraction_threshold=0.5):
        if self.burst_method == BurstMethod.CYCLES:
            return {
                "amp_fraction": amp_fraction,
                "amp_consistency": amp_consistency,
                "period_consistency": period_consistency,
                "monotonicity": monotonicity,
                "min_n_cycles": min_n_cycles,
            }
        elif self.burst_method == BurstMethod.AMP:
            return {"burst_fraction_threshold": burst_fraction_threshold, "min_n_cycles": min_n_cycles}
        else:
            raise ValueError(f"Unsupported burst method: {self.burst_method}")

    @staticmethod
    def _return_sample_peak(s, e, df_features, fs, sample):
        mask_low = df_features[f"sample_{sample}"].values >= s
        mask_high = df_features[f"sample_{sample}"].values <= e
        idxs = np.where(mask_low & mask_high)[0]
        return np.max(df_features[f"sample_{sample}"].values[idxs]) / fs

    def _burst_from_intervals(self, starts, ends, time_peak, fs):
        burst = Burst(start_time=starts / fs, end_time=ends / fs, peak_time=time_peak)
        return burst

    def plot_bursts(self, data_range=None, show=True):
        if not self.is_bursts_computed:
            raise RuntimeError("Bursts have not been computed yet. Call detect_bursts() first.")
        _, tfr = compute_tfr(
            data=self.signal,
            fs=self.fs,
            fmin=self.frequency_band[0],
            fmax=self.frequency_band[1],
            n_cycles=7,
            frequency_vector=np.linspace(
                self.frequency_band[0],
                self.frequency_band[1],
                int((self.frequency_band[1] - self.frequency_band[0]) / 1) + 1,
            ),
        )
        return plot_bursts(
            signal=bandpass_filter(self.signal, self.frequency_band[0], self.frequency_band[1], self.fs),
            bursts=self.bursts,
            fs=self.fs,
            time=np.arange(self.signal.shape[-1]) / self.fs,
            frequency_vector=np.linspace(
                self.frequency_band[0],
                self.frequency_band[1],
                int((self.frequency_band[1] - self.frequency_band[0]) / 1) + 1,
            ),
            envelope=None,
            data_range=data_range,
            tfr_plot=True,
            tfr=tfr,
            show=show,
            colorbar=False,
        )

    def get_bursts_features(self):
        if self.bursts is None:
            raise RuntimeError("Bursts have not been computed yet. Call detect_bursts() first.")
        burst_group = self.bursts
        return burst_group
