import pandas as pd
import numpy as np
from .io_utils import load_mat_file, TRCFile, LogFile
from .process_utils import amplitude_envelope, bandpass_filter, compute_tfr


class Data:
    def __init__(self, data: np.ndarray | str, event_file: str = None):
        self.event_file = event_file
        self.data = data if isinstance(data, np.ndarray) else self._load_data(data)
        self.load_event_file(event_file) if event_file is not None else None
        self.fs = None
        self.pd_events = None
        self.epoch_length = None
        self.channel_names = None
        self.preprocessed_data = None
        self.tfr = None
        self.filtered_data = None
        self.trial_epochs = None
        self.detection_epochs = None
        self.normalization_epochs = None

    def _load_data(self, data: str):
        if data.endswith('.mat'):
            data, fs = load_mat_file(data)
            self.fs = fs
            return data
        elif data.endswith('.trc') or data.endswith('.TRC'):
            trc = self._load_trc_file(data, None)
            self.fs = trc.fs
            self.channel_names = trc.channel_names
            return trc.data
        else:
            raise ValueError("Data must be a numpy array or a file path with extension .mat or .trc.")

    def load_event_file(self, event_file: str):
        self.pd_events = LogFile(event_file, fs=self.fs).event_pd.copy()

    def _load_trc_file(self, file_path: str, event_file: str = None):
        trc = TRCFile(file_path=file_path, log_file_path=event_file)
        return trc
    
    def set_epoch_length(self, epoch_length: tuple):
        self.epoch_length = epoch_length

    def init_pd_events(self, event: pd.DataFrame | dict):
        if isinstance(event, dict):
            self.pd_events = pd.DataFrame(event)
        elif isinstance(event, pd.DataFrame):
            self.pd_events = event
        else:
            raise ValueError("Event must be a pandas DataFrame or a dictionary.")

    def get_event_pd(self):
        return self.pd_events

    def _get_trials_by_type(self, pd, trial_type):
        if trial_type not in pd["trial_type"].values:
            raise ValueError(f"Trial type '{trial_type}' not found in the DataFrame.")
        return pd[pd["trial_type"] == trial_type]

    def _get_trials_by_event(self, pd, event):
        if event not in pd["Code"].values:
            raise ValueError(f"Event '{event}' not found in the DataFrame.")
        return pd[pd["Code"] == event]   

    def get_unsuccessful_stop(self, on_event="ST", window=None):
        if window is None:
            window = [0, self.epoch_length]
        idxs = self._get_trials_by_event(self._get_trials_by_type(self.pd_events, "unsuccessful_stop"), on_event)["frame_idx"].values
        return np.array([self.data[:, start_idx + int(window[0] * self.fs):start_idx + int(window[1] * self.fs)] for start_idx in idxs])

    def get_successful_stop(self, on_event="ST", window=None):
        if window is None:
            window = [0, self.epoch_length]
        idxs = self._get_trials_by_event(self._get_trials_by_type(self.pd_events, "successful_stop"), on_event)["frame_idx"].values
        return np.array([self.data[:, start_idx + int(window[0] * self.fs):start_idx + int(window[1] * self.fs)] for start_idx in idxs])

    def get_successful_go(self, on_event="GO", window=None):
        if window is None:
            window = [0, self.epoch_length]
        idxs = self._get_trials_by_event(self._get_trials_by_type(self.pd_events, "successful_go"), on_event)["frame_idx"].values
        return np.array([self.data[:, start_idx + int(window[0] * self.fs):start_idx + int(window[1] * self.fs)] for start_idx in idxs])

    def get_unsuccessful_go(self, on_event="GO", window=None):
        if window is None:
            window = [0, self.epoch_length]
        idxs = self._get_trials_by_event(self._get_trials_by_type(self.pd_events, "unsuccessful_go"), on_event)["frame_idx"].values
        return np.array([self.data[:, start_idx + int(window[0] * self.fs):start_idx + int(window[1] * self.fs)] for start_idx in idxs])

    def get_all_epochs(self, on_event="ST", window=None):
        if window is None:
            window = [0, self.epoch_length]
        idxs = self._get_trials_by_event(self.pd_events, on_event)["frame_idx"].values
        return np.array([self.data[:, start_idx + int(window[0] * self.fs):start_idx + int(window[1] * self.fs)] for start_idx in idxs])

    def compute_amplitude_envelope(self, data):
        return amplitude_envelope(data)

    def bandpass_filter(self, data, lowcut, highcut, order=5):
        return bandpass_filter(data, lowcut=lowcut, highcut=highcut, fs=self.fs, order=order)

    def get_trial(self, time_range=None, on_event="ST", trial_label=None):
        if time_range is None:
            window = [0, self.epoch_length]
        else:
            window = time_range
        idxs = self._get_trials_by_event(self._get_trials_by_type(self.pd_events, trial_label), on_event)["frame_idx"].values
        return np.array([self.data[:, start_idx + int(window[0] * self.fs):start_idx + int(window[1] * self.fs)] for start_idx in idxs])

    def split_epochs(self, data_type="trials", time_range=None, on_event="ST", trial_label=None):
        if data_type == "trials":
            self.trials_epochs = {"time_range": time_range, "on_event": on_event, "trial_label": trial_label}
        elif data_type == "detection":
            self.detection_epochs = {"time_range": time_range, "on_event": on_event, "trial_label": trial_label}
        elif data_type == "normalization":
            self.normalization_epochs = {"time_range": time_range, "on_event": on_event, "trial_label": trial_label}
        else:
            raise ValueError("Type must be 'trials', 'detection', or 'normalization'.")

    @property
    def for_trials(self):
        if self.trials_epochs is None:
            raise ValueError("Trials cut has not been set. Please call split_epochs with type='trials' first.")
        return self.get_trial(**self.trials_epochs)

    @property
    def for_detection(self):
        if self.detection_epochs is None:
            raise ValueError("Detection cut has not been set. Please call split_epochs with type='detection' first.")
        return self.get_trial(**self.detection_epochs)

    @property
    def for_normalization(self):
        if self.normalization_epochs is None:
            raise ValueError("Normalization cut has not been set. Please call split_epochs with type='normalization' first.")
        return self.get_trial(**self.normalization_epochs)
    
        
