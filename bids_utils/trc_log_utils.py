import numpy as np
import pandas as pd

from micromed_io.trc import MicromedTRC


class TRCFile:
    def __init__(self, file_path=None, log_file_path=None):
        self.file_path = file_path
        self.log_file_path = log_file_path
        self.fs = None
        if file_path is not None:
            self.trc = MicromedTRC(file_path)
            self._init_file()
        if log_file_path is not None:
            self.log_data = LogFile(log_file_path, fs=self.fs)

    @staticmethod
    def _get_key(dict_from, key):
        return dict_from.get(key, None)

    def _init_file(self):
        self.fs = self.trc.sfreq
        self.file_name = self.trc.filename
        self.date_of_recording = self._get_key(self.trc._header, "start_time")
        self.date_of_birth = self._get_key(self.trc._header, "date_of_birth")
        self.channel_names = self.get_channel_names()
        self.channel_number = self.get_channel_number()
        self.markers = self._load_markers()

    def _load_markers(self):
        markers_raw = self.trc.get_markers()
        values = np.unique(np.array(list(markers_raw.values())).astype(str))
        markers = {v: [int(k) for k, val in markers_raw.items() if val == v] for v in values}
        return markers

    def get_channel_names(self):
        return self.trc.get_header().__dict__.get("ch_names", [])

    def get_channel_number(self):
        return self.trc.get_header().__dict__.get("stored_channels", None)

    @property
    def data(self):
        return self.trc.get_data().astype(np.float32)


class LogFile:
    def __init__(self, log_file_path, fs=None):
        self.log_file_path = log_file_path
        self.event_pd = None
        self.analysis_pd = None
        self.parse_log_file(fs=fs)
        self.label_trials()

    def parse_log_file(self, fs=None):
        with open(self.log_file_path, "r") as log_file:
            log_data = log_file.read()
        all_lines = log_data.splitlines()
        empty_lines = [l for l, line in enumerate(all_lines) if not line.strip()]
        headers_1 = all_lines[empty_lines[0] + 1].split("\t")
        data_1 = [
            self.convert_line_to_dict(headers_1, line.split("\t"))
            for line in all_lines[empty_lines[0] + 3 : empty_lines[2]]
        ]
        pd_data_1 = pd.DataFrame(data_1)
        if fs is not None:
            pd_data_1["frame_idx"] = (pd_data_1["Time"].values.astype(int) / 10000 * fs).astype(int)
        headers_2 = all_lines[empty_lines[-2] + 1].split("\t")
        data_2 = [self.convert_line_to_dict(headers_2, line.split("\t")) for line in all_lines[empty_lines[-2] + 3 :]]
        pd_data_2 = pd.DataFrame(data_2)
        self.event_pd = pd_data_1
        self.analysis_pd = pd_data_2

    @staticmethod
    def convert_line_to_dict(headers, line):
        return {header: value for header, value in zip(headers, line)}

    def label_trials(self):
        trials_numbers = self.event_pd["Trial"].unique()
        for trial in trials_numbers:
            trial_data = self.event_pd[self.event_pd["Trial"] == trial]
            code_values = trial_data["Code"].values
            if "ST" in code_values and "1" in code_values:
                self.event_pd.loc[self.event_pd["Trial"] == trial, "trial_type"] = "unsuccessful_stop"
            elif "ST" in code_values and "1" not in code_values:
                self.event_pd.loc[self.event_pd["Trial"] == trial, "trial_type"] = "successful_stop"
            elif "GO" in code_values and "1" in code_values:
                self.event_pd.loc[self.event_pd["Trial"] == trial, "trial_type"] = "successful_go"
            elif "GO" in code_values and "1" not in code_values:
                self.event_pd.loc[self.event_pd["Trial"] == trial, "trial_type"] = "unsuccessful_go"
            else:
                self.event_pd.loc[self.event_pd["Trial"] == trial, "trial_type"] = "unknown"

    def _get_trials_by_type(self, pd, trial_type):
        if trial_type not in pd["trial_type"].values:
            raise ValueError(f"Trial type '{trial_type}' not found in the DataFrame.")
        return pd[pd["trial_type"] == trial_type]

    def _get_trials_by_event(self, pd, event):
        if event not in pd["Code"].values:
            raise ValueError(f"Event '{event}' not found in the DataFrame.")
        return pd[pd["Code"] == event]

    def get_sucessful_stop(self, event="ST"):
        pd_tmp = self._get_trials_by_event(self._get_trials_by_type(self.event_pd, "successful_stop"), event)
        return pd_tmp["frame_idx"].values

    def get_unsuccessful_stop(self, event="ST"):
        pd_tmp = self._get_trials_by_event(self._get_trials_by_type(self.event_pd, "unsuccessful_stop"), event)
        return pd_tmp["frame_idx"].values

    def get_successful_go(self):
        pd_tmp = self._get_trials_by_event(self._get_trials_by_type(self.event_pd, "successful_go"), "GO")
        return pd_tmp["frame_idx"].values

    def get_unsuccessful_go(self):
        pd_tmp = self._get_trials_by_event(self._get_trials_by_type(self.event_pd, "unsuccessful_go"), "GO")
        return pd_tmp["frame_idx"].values

    def get_all_go(self):
        pd_tmp = self._get_trials_by_event(self.event_pd, "GO")
        return pd_tmp["frame_idx"].values

    def get_all_stop(self):
        pd_tmp = self._get_trials_by_event(self.event_pd, "ST")
        return pd_tmp["frame_idx"].values
