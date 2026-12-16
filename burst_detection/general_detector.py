import yaml
from .data_utils import Data
from .io_utils import LogFile
from .config_utils import Config


class BurstDetector:
    def __init__(self, type=None, config_file=None):
        self.config_file = config_file
        self.config = None
        self.data = None
        self.config = Config(config_file)
        if self.config.detection_method is None and type is not None:
            self.config.set_default_config(type)
        elif self.config.detection_method is not None and type is not None:
            if self.config.detection_method != type:
                raise ValueError(f"Config file detection method ({self.config.detection_method}) does not match the provided type ({type}).")
        self.detector = None
        if self.config.detection_method is not None:
            self._init_detector()

    def load_data(self, data, event_file=None):
        self.data = Data(data=data, event_file=event_file)

    def load_event_file(self, event_file):
        if self.data is None:
            raise ValueError("Data must be loaded before loading an event file.")
        self.data.event_file = event_file
        self.data.pd_events = LogFile(event_file, fs=self.data.fs).event_pd

    def load_config(self, config_file):
        self.config_file = config_file
        if self.config_file.endswith(".yaml"):
            with open(self.config_file, "r") as f:
                self.config = yaml.safe_load(f)
            if "data_path" in self.config:
                self.load_data(self.config["data_path"], self.config.get("event_file_path", None))
        else:
            raise ValueError("Config file must be a YAML file.")
        self._init_detector()

    def get_burst_detection_method(self):
        if self.config is None:
            raise ValueError("Config file must be loaded before getting the burst detection method.")
        return self.config.get("detection_method", None)

    def get_burst_detection_params(self, **kwargs):
        if self.config is None:
            raise ValueError("Config file must be loaded before getting the burst detection parameters.")
        params = self.config.get_kwargs_for_burst_detection(method=self.detection_method, **kwargs)
        return params

    def detect_bursts(self, data=None, **kwargs):
        if data is not None:
            self.data = data
        if self.data is None:
            raise ValueError("Data must be loaded before detecting bursts.")
        if self.detector is None:
            raise ValueError("Detector not initialized. Please load a config file first.")
        self.config.update_config(kwargs)
        self._prepare_data_for_detection()
        self.detector.detect_bursts(data=self.data, **self.get_burst_detection_params(**kwargs))

    def plot_bursts(self, data_range=None, show=True, colorbar=False):
        if self.detector is None:
            raise ValueError("Detector not initialized. Please load a config file first.")
        return self.detector.plot_bursts(data_range=data_range, show=show, colorbar=colorbar)

    def _prepare_data_for_detection(self):
        self.data.split_epochs(data_type="trials", **self.config.get_trials_epochs())
        self.data.split_epochs(data_type="detection", **self.config.get_detection_epochs())
        self.data.split_epochs(data_type="normalization", **self.config.get_normalization_epochs())

    def _init_detector(self):
        detection_method = self.config.detection_method
        self.detection_method = detection_method
        if detection_method == "bosc":
            from .bosc import Bosc
            self.detector = Bosc()
        elif detection_method == "timedomainthresholding":
            from .threshold import TimeDomainThresholding
            self.detector = TimeDomainThresholding()
        elif detection_method == "frequencydomainthresholding":
            from .threshold import FrequencyDomainThresholding
            self.detector = FrequencyDomainThresholding()
        elif detection_method == "cyclebycycle":
            from .waveform import CycleByCycleDetection
            self.detector = CycleByCycleDetection()
        else:
            raise ValueError(f"Unsupported detection method: {detection_method}")
