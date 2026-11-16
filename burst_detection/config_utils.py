import yaml


class ConfigUtils:
    def __init__(self, type, config_dict):
        self.type = type
        self.config_raw = config_dict
        self.parse_config(config_dict)

    def parse_config(self, config_dict):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                if key == "normalization":
                    self.normalization = NormalizationConfig(value)
                else:
                    self.parse_config(value)
            else:
                setattr(self, key, value)

    def get_dict(self):
        return self.config_raw

    def update_from_kwargs(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key) and not isinstance(getattr(self, key), dict):
                setattr(self, key, value)
                self.config_raw[key] = value
            elif hasattr(self, key) and isinstance(getattr(self, key), dict):
                getattr(self, key).update_from_kwargs(**value)

            else:
                raise ValueError(f"Invalid configuration key: {key}")

    def reverse_to_config(self):
        self.parse_config(self.config_raw)

    def update_param(self, key, value):
        if hasattr(self, key):
            setattr(self, key, value)
            self.config_raw[key] = value
        else:
            raise ValueError(f"Invalid configuration key: {key}")

    def get_param(self, key):
        if hasattr(self, key):
            return getattr(self, key)
        else:
            raise ValueError(f"Invalid configuration key: {key}")

class ConfigTFR(ConfigUtils):
    def __init__(self, config_dict):
        self.method = "superlet"
        self.superlet_order = [1, 5]
        self.step = 0.25
        self.n_freqs_steps = 100
        self.log_freqs = False
        self.wavelet_n_cycles = 7
        self.time_range = [-1, 1]
        self.frequency_band = [1, 50]
        self.normalization = NormalizationConfig({})
        super().__init__("tfr", config_dict)


    def get_normalization_params(self):
        if hasattr(self, "normalization"):
            return self.normalization.get_dict()
        else:
            return {}

    def get_dict(self):
        config_dict = super().get_dict()
        if hasattr(self, "normalization"):
            config_dict["normalization"] = self.normalization.get_dict()
        return config_dict


class DetectionConfig(ConfigUtils):
    def __init__(self, config_dict):
        self.frequency_band = [13, 30]
        self.time_range = [-1, 1]
        self.threshold_method = "sd"
        self.high_thresh = 3
        self.low_thresh = 1
        self.prominence_factor = 0.05
        self.min_duration = 0.05
        self.power_threshold = 0
        self.min_frequency_width = 1
        self.bosc_type = "fooof"
        self.center_on = "SSRT"
        self.amp_fraction = 0.5
        self.amp_consistency = 0.5
        self.period_consistency = 0.5
        self.monotonicity = 0.5
        self.center_extrema = "trough"
        self.burst_method = "cycles"
        self.burst_fraction_threshold = 0.5
        super().__init__("detection", config_dict)


class FilteringConfig(ConfigUtils):
    def __init__(self, config_dict):
        self.order = 3
        super().__init__("filtering", config_dict)


class NormalizationConfig(ConfigUtils):
    def __init__(self, config_dict):
        self.method = "median"
        self.time_range = None
        self.bg_fit_mode = "fixed"
        self.bg_fit_peak_width_limits = [1, 20]
        self.bg_fit_max_n_peaks = 6
        super().__init__("normalization", config_dict)


class Config:
    def __init__(self, config_file):
        self.config_file = config_file
        if self.config_file is not None:
            self.load_config(self.config_file)

    def load_config(self, config_file):
        self.config_file = config_file
        if self.config_file.endswith(".yaml"):
            with open(self.config_file, "r") as f:
                config_raw = yaml.safe_load(f)
        else:
            raise ValueError("Config file must be a YAML file.")
        self.data_path = config_raw.get("data_path", None)
        self.event_file_path = config_raw.get("event_file_path", None)
        self.detection_method = config_raw.get("detection_method", None)
        self.relative_to = config_raw.get("relative_to", None)
        self.time_range = config_raw.get("time_range", None)
        self.tfr_config = ConfigTFR(config_raw.get("tfr", {}))
        self.detection_config = DetectionConfig(config_raw.get("detection", {}))
        self.filtering_config = FilteringConfig(config_raw.get("filtering", {}))

    def save_config(self, output_file):
        with open(output_file, "w") as f:
            yaml.dump(self.config_raw, f, default_flow_style=False, sort_keys=False, indent=4)

    def update_config(self, new_config):
        self.data_path = new_config.get("data_path", self.data_path)
        self.event_file_path = new_config.get("event_file_path", self.event_file_path)
        self.detection_method = new_config.get("detection_method", self.detection_method)
        self.relative_to = new_config.get("relative_to", self.relative_to)
        self.time_range = new_config.get("time_range", self.time_range)
        for config in [self.tfr_config, self.detection_config, self.filtering_config]:
            config.update_from_kwargs(**new_config)

    def get_template_config(self, method):
        empty = {
            "data_path": None,
            "event_file_path": None,
            "detection_method": method,
            "relative_to": "ST",
            "time_range": [-1, 1],
            "detection": {"frequency_band": [13, 30], "min_duration": 3, "time_range": [-1, 1], "relative_to": "ST", "trial_label": "successful_stop"},
            "tfr": {
                "method": "morlet",
                "superlet_order": [1, 5],
                "frequency_band": [1, 50],
                "step": 1,
                "n_freqs_steps": None,
                "log_freqs": False,
                "method": "morlet",
                "wavelet_n_cycles": 7,
                "normalization": {"time_range": [-1, 1]},
            },
        }
        if method == "timedomainthresholding" or method == "cyclebycycle":
            empty["tfr"] = {}
            empty["filtering"] = {"order": 3}
        if method == "bosc":
            empty["detection"].update(
                {"bosc_type": "extended", "power_threshold": 95, "background_power": None, "freq_to_exclude": None}
            )
        elif method == "frequencydomainthresholding":
            empty["detection"].update({"power_threshold": 5, "min_frequency_width": 2, "prominence_factor": 0.05, "min_duration": 0.02})
            empty["tfr"]["normalization"].update({
                "method": "median",
                "bg_fit_mode": "knee",
                "bg_fit_peak_width_limits": [1, 20],
                "bg_fit_max_n_peaks": 6,
            })
        elif method == "timedomainthresholding":
            empty["detection"].update({"threshold_method": "sd", "high_thresh": 3.0, "low_thresh": 1.0, "min_duration": 0.02})
        elif method == "cyclebycycle":
            empty["detection"].update(
                {
                    "amp_fraction": 0.3,
                    "amp_consistency": 0.1,
                    "period_consistency": 0.5,
                    "monotonicity": 0.8,
                    "min_n_cycles": 3,
                    "center_extrema": "trough",
                    "burst_method": "cycles",
                    "burst_fraction_threshold": 0.5,
                }
            )
        return empty

    def set_default_config(self, method):
        template_config = self.get_template_config(method)
        self.data_path = template_config.get("data_path", None)
        self.event_file_path = template_config.get("event_file_path", None)
        self.detection_method = template_config.get("detection_method", None)
        self.relative_to = template_config.get("relative_to", None)
        self.time_range = template_config.get("time_range", None)
        self.tfr_config = ConfigTFR(template_config.get("tfr", {}))
        self.detection_config = DetectionConfig(template_config.get("detection", {}))
        self.filtering_config = FilteringConfig(template_config.get("filtering", {}))

    def get_kwargs_for_burst_detection(self, method, **kwargs):
        """
        Get the keyword arguments for the specified burst detection method.

        Parameters
        ----------
        method : str
            The burst detection method. Options are 'bosc', 'timedomainthresholding', 'frequencydomainthresholding', 'cyclebycycle'.
        **kwargs : dict
            Additional keyword arguments to pass to the burst detection method.

        Returns
        -------
        dict
            The keyword arguments for the specified burst detection method.
        """
        self.update_config(kwargs)
        common = {
            "frequency_band": self.tfr_config.frequency_band if self.tfr_config.frequency_band else self.detection_config.frequency_band,
            "burst_frequency_band": self.detection_config.frequency_band,
            "time_range": self.time_range,
            "step": self.tfr_config.step,
            "n_freqs_steps": self.tfr_config.n_freqs_steps,
            "log_freqs": self.tfr_config.log_freqs,
            "tfr_method": self.tfr_config.method,
            "min_duration": self.detection_config.min_duration,
            "wavelet_n_cycles": self.tfr_config.wavelet_n_cycles,
            "bp_filter_order": self.filtering_config.order,
        }
        if method == "bosc":
            common.update(
                {
                    "bosc_type": self.detection_config.bosc_type,
                    "power_threshold": self.detection_config.power_threshold,
                    "background_power": self.detection_config.background_power,
                    "freq_to_exclude": self.detection_config.freq_to_exclude,
                }
            )
        elif method == "timedomainthresholding":
            common = {
                "frequency_band": self.detection_config.frequency_band,
                "threshold_method": self.detection_config.threshold_method,
                "high_thresh": self.detection_config.high_thresh,
                "low_thresh": self.detection_config.low_thresh,
            }
        elif method == "frequencydomainthresholding":
            common.update(
                {
                    "frequency_band": self.detection_config.frequency_band,
                    "power_threshold": self.detection_config.power_threshold,
                    "min_frequency_width": self.detection_config.min_frequency_width,
                    "prominence_factor": self.detection_config.prominence_factor,
                    "normalization_method": self.tfr_config.normalization.method,
                }
            )
        elif method == "cyclebycycle":
            common =  {
                "amp_fraction": self.detection_config.amp_fraction,
                "amp_consistency": self.detection_config.amp_consistency,
                "period_consistency": self.detection_config.period_consistency,
                "monotonicity": self.detection_config.monotonicity,
                "min_n_cycles": self.detection_config.min_n_cycles,
                "center_extrema": self.detection_config.center_extrema,
                "burst_method": self.detection_config.burst_method,
                "burst_fraction_threshold": self.detection_config.burst_fraction_threshold,
            }
        else:
            raise ValueError(f"Unsupported burst detection method: {method}")
        return common

    @property
    def config_raw(self):
        config_dict = {
            "data_path": self.data_path,
            "event_file_path": self.event_file_path,
            "detection_method": self.detection_method,
            "relative_to": self.relative_to,
            "time_range": self.time_range,
        }
        for config in [self.tfr_config, self.detection_config, self.filtering_config]:
            config_dict[config.type] = config.get_dict()
        return config_dict

    def set_data_path(self, path):
        self.data_path = path

    def set_event_file_path(self, path):
        self.event_file_path = path

    def get_trials_epochs(self):
        return {
            "time_range": self.time_range,
            "on_event": self.relative_to,
            "trial_label": self.trial_label if hasattr(self, "trial_label") else None,
        }

    def get_detection_epochs(self):
        return {
            "time_range": self.detection_config.time_range,
            "on_event": self.detection_config.relative_to,
            "trial_label": self.detection_config.trial_label if hasattr(self.detection_config, "trial_label") else None,
        }

    def get_normalization_epochs(self):
        return {
            "time_range": self.tfr_config.normalization.time_range if hasattr(self.tfr_config, "normalization") else None,
            "on_event": self.relative_to,
            "trial_label": self.tfr_config.normalization.trial_label if hasattr(self.tfr_config.normalization, "trial_label") else None,
        }