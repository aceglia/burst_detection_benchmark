from glob import glob
import re

import mne
import mne_bids
import numpy as np
import pandas as pd
import os

from bids_utils.trc_log_utils import TRCFile
from bids_utils.event_utils import match_onsets, add_absolute_times, check_rep_repetition, name_mapping
from bids_utils.plot_utils import plot_event_matching

def create_bipolar_recording(
    raw: mne.io.BaseRaw, bipoles: list[tuple[str, str]], direction: str = "positive_minus_negative", run: str | None = 0, 
    manual_alignement: bool = False
) -> mne.io.BaseRaw:
    """Create in-memory bipolar channels while preserving annotations."""
    for_conversion_path = r"C:\Users\Amedeo Ceglia\Documents\DATA_HDD_JULIEN\TOC_STOP_n_7\for_conversion"
    sub_number = raw.info["subject_info"]["his_id"]
    with open(os.path.join(for_conversion_path, sub_number, f"conversion_matching.log"), "r") as f:
        log_lines = f.readlines()
    raw_file_path = str(raw.filenames[0])
    trc_file_path = None
    log_file_path = None
    for line in log_lines:
        if os.path.basename(raw_file_path)[:-9] in line:
            name_tmp = line.split(" to ")[-1].strip()
            trc_file_path = name_tmp if name_tmp.endswith(".trc") else trc_file_path
            log_file_path = name_tmp if name_tmp.endswith(".log") else log_file_path
    if trc_file_path is None or log_file_path is None:
        raise ValueError("Could not find matching TRC and log files for the provided raw recording.")
    trc = TRCFile(file_path=trc_file_path, log_file_path=log_file_path)
    log_data = trc.log_data.event_pd
    trigs = np.asarray(trc.markers["65535"], dtype=float) / float(trc.fs)
    trigs_from_start = trigs - trigs[0]
    log_data["Time_sec"] = pd.to_numeric(log_data["Time"], errors="raise") / 10_000.0
    logs_from_start = log_data["Time_sec"].to_numpy() - log_data["Time_sec"].iloc[0]
    pairs, unmatched_trigger_indices = match_onsets(
        trigs_from_start,
        logs_from_start,
        tolerance_s=1e-1,
        log_codes=log_data["Code"].to_numpy(),
        exclude_codes=("ISI", "REE", "REW"),
    )
    added_times = add_absolute_times(pairs, logs_from_start, trigs_from_start, trig_origin_time=trigs[0])
    # plot_event_matching(added_times, logs_from_start, trigs_from_start, trigs, log_data, pairs)
    # onsets = raw.annotations.onset
    annotations = raw.annotations.to_data_frame(time_format="ms")
    # name_mapping = {"FS": 15, "GO": 10, "FG": 5, "GS": 20, "1": 1, "REW": 60, "ST": 30, "REE": 50, "ISI": 90}

    # onsets = annotations["onset"].values / 1000.0
    codes = annotations['code'].values
    log_codes = [name_mapping.get(code, code) for code in log_data['Code'].to_numpy()]
    if 'P' in log_codes:
        log_codes.remove('P')
    if 'R' in log_codes:
        log_codes.remove('R')
    if np.any(codes != log_codes):
        import matplotlib.pyplot as plt
        plt.plot(codes, label='Annotation Codes', marker='o')
        plt.plot(log_codes, label='Log Codes', marker='x')
        plt.title('Mismatch between Annotation Codes and Log Codes')
        plt.legend()
        plt.show(block=True)
        # raise ValueError("Mismatch between annotation codes and log codes.")

    # times_addeannotationsd = np.array(added_times)[:, 2].astype(float)
    # from_start = times_added - times_added[0]
    # plt.plot(from_start - logs_from_start)
    # plt.show(block=True)
    bipolar_names = []
    bipolar_data = []

    missing = set(channel for bipole in bipoles for channel in bipole if channel not in raw.ch_names)
    if missing:
        raise ValueError(f"Channels missing from recording: {sorted(missing)}")

    for negative_name, positive_name in bipoles:
        negative = raw.get_data(picks=[negative_name])[0]
        positive = raw.get_data(picks=[positive_name])[0]

        if direction == "positive_minus_negative":
            bipolar_data.append(positive - negative)
            bipolar_names.append(f"{positive_name}-{negative_name}")
        else:
            bipolar_data.append(negative - positive)
            bipolar_names.append(f"{negative_name}-{positive_name}")

    bipolar_array = np.vstack(bipolar_data).astype(np.float32)

    info = mne.create_info(
        ch_names=bipolar_names,
        sfreq=raw.info["sfreq"],
        ch_types="seeg",
    )
    bipolar_raw = mne.io.RawArray(
        bipolar_array,
        info,
        first_samp=raw.first_samp,
        verbose=False,
    )

    # max_time_data = bipolar_raw.times[-1]
    if manual_alignement:
        codes = np.array([name_mapping.get(desc, desc) for desc in descriptions])
        durations = log_data['Duration'].to_numpy().astype(float) / 10_000.0
        onsets = np.array(added_times)[:, 2].astype(float)
        descriptions = np.array(added_times)[:, 3]
    else:
        codes = raw.annotations.to_data_frame()['code'].to_numpy()
        durations = raw.annotations.to_data_frame()['duration'].to_numpy().astype(float) / 10_000.0
        onsets = raw.annotations.onset
        descriptions = raw.annotations.description
        if np.all(descriptions == 'Trigger'):
            descriptions = np.array([[key for key, value in name_mapping.items() if value == code][0] for code in codes])
    # replace nan durations with 0
    durations = np.nan_to_num(durations, nan=0.0)
    # remove the first epochs
    codes_epochs = np.split(codes, np.where(np.asarray(codes) == 90)[0])
    to_delete = np.arange(len(codes_epochs[0]))
    idx_to_remove = check_rep_repetition(codes[len(codes_epochs[0]) :])
    if len(idx_to_remove) > 0:
        to_delete = np.concatenate((to_delete, np.asarray(idx_to_remove) + len(codes_epochs[0])))
    onsets = np.delete(onsets, to_delete)
    descriptions = np.delete(descriptions, to_delete)
    codes = np.delete(codes, to_delete)
    durations = np.delete(durations, to_delete)

    annotations = mne.Annotations(
        onset=onsets,
        duration=durations,
        description=descriptions,
        # orig_time=raw.annotations.orig_time,
        extras=[{"code": int(code), "run": run} for code in codes],
    )
    bipolar_raw.set_annotations(annotations)
    return bipolar_raw



def concate_runs(part: str, bids_root: str, run_to_exclude: list, filter=True) -> mne.io.BaseRaw:
    bipole_pd = pd.read_csv(r"C:\Users\Amedeo Ceglia\Documents\DATA_HDD_JULIEN\TOC_STOP_n_7\bipole.csv")
    sub = f"P{part[1]}"
    bipole_l = bipole_pd.loc[(bipole_pd["sub"] == sub) & (bipole_pd["side"] == "Left"), "contact"].values
    bipole_r = bipole_pd.loc[(bipole_pd["sub"] == sub) & (bipole_pd["side"] == "Right"), "contact"].values
    bipole = [(bipole_l[0], bipole_l[1]), (bipole_r[0], bipole_r[1])]
    template = os.path.join(bids_root, f"sub-{part}", "ieeg", f"sub-{part}_task-stop_run-*_ieeg.vhdr")
    run_files = [f for f in glob(template)]
    sorted_run_files = sorted(run_files, key=lambda x: int(re.search(r"run-(\d+)_ieeg.vhdr", x).group(1)))
    bipolar_raws = []
    for run_file in sorted_run_files:
        run_number = re.search(r"run-(\d+)_ieeg.vhdr", run_file).group(1)
        if int(run_number) in run_to_exclude:
            print(f"Excluding run {run_number} for participant {part}.")
            continue
        bids_path = mne_bids.BIDSPath(subject=part, task="stop", run=str(run_number), root=bids_root)
        raw = mne_bids.read_raw_bids(bids_path, verbose=False)
        chan_names = raw.info["ch_names"]
        bipolar_channels = [(f"{chan_names[chan1-1]}", f"{chan_names[chan2-1]}") for chan1, chan2 in bipole]
        bipolar_raw_tmp = create_bipolar_recording(
            raw, bipolar_channels, direction="negative_minus_positive", run=run_number, manual_alignement=False
        )
        # mne bandpass filtering
        if filter:
            bipolar_raw_tmp.filter(l_freq=1.0, h_freq=50.0, method="iir", phase="zero", verbose=False)
        bipolar_raws.append(bipolar_raw_tmp.copy())
    bipolar_raw = mne.concatenate_raws(bipolar_raws, preload=True)
    bipolar_raw.annotations.delete(
        (bipolar_raw.annotations.description == "BAD boundary")
        | (bipolar_raw.annotations.description == "EDGE boundary")
    )
    return bipolar_raw
