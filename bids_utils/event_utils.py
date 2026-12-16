import matplotlib.pyplot as plt

import mne
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from bids_utils.plot_utils import plot_distribution_stop_signal_delay

name_mapping = {"FS": 15, "GO": 10, "FG": 5, "GS": 20, "1": 1, "REW": 60, "ST": 30, "REE": 50, "ISI": 90}


def get_go_accuracy(annot_df):
    valid_go_epochs = annot_df.loc[annot_df["epoch_class"] == "GO_SUCCESSFUL", "epoch_idx"].unique()
    unvalid_go_epochs = annot_df.loc[annot_df["epoch_class"] == "GO_UNSUCCESSFUL", "epoch_idx"].unique()
    return len(valid_go_epochs) / (len(valid_go_epochs) + len(unvalid_go_epochs)) * 100


def get_percent_stop_response(annot_df, discard_as_successful=True, ignore_discard=False):
    successful_epochs = annot_df.loc[annot_df["epoch_class"] == "STOP_SUCCESSFUL", "epoch_idx"].unique()
    unsuccessful_epochs = annot_df.loc[annot_df["epoch_class"] == "STOP_UNSUCCESSFUL", "epoch_idx"].unique()
    discarded_indices = annot_df.loc[annot_df["epoch_class"] == "DISCARD", "epoch_idx"].unique()
    total_successful = len(successful_epochs)
    total_unsuccessful = len(unsuccessful_epochs)
    total_discarded = len(discarded_indices)
    if ignore_discard:
        total_discarded = 0
    if discard_as_successful:
        total_successful += total_discarded
    else:
        total_unsuccessful += total_discarded
    return total_unsuccessful / (total_successful + total_unsuccessful) * 100


def check_rep_repetition(code_values) -> bool:
    rep_code = 1
    codes = np.asarray(code_values, dtype=int)
    epoch_starts = np.concatenate(([0], np.where(np.asarray(code_values) == 90)[0]))
    codes_epochs = np.split(code_values, epoch_starts[1:])
    idx_removed = []

    for epoch_idx, (epoch_start, epoch) in enumerate(zip(epoch_starts, codes_epochs)):
        rep_idx = np.where(epoch == rep_code)[0]

        if len(rep_idx) <= 1:
            continue

        go_code = 10 if 10 in epoch else 20
        go_idx = np.where(epoch == go_code)[0]
        ree_idx = np.where(epoch == 50)[0]

        if len(go_idx) > 1:
            raise ValueError(f"Epoch {epoch_idx}: multiple GO events.")

        if len(ree_idx) > 1:
            raise ValueError(f"Epoch {epoch_idx}: multiple REE events.")

        # Case 1: consecutive repetitions -> keep the first
        if np.all(np.diff(rep_idx) == 1):
            remove_idx = rep_idx[1:]

        # Case 2: remove repetitions occurring before GO
        elif len(go_idx) and np.any(rep_idx < go_idx[0]):
            remove_idx = rep_idx[rep_idx < go_idx[0]]

        # Case 3: multiple repetitions between GO and REE
        elif len(go_idx) and len(ree_idx) and np.sum((rep_idx > go_idx[0]) & (rep_idx < ree_idx[0])) > 1:
            between_idx = rep_idx[(rep_idx > go_idx[0]) & (rep_idx < ree_idx[0])]
            remove_idx = between_idx[-1:]

        # Case 4: remove repetitions occurring after REE
        elif len(ree_idx):
            remove_idx = rep_idx[rep_idx > ree_idx[0]]

        else:
            raise ValueError(
                f"Epoch {epoch_idx}: cannot determine which " f"repetition to remove. Codes: {epoch.tolist()}"
            )

        # Verify the remaining epoch
        remaining = np.delete(epoch, remove_idx)

        if np.sum(remaining == rep_code) > 1:
            raise ValueError(
                f"Epoch {epoch_idx}: repetitions remain after removal. "
                f"Original codes: {epoch.tolist()}, "
                f"remaining codes: {remaining.tolist()}"
            )

        # Convert local epoch indices to global recording indices
        idx_removed.extend((epoch_start + remove_idx).tolist())

    # Final verification on the complete recording
    cleaned = np.delete(codes, idx_removed)
    cleaned_epochs = np.split(cleaned, np.where(cleaned == 90)[0])[1:]

    for epoch_idx, epoch in enumerate(cleaned_epochs):
        if np.sum(epoch == rep_code) > 1:
            raise ValueError(f"Epoch {epoch_idx}: repeated response code still present.")

    return sorted(idx_removed)


def find_event_samples(raw: mne.io.BaseRaw, event_code: int) -> tuple[list[float], list[int]]:
    events, event_id = mne.events_from_annotations(raw, event_id={name: code for name, code in name_mapping.items()})
    matching_events = []
    matching_epochs = []
    epoch_counts = -1
    for e, code in enumerate(events[:, 2]):
        if code == 90:
            epoch_counts += 1
        if code == event_code:
            matching_events.append(events[e])
            matching_epochs.append(epoch_counts)

    return matching_events, matching_epochs


def match_onsets(trig_rel, log_rel, log_codes, tolerance_s=1e-3, exclude_codes=("ISI", "REE", "REW")):
    """
    Match triggers and logs chronologically.

    Excluded codes are retained but ignored during matching.

    Returns
    -------
    pairs:
        (trigger_idx, log_idx, time_difference, log_code)

    unmatched_trigs:
        Indices of unmatched triggers.
    """

    trig_rel = np.asarray(trig_rel, dtype=float)
    log_rel = np.asarray(log_rel, dtype=float)
    log_codes = np.asarray(log_codes)

    if len(log_rel) != len(log_codes):
        raise ValueError("log_rel and log_codes must have the same length")

    if tolerance_s < 0:
        raise ValueError("tolerance_s must be non-negative")

    if not np.all(np.isfinite(trig_rel)) or not np.all(np.isfinite(log_rel)):
        raise ValueError("Onset arrays must contain finite values")

    if np.any(np.diff(trig_rel) < 0) or np.any(np.diff(log_rel) < 0):
        raise ValueError("Onset arrays must be sorted")

    n, m = len(trig_rel), len(log_rel)

    eligible_logs = np.array([j for j in range(m) if log_codes[j] not in exclude_codes], dtype=int)

    eligible_times = log_rel[eligible_logs]
    k = len(eligible_logs)

    count = np.zeros((n + 1, k + 1), dtype=int)
    error = np.zeros((n + 1, k + 1), dtype=float)
    choice = np.zeros((n + 1, k + 1), dtype=np.int8)

    def better(c1, e1, c2, e2):
        return c1 > c2 or (c1 == c2 and e1 < e2)

    # Dynamic programming
    for i in range(1, n + 1):
        for j in range(1, k + 1):

            best_count = count[i - 1, j]
            best_error = error[i - 1, j]
            best_choice = 0

            c, e = count[i, j - 1], error[i, j - 1]

            if better(c, e, best_count, best_error):
                best_count, best_error = c, e
                best_choice = 1

            dt = abs(trig_rel[i - 1] - eligible_times[j - 1])

            if dt <= tolerance_s:
                c = count[i - 1, j - 1] + 1
                e = error[i - 1, j - 1] + dt

                if better(c, e, best_count, best_error):
                    best_count, best_error = c, e
                    best_choice = 2

            count[i, j] = best_count
            error[i, j] = best_error
            choice[i, j] = best_choice

    # Recover matches
    matches = {}
    matched_trigs = set()

    i, j = n, k

    while i > 0 and j > 0:
        decision = choice[i, j]

        if decision == 2:
            ti = i - 1
            lj = eligible_logs[j - 1]

            matches[lj] = ti
            matched_trigs.add(ti)

            i -= 1
            j -= 1

        elif decision == 0:
            i -= 1
        else:
            j -= 1

    # Build complete chronological log sequence
    pairs = []

    for lj in range(m):

        if lj in matches:
            ti = matches[lj]
            dt = float(log_rel[lj] - trig_rel[ti])
        else:
            ti = -1
            dt = np.nan

        pairs.append((ti, lj, dt, log_codes[lj]))

    unmatched_trigs = [i for i in range(n) if i not in matched_trigs]

    return pairs, unmatched_trigs


def add_absolute_times(pairs, log_rel, trig_rel, trig_origin_time, log_origin_time=None):
    """
    Matched logs are anchored to their trigger's absolute time.

    Unmatched logs inherit the intervals between consecutive log events.
    Events before the first matched event are calculated backwards.

    If there are no matched events, log_origin_time is required.
    """

    log_rel = np.asarray(log_rel, dtype=float)
    trig_rel = np.asarray(trig_rel, dtype=float)

    def shift_time(base_time, seconds):
        if isinstance(base_time, datetime):
            return base_time + timedelta(seconds=float(seconds))
        if isinstance(base_time, np.datetime64):
            return base_time + np.timedelta64(int(round(seconds * 1e9)), "ns")
        return base_time + seconds / 1000.0

    n_logs = len(log_rel)
    event_times = [None] * n_logs

    # First, anchor all matched events to their trigger times
    for ti, lj, dt, code in pairs:
        if ti >= 0:
            event_times[lj] = shift_time(trig_origin_time, trig_rel[ti])

    matched_indices = [j for j, t in enumerate(event_times) if t is not None]

    # If there are no matches, use the log origin as the anchor
    if not matched_indices:
        if log_origin_time is None:
            raise ValueError("No matched events: log_origin_time is required.")

        event_times[0] = shift_time(log_origin_time, log_rel[0])
        matched_indices = [0]

    # Propagate intervals forwards from each known event
    for j in range(matched_indices[0] + 1, n_logs):
        if event_times[j] is None:
            event_times[j] = shift_time(event_times[j - 1], log_rel[j] - log_rel[j - 1])

    # Propagate intervals backwards before the first known event
    first = matched_indices[0]

    for j in range(first - 1, -1, -1):
        event_times[j] = shift_time(event_times[j + 1], log_rel[j] - log_rel[j + 1])

    # Keep the original chronological log order
    result = []

    for ti, lj, dt, code in pairs:
        result.append((ti, lj, event_times[lj], code, dt))

    return result


def get_delay(raw, kind="rt"):
    if kind == "rt":
        events, classif = ["GO", "1"], ["GO_SUCCESSFUL"]
    elif kind == "st_rt":
        events, classif = ["GS", "1"], ["STOP_UNSUCCESSFUL"]
    elif kind == "ssd":
        events, classif = ["GS", "ST"], ["STOP_SUCCESSFUL", "STOP_UNSUCCESSFUL"]
    raw_df = raw.annotations.to_data_frame(time_format="ms")
    epochs = raw_df.loc[raw_df["epoch_class"].isin(classif)]
    onset_1 = epochs.loc[epochs["description"] == events[0], "onset"].values / 1000.0
    onset_2 = epochs.loc[epochs["description"] == events[1], "onset"].values / 1000.0
    if len(onset_1) != len(onset_2):
        raise ValueError(
            "Mismatch between number of events. Something went wrong in the event extraction it should not have happened."
        )
    return onset_2 - onset_1


def get_ssrt(raw, percentile=50, return_all=False, plot_ditribution=False):
    """Compute stop-signal reaction time (SSRT) using the integration method."""
    rt_list = get_delay(raw, kind="rt")
    st_rt_list = get_delay(raw, kind="st_rt")
    ssd_list = get_delay(raw, kind="ssd")
    nth_rt = np.percentile(sorted(rt_list), percentile)
    ssrt = nth_rt - np.mean(ssd_list)
    # if plot_ditribution or ssrt < 0:
    #     plot_distribution_stop_signal_delay(ssd_list, rt_list, nth_rt)
    if ssd_list.size == 0 or not np.all(np.isfinite(ssd_list)):
        raise ValueError("SSD list is empty or contains non-finite values.")
    if not np.isfinite(ssrt) or ssrt < 0:
        ssrt = 0.0
    if return_all:
        return ssrt, rt_list, st_rt_list, ssd_list
    return ssrt


def get_event_pd(raw, percentile=50, ssd_threshold=900):
    annot_df = raw.annotations.to_data_frame(time_format="ms")
    final_df = None
    for epoch in annot_df["epoch_idx"].unique():
        rt = np.nan
        ssd_value = np.nan
        ssd_onset = np.nan
        epoch_df = annot_df[annot_df["epoch_idx"] == epoch]
        dic_tmp = {}
        dic_tmp["epoch_idx"] = [epoch]
        dic_tmp["GO_onset"] = epoch_df.loc[epoch_df["description"].isin(["GO", "GS"]), "onset"].values[0]
        dic_tmp["ST_onset"] = (
            epoch_df.loc[epoch_df["description"] == "ST", "onset"].values[0]
            if "ST" in epoch_df["description"].values
            else np.nan
        )
        dic_tmp["rep_onset"] = (
            epoch_df.loc[epoch_df["description"] == "1", "onset"].values[0]
            if "1" in epoch_df["description"].values
            else np.nan
        )
        dic_tmp["epoch_class"] = [annot_df.loc[annot_df["epoch_idx"] == epoch, "epoch_class"].values[0]]
        if dic_tmp["epoch_class"][0] in ["STOP_SUCCESSFUL", "STOP_UNSUCCESSFUL"]:
            ssd_value = (
                epoch_df.loc[epoch_df["description"] == "ST", "onset"].values[0]
                - epoch_df.loc[epoch_df["description"] == "GS", "onset"].values[0]
            )
            ssd_onset = epoch_df.loc[epoch_df["description"] == "ST", "onset"].values[0]
            if dic_tmp["epoch_class"][0] == "STOP_UNSUCCESSFUL":
                rt = (
                    epoch_df.loc[epoch_df["description"] == "1", "onset"].values[0]
                    - epoch_df.loc[epoch_df["description"] == "GS", "onset"].values[0]
                )
        elif dic_tmp["epoch_class"][0] == "GO_SUCCESSFUL":
            rt = (
                epoch_df.loc[epoch_df["description"] == "1", "onset"].values[0]
                - epoch_df.loc[epoch_df["description"] == "GO", "onset"].values[0]
            )
        elif epoch_df["epoch_class"].values[0] == "DISCARD":
            ssd_value = (
                epoch_df.loc[epoch_df["description"] == "ST", "onset"].values[0]
                - epoch_df.loc[epoch_df["description"] == "GS", "onset"].values[0]
            ) if "ST" in epoch_df["description"].values else np.nan
            ssd_onset = epoch_df.loc[epoch_df["description"] == "ST", "onset"].values[0] if "ST" in epoch_df["description"].values else np.nan
            rt = (
                epoch_df.loc[epoch_df["description"] == "1", "onset"].values[0]
                - epoch_df.loc[epoch_df["description"] == "GS", "onset"].values[0]
            ) if "1" in epoch_df["description"].values else np.nan

        dic_tmp["ssd_onset"] = [ssd_onset]
        dic_tmp["ssd"] = [ssd_value]
        dic_tmp["rt"] = [rt]
        final_df = pd.concat([final_df, pd.DataFrame(dic_tmp)], ignore_index=True)
    exclude_epochs = final_df.loc[final_df["ssd"] > ssd_threshold, "epoch_idx"].values
    if len(exclude_epochs) > 0:
        print(f"Excluding epochs with SSD > {ssd_threshold} ms: {exclude_epochs}")
        final_df.loc[final_df["epoch_idx"].isin(exclude_epochs), "epoch_class"] = "DISCARD"
    return adjust_to_ssrt(final_df, percentile=percentile)


def adjust_to_ssrt(df, percentile=50):
    """Adjust the SSD and RT values in the DataFrame based on the computed SSRT."""
    rt_list = df.loc[df["epoch_class"] == "GO_SUCCESSFUL", "rt"].dropna().values
    ssd_list = df.loc[df["epoch_class"].isin(["STOP_SUCCESSFUL", "STOP_UNSUCCESSFUL"]), "ssd"].dropna().values
    nth_rt = np.percentile(sorted(rt_list), percentile)
    ssrt = nth_rt - np.mean(ssd_list)
    ssd_mean = np.mean(ssd_list)

    df["ssrt"] = ssrt
    df.loc[df["epoch_class"].isin(["GO_SUCCESSFUL", "GO_UNSUCCESSFUL"]), "ssd"] = ssd_mean
    df.loc[df["epoch_class"].isin(["GO_SUCCESSFUL", "GO_UNSUCCESSFUL"]), "ssd_onset"] =  df.loc[df["epoch_class"].isin(["GO_SUCCESSFUL", "GO_UNSUCCESSFUL"]), "GO_onset"] + ssd_mean
    df['ssrt_onset'] = df['ssd_onset'] + ssrt
    return df


def add_rt_based_events(raw, percentile):
    """Add estimated SSRT and SSD events to STOP and GO trials."""

    ssrt, rt_list, st_rt_list, ssd_list = get_ssrt(raw, percentile=percentile, return_all=True)

    sfreq = float(raw.info["sfreq"])

    # Normalize event arrays and retrieve their epoch indices
    go_events, go_epochs = find_event_samples(raw, int(name_mapping["GO"]))
    st_events, st_epochs = find_event_samples(raw, int(name_mapping["ST"]))

    go_events = np.asarray(go_events).reshape(-1, 3)
    st_events = np.asarray(st_events).reshape(-1, 3)
    go_epochs = np.asarray(go_epochs)
    st_epochs = np.asarray(st_epochs)

    ssd_list = np.asarray(ssd_list, dtype=float)

    mean_ssd = float(np.mean(ssd_list))

    # Map each trial epoch to its GO or STOP sample
    go_by_epoch = dict(zip(go_epochs, go_events[:, 0]))
    st_by_epoch = dict(zip(st_epochs, st_events[:, 0]))
    epoch_classes = raw.annotations.to_data_frame(time_format="ms").groupby("epoch_idx")["epoch_class"].first()
    epoch_idxs = epoch_classes.index.values

    if len(go_by_epoch) != len(go_epochs):
        raise ValueError("Multiple GO events found in at least one epoch.")

    if len(st_by_epoch) != len(st_epochs):
        raise ValueError("Multiple STOP events found in at least one epoch.")

    common_epochs = set(go_by_epoch) & set(st_by_epoch)
    if common_epochs:
        raise ValueError(f"Epochs contain both GO and STOP events: {common_epochs}")

    # Calculate the estimated SSD and SSRT samples for each trial
    ssrt_samples = []
    ssd_samples = []
    ssd_values = []
    rt_samples = []
    count_st = 0
    for epoch_idx, epoch_class in epoch_classes.items():
        if "STOP" in epoch_class:  # or "DISCARD" in epoch_class
            ssrt_samples.append(st_by_epoch[epoch_idx] + round(ssrt * sfreq))
            ssd_samples.append(st_by_epoch[epoch_idx])
            ssd_values.append(ssd_list[count_st])
            rt_samples.append(st_by_epoch[epoch_idx])
            count_st += 1
        elif "GO" in epoch_class:
            ssd_samples.append(go_by_epoch[epoch_idx] + round(mean_ssd * sfreq))
            ssd_values.append(mean_ssd)
            rt_samples.append(go_by_epoch[epoch_idx])
            ssrt_samples.append(go_by_epoch[epoch_idx] + round((mean_ssd + ssrt) * sfreq))

    ssrt_samples = np.asarray(ssrt_samples, dtype=np.int64)
    ssd_samples = np.asarray(ssd_samples, dtype=np.int64)

    # Check that generated events fall within the recording
    first_samp = raw.first_samp
    last_samp = first_samp + raw.n_times

    for name, samples in (
        ("SSRT", ssrt_samples),
        ("SSD", ssd_samples),
    ):
        if np.any((samples < first_samp) | (samples >= last_samp)):
            raise ValueError(f"Some generated {name} events fall outside the recording.")

    # Convert samples to MNE annotations
    def make_annotations(samples, description, duration, code, epoch_class, epoch_idx):
        if duration is None:
            duration = np.zeros(len(samples), dtype=float)
        elif len(duration) == 1:
            duration = np.full(len(samples), duration, dtype=float)
        elif len(duration) != len(samples):
            raise ValueError("Duration must be a scalar or an array of the same length as samples.")
        onsets = (samples - raw.first_samp) / sfreq
        extras = [
            {"code": c, "epoch_class": str(epoch_c), "epoch_idx": int(epoch_i)}
            for c, epoch_c, epoch_i in zip(code, epoch_class, epoch_idx)
        ]
        return mne.Annotations(
            onset=onsets,
            duration=duration,
            description=description,
            orig_time=raw.annotations.orig_time,
            extras=extras,
        )

    ssrt_annotations = make_annotations(
        ssrt_samples,
        "SSRT",
        duration=None,
        code=[-1] * len(ssrt_samples),
        epoch_class=epoch_classes.values,
        epoch_idx=epoch_idxs,
    )
    ssd_annotations = make_annotations(
        ssd_samples,
        "SSD",
        duration=ssd_values,
        code=[-2] * len(ssd_samples),
        epoch_class=epoch_classes.values,
        epoch_idx=epoch_idxs,
    )

    rt_annotations = make_annotations(
        rt_samples,
        "RT",
        duration=rt_list,
        code=[-3] * len(rt_samples),
        epoch_class=epoch_classes.values,
        epoch_idx=epoch_idxs,
    )
    st_rt_annotations = make_annotations(
        st_rt_samples,
        "ST_RT",
        duration=st_rt_list,
        code=[-4] * len(st_rt_samples),
        epoch_class=epoch_classes.values,
        epoch_idx=epoch_idxs,
    )

    raw.set_annotations(raw.annotations + ssrt_annotations + ssd_annotations)
    # find epochs where ssd > 0.9 and tag as discard
    annot_df = raw.annotations.to_data_frame(time_format="ms")
    ssd_gt_0_9_epochs = annot_df.loc[
        (annot_df["description"] == "SSD") & (annot_df["duration"] > 0.9), "epoch_idx"
    ].unique()
    # Tag these epochs as discard
    extras = raw.annotations.extras.copy()
    for epoch in ssd_gt_0_9_epochs:
        for extra in extras:
            if extra.get("epoch_idx") == epoch:
                extra["epoch_class"] = "DISCARD"
    raw.set_annotations(
        mne.Annotations(
            onset=raw.annotations.onset.copy(),
            duration=raw.annotations.duration.copy(),
            description=list(raw.annotations.description),
            orig_time=raw.annotations.orig_time,
            extras=extras,
        )
    )
    return ssrt, rt_list, st_rt_list, ssd_list


def annotate_epochs(raw):
    """Annotate epochs with trial types based on STOP and GO events."""
    epoch_events, epoch_indices = find_event_samples(raw, 90)
    st_events, st_epochs = find_event_samples(raw, int(name_mapping["ST"]))
    gs_events, gs_epochs = find_event_samples(raw, int(name_mapping["GS"]))
    go_events, go_epochs = find_event_samples(raw, int(name_mapping["GO"]))
    annotations_df = raw.annotations.to_data_frame(time_format="ms")
    code_values = annotations_df["code"].to_numpy()
    code_isi = np.split(code_values, np.where(np.asarray(code_values) == 90)[0])[1:]
    code_one_samples, one_epochs = find_event_samples(raw, 1)
    classif_list = []
    epochs_list = []
    for epoch_idx in epoch_indices:
        len_epoch = code_isi[epoch_idx].shape[0]
        if np.where(code_isi[epoch_idx] == 1)[0].size > 1:
            raise ValueError(f"Epoch {epoch_idx} contains more than one '1' event, which should not happen.")
        if np.where(code_isi[epoch_idx] == 10)[0].size > 1:
            raise ValueError(f"Epoch {epoch_idx} contains a 'GO' event, which should not happen.")
        epochs_list.extend([epoch_idx] * len_epoch)
        if epoch_idx in st_epochs:
            # if one in epoch unseccessful stop, else successful stop to check if its real
            if not epoch_idx in one_epochs:
                classif = "STOP_SUCCESSFUL"
            else:
                # go_s_onset = gs_events[run_idx][np.where(np.array(gs_epochs[run_idx]) == epoch_idx)[0][0]][0]
                # one_onset = code_one_samples[run_idx][np.where(np.array(one_epochs[run_idx]) == epoch_idx)[0][0]][0]
                # if (one_onset - go_s_onset) / float(raw.info["sfreq"]) < 1.0:
                #     classif = "STOP_UNSUCCESSFUL"
                # else:
                #     classif = "STOP_SUCCESSFUL"
                # discard trial if the one occure before the stop signal, otherwise it is a stop unsuccessful
                gs_onset = gs_events[np.where(np.array(gs_epochs) == epoch_idx)[0][0]][0]
                st_onset = st_events[np.where(np.array(st_epochs) == epoch_idx)[0][0]][0]
                one_onset = code_one_samples[np.where(np.array(one_epochs) == epoch_idx)[0][0]][0]
                if (one_onset - gs_onset) / float(raw.info["sfreq"]) > 1.0 or (one_onset - gs_onset) / float(
                    raw.info["sfreq"]
                ) < 0.0:
                    classif = "DISCARD"
                else:
                    classif = "STOP_UNSUCCESSFUL"
        elif epoch_idx in go_epochs:
            if not epoch_idx in one_epochs:
                classif = "GO_UNSUCCESSFUL"
            else:
                go_onset = go_events[np.where(np.array(go_epochs) == epoch_idx)[0][0]][0]
                one_onset = code_one_samples[np.where(np.array(one_epochs) == epoch_idx)[0][0]][0]
                if (one_onset - go_onset) / float(raw.info["sfreq"]) < 1.0 and (one_onset - go_onset) / float(
                    raw.info["sfreq"]
                ) > 0.0:
                    classif = "GO_SUCCESSFUL"
                else:
                    classif = "GO_UNSUCCESSFUL"
        else:
            raise ValueError(f"Epoch index {epoch_idx} not found in either STOP or GO epochs.")

        classif_list.extend([classif] * len_epoch)
    raw_annotations = raw.annotations.copy()
    extras = raw_annotations.extras.copy()
    if len(classif_list) != len(extras):
        raise ValueError(
            f"Length mismatch: classif_list has length {len(classif_list)}, but extras has length {len(extras)}."
        )
    extras = [{**extra, "epoch_class": classif_list[e], "epoch_idx": epochs_list[e]} for e, extra in enumerate(extras)]

    Annotations = mne.Annotations(
        onset=raw_annotations.onset.copy(),
        duration=raw_annotations.duration.copy(),
        description=list(raw_annotations.description),
        extras=extras,
        # orig_time=raw_annotations.orig_time,
    )
    raw.set_annotations(Annotations)
    return len(go_epochs) + len(st_epochs)
