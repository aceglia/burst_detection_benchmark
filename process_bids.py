import os

from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

from bids_utils.io_utils import concate_runs
from bids_utils.event_utils import annotate_epochs, add_rt_based_events, get_percent_stop_response, get_go_accuracy, get_event_pd
from bids_utils.plot_utils import plot_beh_data
from burst_detection.process_utils import get_epoch_power, compute_beta_hilbert_percent, get_epoch_hilbert, get_epoch_raw
import mne
from burst_detection.plot_utils import plot_average_analysis, plot_grand_average_enveloppe
from burst_detection.enums import FrequencyBand, ThresholdMethod, TFRMethod
from burst_detection.threshold import TimeDomainThresholding, FrequencyDomainThresholding


def create_rew_matching_log(annot_df, part):
    for_conversion_path = r"C:\Users\Amedeo Ceglia\Documents\DATA_HDD_JULIEN\TOC_STOP_n_7\for_conversion"
    sub_number = f"sub-{part}"
    with open(os.path.join(for_conversion_path, sub_number, f"conversion_matching.log"), "r") as f:
        log_lines = f.readlines()
    epoch_class = annot_df.groupby(annot_df['epoch_idx']).first()
    for run in annot_df['run'].dropna().unique():
        run_epochs = epoch_class[epoch_class['run'] == run]
        value_mapping = {'GO_SUCCESSFUL': 100, 'STOP_SUCCESSFUL': 300, 'STOP_UNSUCCESSFUL': -300, 'DISCARD': 300, 'GO_UNSUCCESSFUL': -100}
        run_epochs['epoch_class'] = run_epochs['epoch_class'].map(value_mapping)
        log_file_path = None
        for line in log_lines:
            if "run-" + str(run) in line.split(" to ")[-1].strip():
                name_tmp = line.split(" to ")[0].strip()
                if name_tmp.endswith(".log"):
                    log_file_path = name_tmp
                    break
        log_file_path = log_file_path[8:]
        with open(log_file_path, "r") as f:
            lines = f.readlines()
        new_lines = []
        count = 0
        for line in lines:
            if "REW" in line and count < len(run_epochs):
                rew_value = run_epochs["epoch_class"].iloc[count]
                new = line.replace("REW", str(rew_value))
                count += 1
            else:
                new = line
            new_lines.append(new)
        new_path = log_file_path.replace(".log", "_rew_matching.log")
        with open(new_path, "w") as f:
            f.writelines(new_lines)

codes = {"ssd": -2, "st": 30, "go": 10, "all_go": [10, 20], "ssrt": -1}

if __name__ == "__main__":
    bids_root = r"C:\Users\Amedeo Ceglia\Documents\DATA_HDD_JULIEN\TOC_STOP_n_7\bids_test"
    analysis_root = r"C:\Users\Amedeo Ceglia\Documents\DATA_HDD_JULIEN\TOC_STOP_n_7\bids_test\analysis"
    os.makedirs(analysis_root, exist_ok=True)
    T_MIN = -0.25
    T_MAX = 1.5
    freqs = np.arange(1, 30, 1)
    parts = ["01", "02", "03", "04", "05", "06", "07"]
    run_to_exclude = {"05": [5, 6]}
    pd_parts = None
    parts_power = {}
    for part in parts:
        dic_part = {}
        parts_power[part] = {}
        bipolar_raw = concate_runs(part, bids_root, filter=False, run_to_exclude=run_to_exclude.get(part, []))
        total_epochs = annotate_epochs(bipolar_raw)
        annot_df = bipolar_raw.annotations.to_data_frame(time_format='ms')
        percent_stop_response = get_percent_stop_response(annot_df, discard_as_successful=True, ignore_discard=True)
        event_pd = get_event_pd(bipolar_raw, percentile=percent_stop_response)
        annot_df = bipolar_raw.annotations.to_data_frame(time_format='ms')
        data = bipolar_raw.get_data()
        dic_to_save = {'raw': data}
        dic_to_save["fs"] = bipolar_raw.info["sfreq"]
        dic_to_save['channel_names'] = bipolar_raw.info["ch_names"]
        dic_to_save['T_MIN'] = T_MIN
        dic_to_save['T_MAX'] = T_MAX
        dic_to_save['percent_stop_response'] = percent_stop_response
        dic_to_save['go_accuracy'] = get_go_accuracy(annot_df)
        dic_to_save['go_accepted_limit'] = 1
        dic_to_save['annotations_path'] = os.path.join(analysis_root, f"part_{part}_annotations.csv")
        dic_to_save['event_pd_path'] = os.path.join(analysis_root, f"part_{part}_event_pd.csv")
        annot_df.to_csv(dic_to_save['annotations_path'], index=False)
        event_pd.to_csv(dic_to_save['event_pd_path'], index=False)
        np.savez(os.path.join(analysis_root, f"part_{part}_raw.npz"), **dic_to_save, allow_pickle=True)
        continue
        tfr = mne.time_frequency.tfr_array_morlet(
            data[None],
            sfreq=bipolar_raw.info["sfreq"],
            freqs=freqs,
            n_cycles=7,
            output="power",
            n_jobs=2,
        )
        # create_rew_matching_log(annot_df, part)
        # epoch_class = annot_df.groupby(annot_df['epoch_idx']).first()
        # for run in annot_df['run'].unique():
        #     run_epochs = epoch_class[epoch_class['run'] == run]
        #     value_mapping = {'GO_SUCCESSFUL': 100, 'STOP_SUCCESSFUL': 300, 'STOP_UNSUCCESSFUL': -300, 'DISCARD': 300, 'GO_UNSUCCESSFUL': -100}
        # discard_epochs = annot_df.loc[annot_df['epoch_class'] == 'DISCARD', 'epoch_idx']
        # ssd_epoch_class = annot_df.loc[annot_df['description'] == 'SSD', 'epoch_class']
        # discard_epochs = [i for i, epoch in enumerate(ssd_epoch_class) if epoch == 'DISCARD']
        # ssd_values = annot_df.loc[annot_df['description'] == 'SSD', 'duration']
        # # plt.plot(ssd_values.values, label="SSD")
        # # plt.vlines(discard_epochs, ymin=0, ymax=max(ssd_list), color='r', label="Discarded epochs")
        # # plt.legend()
        # # plt.show(block=True)
        hilbert_enveloppe = compute_beta_hilbert_percent(data[None], bipolar_raw.info["sfreq"])
        keys = {'STOP_SUCCESSFUL': 'st', 'STOP_UNSUCCESSFUL': 'st', 'GO_SUCCESSFUL': 'ssd', 'GO_UNSUCCESSFUL': 'ssd'}
        for key, value in keys.items():
            if value not in parts_power[part]:
                parts_power[part][key] = {}
            parts_power[part][key]["tfr"] = get_epoch_power(
                annot_df,
                tfr,
                bipolar_raw.info["sfreq"],
                codes[value],
                key,
                T_MIN,
                T_MAX,
                normalization={"event": codes["all_go"], "tmin": -0.2, "tmax": 0.0},
            )
            parts_power[part][key]["hilbert"] = get_epoch_hilbert(
                annot_df,
                hilbert_enveloppe,
                bipolar_raw.info["sfreq"],
                center_on=codes[value],
                class_filter=key,
                T_MIN=T_MIN,
                T_MAX=T_MAX,
            )
            parts_power[part][key]["raw"] = get_epoch_raw(
                annot_df,
                data,
                bipolar_raw.info["sfreq"],
                center_on=codes[value],
                class_filter=key,
                T_MIN=T_MIN,
                T_MAX=T_MAX,
            )
        
            # save numpy file
            np.savez(os.path.join(analysis_root, f"part_{part}_raw.npz"), **dic_to_save, allow_pickle=True)

        plot_average_analysis(
            {
                "successful_stop": parts_power[part]["STOP_SUCCESSFUL"]["tfr"].mean(axis=0),
                "successful_go": parts_power[part]["GO_SUCCESSFUL"]["tfr"].mean(axis=0),
                "unsuccessful_stop": parts_power[part]["STOP_UNSUCCESSFUL"]["tfr"].mean(axis=0),
            },
            ssrt,
            freqs,
            T_MIN,
            T_MAX,
            bipolar_raw.info["ch_names"],
            output_path=os.path.join(analysis_root, f"part_{part}_average_analysis.png"),
        )
        plt.close("all")

        dic_part["part"] = [part]
        dic_part["ssrt"] = [ssrt]
        dic_part["ssd"] = [np.mean(ssd_list)]
        dic_part["rt"] = [np.mean(rt_list)]
        dic_part["st_rt"] = [np.mean(st_rt_list)]
        dic_part["percent_stop_response"] = [percent_stop_response]
        dic_part["go_accuracy"] = [get_go_accuracy(annot_df)]
        pd_parts = pd.concat([pd_parts, pd.DataFrame(dic_part)], ignore_index=True)
    
    # plot_beh_data(pd_parts)
    # plt.savefig(os.path.join(analysis_root, "behavioral_data.png"))
    # plt.close("all")
    # grand_average_st_envelope = np.concatenate([parts_power[part]["STOP_SUCCESSFUL"]["hilbert"] for part in parts if part != "05"], axis=0).mean(axis=0)
    # grand_average_go_envelope = np.concatenate([parts_power[part]["GO_SUCCESSFUL"]["hilbert"] for part in parts if part != "05"], axis=0).mean(axis=0)
    # grand_average_us_st_envelope = np.concatenate([parts_power[part]["STOP_UNSUCCESSFUL"]["hilbert"] for part in parts if part != "05"], axis=0).mean(axis=0)
    # mean_ssrt = pd_parts["ssrt"].mean()
    # plot_grand_average_enveloppe(
    #     {
    #         "successful_stop": grand_average_st_envelope.mean(axis=0),
    #         "successful_go": grand_average_go_envelope.mean(axis=0),
    #         "unsuccessful_stop": grand_average_us_st_envelope.mean(axis=0),
    #     }, 
    #     mean_ssrt, T_MIN, T_MAX, output_path=os.path.join(analysis_root, f"grand_average_enveloppe.png")
    # )
    # plt.close("all")
