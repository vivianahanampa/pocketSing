import json
import tqdm
import h5py
import pandas as pd


def get_true_label(loader, data_set, true_label=""):
    epoch = 0
    list_keypoints_instance = []
    list_video_name = []
    cnt = 0

    with tqdm.tqdm(
        enumerate(loader),
        total=len(loader),
        desc=f"Train Epoch {epoch }:",
        bar_format="{desc:<18.23}{percentage:3.0f}%|{bar:20}{r_bar}",
    ) as tepoch:
        for i, data in tepoch:
            # print(len(data))
            inputs_total, labels_total, videos_name_total, ga = data
            if inputs_total is None:
                break
            for j in range(len(inputs_total)):
                inputs = inputs_total[j]
                labels = labels_total[j]
                videos_name_total[j]
                label_name = data_set.inv_dict_labels_dataset[labels.item()]
                # print("label_name:",label_name)
                if true_label in label_name:
                    list_keypoints_instance.append(inputs)
                    list_video_name.append(label_name)
                    cnt += 1
    print("Total :", cnt)
    return list_keypoints_instance, list_video_name


def get_data_from_h5(path: str):
    return h5py.File(path, "r")


def load_keypoints_reference(landmarks_ref_path: str):
    df_keypoints = pd.read_csv(landmarks_ref_path)
    section_keypoints = (df_keypoints["Section"] + "_" + df_keypoints["Key"]).values
    # print(f'section_keypoints : {len(section_keypoints)} -- uniques: {len(set(section_keypoints))}')
    # print('section_keypoints used:')
    # print(section_keypoints)
    symmetric_index = df_keypoints["SymmetricIndex"] - 1
    return section_keypoints, symmetric_index


def encode_labels(labels):
    unique_labels = sorted(set(labels))
    dict_labels = {label: idx for idx, label in enumerate(unique_labels)}
    inv_dict_labels = {idx: label for label, idx in dict_labels.items()}
    return dict_labels, inv_dict_labels


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def get_dataset_from_hdf5(
    path,
    landmarks_ref,
    dict_labels_dataset=None,
    inv_dict_labels_dataset=None,
    use_filter_frames=False,
    min_frames_possible=6,
):
    print(f"path                  : {path}")
    print(f"landmarks_ref         : {landmarks_ref}")

    section_keypoints, symmetric_index = load_keypoints_reference(landmarks_ref)

    print("Reading dataset metadata...")
    data = get_data_from_h5(path)
    keys = list(data.keys())

    # Extract all labels and video names
    labels_dataset = []
    video_name_dataset = []

    valid_keys = []

    for key in tqdm.tqdm(keys):
        entry = data[key]
        data_video = entry["data"]
        data_label = entry["label"][()].decode("utf-8")
        data_video_name = entry["video_name"][()].decode("utf-8")

        if use_filter_frames:
            if data_video.shape[0] < min_frames_possible:
                continue

        labels_dataset.append(data_label)
        video_name_dataset.append(data_video_name.encode("utf-8"))
        valid_keys.append(key)

    if dict_labels_dataset is None or inv_dict_labels_dataset is None:
        dict_labels_dataset, inv_dict_labels_dataset = encode_labels(labels_dataset)

    # print('Label frequency:')
    # print(dict(Counter(labels_dataset)))

    encoded_dataset = [dict_labels_dataset[label] for label in labels_dataset]
    # print(f'label encoding completed. Total encoded samples: {len(encoded_dataset)}')
    # print(f'total unique labels: {len(dict_labels_dataset)}')

    return (
        data,  # h5py.File object (to access on-demand)
        valid_keys,  # keys for __getitem__
        video_name_dataset,  # just names
        labels_dataset,  # raw labels (for backup or use in logs)
        encoded_dataset,  # labels as integers
        dict_labels_dataset,
        inv_dict_labels_dataset,
        section_keypoints,
        symmetric_index,
    )
