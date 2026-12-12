import numpy as np
import pandas as pd


def make_val_windows(df,
                 features,
                 target_features,
                 input_steps = 30,
                 output_steps = 10, stride = 5
                 ):
    X_list = []
    y_list = []
    for traj_id, traj_df in df.groupby("trajectory_ID", sort=False):
        traj_df = traj_df.sort_values("TIMESTAMP")
        X_values = traj_df[features].to_numpy(dtype=np.float32)
        y_values = traj_df[target_features].to_numpy(dtype=np.float32)
        n = len(traj_df)
        section = input_steps + output_steps
        for i in range(section, n+1, stride):
            # Past 30 minutes: 5 features per time step
            input_window = X_values[
                i - section : i - output_steps
            ]

            # Next 10 minutes: predict X and Y
            output_window = y_values[
                i - output_steps :
                i
            ]

            X_list.append(input_window)
            y_list.append(output_window)

        if not X_list:
            raise ValueError(
                "No complete windows found. Check trajectory lengths."
            )

    X = np.stack(X_list).astype(np.float32)
    y = np.stack(y_list).astype(np.float32)

    return X, y


OFFSET_SCALE_M = 6000.0

def val_df2windows(df_X,
                   df_y,
                   features,
                   target_features, cluster_number) :
    X_list = []
    y_list = []
    last_list = []
    traj_cluster_X = df_X[df_X["assigned_cluster"] == cluster_number]
    traj_cluster_y = df_y[df_y["index"].isin(traj_cluster_X["index"].unique().tolist())]
    for idx in traj_cluster_X["index"].unique():
        section_X = (traj_cluster_X[traj_cluster_X["index"] == idx][features].to_numpy(dtype=np.float32).copy())
        section_y = (traj_cluster_y[traj_cluster_y["index"] == idx][target_features].to_numpy(dtype=np.float32).copy())

        ####################################################################################
        last_xy_m = (section_X[-1, :2]).copy()
        section_X[:, :2] = ((section_X[:, :2] - last_xy_m)/OFFSET_SCALE_M).copy()
        section_y = ((section_y - last_xy_m)/OFFSET_SCALE_M).copy()  # targets = offsets
        # at evaluation: y_pred_abs = y_pred + last
        #####################################################################################
        last_list.append(last_xy_m)
        X_list.append(section_X)
        y_list.append(section_y)


    return np.stack(X_list).astype(np.float32), np.stack(y_list).astype(np.float32), np.stack(last_list).astype(np.float32)


def val_df2windows_all(df_X,
                   df_y,
                   features,
                   target_features) :
    X_list = []
    y_list = []
    last_list = []
    traj_cluster_X = df_X
    traj_cluster_y = df_y
    for idx in traj_cluster_X["index"].unique():
        section_X = (traj_cluster_X[traj_cluster_X["index"] == idx][features].to_numpy(dtype=np.float32).copy())
        section_y = (traj_cluster_y[traj_cluster_y["index"] == idx][target_features].to_numpy(dtype=np.float32).copy())

        ####################################################################################
        last_xy_m = (section_X[-1, :2]).copy()
        section_X[:, :2] = ((section_X[:, :2] - last_xy_m)/OFFSET_SCALE_M).copy()
        section_y = ((section_y - last_xy_m)/OFFSET_SCALE_M).copy()  # targets = offsets
        # at evaluation: y_pred_abs = y_pred + last
        #####################################################################################
        last_list.append(last_xy_m)
        X_list.append(section_X)
        y_list.append(section_y)


    return np.stack(X_list).astype(np.float32), np.stack(y_list).astype(np.float32), np.stack(last_list).astype(np.float32)



def make_windows(df,
                 features,
                 target_features,
                 input_steps=30,
                 output_steps=10,
                 stride=1):

    X_list = []
    y_list = []
    last_list = []

    for traj_id, traj_df in df.groupby("trajectory_ID", sort=False):

        traj_df = traj_df.sort_values("TIMESTAMP")

        X_values = traj_df[features].to_numpy(dtype=np.float32)
        y_values = traj_df[target_features].to_numpy(dtype=np.float32)

        n = len(traj_df)

        for i in range(0, n - input_steps - output_steps + 1, stride):

            # Past input_steps observations
            input_window = X_values[
                i : i + input_steps
            ].copy()

            # Next output_steps observations
            output_window = y_values[
                i + input_steps : i + input_steps + output_steps
            ].copy()

            # Convert coordinates into offsets relative to the last observed position
            last_xy_m = input_window[-1, :2].copy()

            input_window[:, :2] = (
                (input_window[:, :2] - last_xy_m) / OFFSET_SCALE_M
            )

            output_window = (
                (output_window - last_xy_m) / OFFSET_SCALE_M
            )

            last_list.append(last_xy_m)
            X_list.append(input_window)
            y_list.append(output_window)

    X = np.stack(X_list).astype(np.float32)
    y = np.stack(y_list).astype(np.float32)
    last_list = np.stack(last_list).astype(np.float32)

    return X, y, last_list