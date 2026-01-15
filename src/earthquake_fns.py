## Hanz Han 44320570
## Junmin Lee 53287991
## Shawn Kim 36887479

import numpy as np
import pandas as pd

def get_coastlines(coasts_file):
    try:
        data = pd.read_csv(coasts_file, header=0)

        lon_coast = data.iloc[:, 0].to_numpy(dtype=float)
        lat_coast = data.iloc[:, 1].to_numpy(dtype=float)

        return lon_coast, lat_coast
    except Exception as e:
        raise IOError(f"Unable to load coastline data: {e}")


def get_plate_boundaries(plates_file):
    try:
        data = pd.read_csv(plates_file, header=0)
        pb_dict = {}

        for plate in data.iloc[:, 0].unique():
            subset = data[data.iloc[:, 0] == plate]

            coords = subset.iloc[:, [2, 1]].to_numpy(dtype=float)
            pb_dict[plate] = coords

        return pb_dict
    except Exception as e:
        raise IOError(f"Unable to load plate boundary data: {e}")


def get_earthquakes(filename):
    try:
        earthquakes = pd.read_csv(filename)
        return earthquakes
    except Exception as e:
        raise IOError(f"Unable to load earthquake dataset: {e}")

def parse_earthquakes_to_np(df):
    try:
        lats = df['Latitude'].to_numpy()
        lons = df['Longitude'].to_numpy()
        depths = df['Depth'].to_numpy()
        magnitudes = df['Magnitude'].to_numpy()
        times = pd.to_datetime(df['Time']).to_numpy()
        return lats, lons, depths, magnitudes, times
    except KeyError as e:
        raise KeyError(f"Missing required column in DataFrame: {e}")
    except Exception as e:
        raise ValueError(f"Error parsing earthquake data: {e}")

def select_quake_subset(df, times=None, lons=None, lats=None, depths=None, mags=None):
    """
    Picks earthquakes that fall inside the ranges you choose.

    Parameters:
    - df: DataFrame containing earthquake data.
    - times: list or tuple [start_time, end_time], inclusive.
    - lons: list or tuple [min_lon, max_lon], inclusive.
    - lats: list or tuple [min_lat, max_lat], inclusive.
    - depths: list or tuple [min_depth, max_depth], inclusive.
    - mags: list or tuple [min_mag, max_mag], inclusive.

    Returns:
    - df_sub: DataFrame filtered according to the given criteria.

    Notes:
    - If no optional arguments are provided, the original DataFrame is returned.
    - Each optional argument filters the DataFrame based on that range.
    """

    df_sub = df.copy()

    df_sub["Time"] = pd.to_datetime(df_sub["Time"], format="mixed")

    if times is not None:
        start_time, end_time = times
        start_time = pd.to_datetime(start_time)
        end_time = pd.to_datetime(end_time)
        df_sub = df_sub[(df_sub["Time"] >= start_time) &
                        (df_sub["Time"] <= end_time)]

    if lons is not None:
        min_lon, max_lon = lons
        df_sub = df_sub[(df_sub["Longitude"] >= min_lon) &
                        (df_sub["Longitude"] <= max_lon)]

    if lats is not None:
        min_lat, max_lat = lats
        df_sub = df_sub[(df_sub["Latitude"] >= min_lat) &
                        (df_sub["Latitude"] <= max_lat)]

    if depths is not None:
        min_depth, max_depth = depths
        df_sub = df_sub[(df_sub["Depth"] >= min_depth) &
                        (df_sub["Depth"] <= max_depth)]

    if mags is not None:
        min_mag, max_mag = mags
        df_sub = df_sub[(df_sub["Magnitude"] >= min_mag) &
                        (df_sub["Magnitude"] <= max_mag)]

    return df_sub

def get_slope(start_pt, end_pt):
    """
    Calculates the slope angle between two points in degrees.

    Parameters:
    - start_pt: list or tuple [x1, y1] in km.
    - end_pt: list or tuple [x2, y2] in km.

    Returns:
    - slope: slope angle between the two points, in degrees.

    Notes:
    - Raises ValueError if the x-coordinates of the two points are the same.
    """
    x1, y1 = start_pt
    x2, y2 = end_pt

    dx = x2 - x1
    dy = y2 - y1

    if dx == 0:
        raise ValueError("Cannot compute slope: the x-coordinates of the start and end points are the same.")

    slope_rad = np.arctan(dy / dx)
    slope_deg = np.degrees(slope_rad)

    return slope_deg

