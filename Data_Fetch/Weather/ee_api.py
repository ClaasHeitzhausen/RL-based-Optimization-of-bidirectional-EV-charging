#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import ee
from datetime import datetime, timedelta

# 0. Get Earth Engine going
PROJECT_ID = "master-thesis-weather"
ee.Initialize(project=PROJECT_ID)

# 1. Stuff to set

# Germany box thing
GERMANY_BBOX = {
    "lat_min": 47.27,
    "lat_max": 55.10,
    "lon_min": 5.87,
    "lon_max": 15.04,
}

# Grid, same idea as in your GridSpec default
GRID_HEIGHT = 15
GRID_WIDTH = 10

# Time range – GFS in GEE is around from 2015-07-01 onward
START_DATE = "2015-08-01"
END_DATE   = "2025-09-22"

# "2025-09-22"

# Forecast horizon in hours (0..72 = exactly 3 days)
# If you want 78h or whatever, just change it.
MAX_FORECAST_HOURS = 96

# GFS dataset in GEE
GFS_COLLECTION_ID = "NOAA/GFS0P25"

# Bands we want
BANDS = [
    "temperature_2m_above_ground",          # K
    "u_component_of_wind_10m_above_ground", # m/s
    "v_component_of_wind_10m_above_ground", # m/s
    "downward_shortwave_radiation_flux",    # W/m2
    "total_cloud_cover_entire_atmosphere",  # %
    "total_precipitation_surface",          # kg/m2
]

# Sampling resolution in meters
SCALE_METERS = 28000

# Folder in Google Drive where the stuff goes
DRIVE_FOLDER = "gee_gfs_germany_12utc"

# 2. Helper stuff

def month_range(start_date_str, end_date_str):
    """Makes (year, month, month_start, month_end) tuples from START_DATE to END_DATE."""
    start = datetime.fromisoformat(start_date_str)
    end   = datetime.fromisoformat(end_date_str)

    cur = datetime(start.year, start.month, 1)
    out = []
    while cur <= end:
        year = cur.year
        month = cur.month
        if month == 12:
            nxt = datetime(year + 1, 1, 1)
        else:
            nxt = datetime(year, month + 1, 1)
        month_end = min(nxt - timedelta(seconds=1), end)
        month_start = max(cur, start)
        out.append((year, month, month_start, month_end))
        cur = nxt
    return out


def build_germany_grid():
    """
    Builds a FeatureCollection of points over the Germany box
    with GRID_HEIGHT x GRID_WIDTH pixels.
    """
    lat_min = GERMANY_BBOX["lat_min"]
    lat_max = GERMANY_BBOX["lat_max"]
    lon_min = GERMANY_BBOX["lon_min"]
    lon_max = GERMANY_BBOX["lon_max"]

    lat_span = lat_max - lat_min
    lon_span = lon_max - lon_min

    features = []
    for r in range(GRID_HEIGHT):
        for c in range(GRID_WIDTH):
            # Pixel center, same as in your GridSpec
            lat = lat_max - (r + 0.5) * (lat_span / GRID_HEIGHT)
            lon = lon_min + (c + 0.5) * (lon_span / GRID_WIDTH)
            point = ee.Geometry.Point([lon, lat])
            feat = ee.Feature(point, {
                "row": r,
                "col": c,
                "latitude": lat,
                "longitude": lon,
            })
            features.append(feat)

    return ee.FeatureCollection(features)


def build_gfs_collection_for_month(month_start, month_end, region):
    """
    GFS ImageCollection for one month/region,
    forecast horizons 0..MAX_FORECAST_HOURS and only the 12-UTC runs.
    """
    col = (
    ee.ImageCollection(GFS_COLLECTION_ID)
    .filterDate(month_start.isoformat(), (month_end + timedelta(days=1)).isoformat())
    .filterBounds(region)
    .filter(ee.Filter.lte("forecast_hours", MAX_FORECAST_HOURS))
    .filter(ee.Filter.gt("forecast_hours", 0))  # yeah, using > 0 here
    .filter(ee.Filter.listContains('system:band_names',
                                   'downward_shortwave_radiation_flux'))  # extra safety, just to be safe
    .select(BANDS)
    )

    def add_creation_hour(img):
        ct = ee.Date(img.get("creation_time"))
        return img.set("creation_hour", ct.get("hour"))

    col = col.map(add_creation_hour)
    col = col.filter(ee.Filter.eq("creation_hour", 12))  # only 12 UTC runs

    return col


def add_meta_to_image(image):
    """Puts some metadata onto the image so it shows up later in the samples."""
    return image.set({
        "creation_time": image.get("creation_time"),
        "forecast_hours": image.get("forecast_hours"),
        "forecast_time": image.get("forecast_time"),
    })


def sample_collection_on_grid(gfs_collection, grid_points):
    """
    Samples the GFS ImageCollection on the grid points.
    One row = one time x one point.
    """

    def sample_one_image(image):
        img = add_meta_to_image(image)
        samples = img.sampleRegions(
            collection=grid_points,
            scale=SCALE_METERS,
            geometries=False   # no need to dump geometries too, saves space
        )

        def add_image_props(feat):
            return feat.set({
                "creation_time": img.get("creation_time"),
                "forecast_hours": img.get("forecast_hours"),
                "forecast_time": img.get("forecast_time"),
            })

        return samples.map(add_image_props)

    fc_list = gfs_collection.map(sample_one_image)
    return fc_list.flatten()


def export_month_to_drive(fc, year, month):
    """Ships one FeatureCollection out as a CSV to Google Drive."""
    month_str = f"{month:02d}"
    desc = f"gfs_germany_12utc_{year}_{month_str}"
    file_prefix = f"gfs_germany_12utc_{year}_{month_str}"

    task = ee.batch.Export.table.toDrive(
        collection=fc,
        description=desc,
        folder=DRIVE_FOLDER,
        fileNamePrefix=file_prefix,
        fileFormat="CSV"
    )
    task.start()
    print(f"Started export task: {desc}")

# 3. Main run

def main():
    region = ee.Geometry.Rectangle([
        GERMANY_BBOX["lon_min"],
        GERMANY_BBOX["lat_min"],
        GERMANY_BBOX["lon_max"],
        GERMANY_BBOX["lat_max"],
    ])

    grid_fc = build_germany_grid()
    months = month_range(START_DATE, END_DATE)

    print(f"Starting GFS export (12 UTC) for Germany from {START_DATE} to {END_DATE}")
    print(f"Grid: {GRID_HEIGHT} x {GRID_WIDTH} = {GRID_HEIGHT * GRID_WIDTH} points")

    for (year, month, m_start, m_end) in months:
        print(f"\nMonth {year}-{month:02d}: {m_start.date()} to {m_end.date()}")

        gfs_col = build_gfs_collection_for_month(m_start, m_end, region)

        # Checking collection size is still okay here
        size = gfs_col.size().getInfo()
        if size == 0:
            print("  -> no GFS data in this month, skipping it.")
            continue

        print(f"  -> {size} GFS images (12 UTC, 0..{MAX_FORECAST_HOURS}h)")

        fc_samples = sample_collection_on_grid(gfs_col, grid_fc)

        # IMPORTANT: don't do fc_samples.size().getInfo() here, way too annoying/expensive
        # If you just want a rough guess:
        estimated_count = size * GRID_HEIGHT * GRID_WIDTH
        print(f"  -> roughly {estimated_count} rows (point x forecast time) will get exported")

        export_month_to_drive(fc_samples, year, month)
        print("  -> export task kicked off.")

    print("\nAll export tasks started. Check the Earth Engine web interface (Tasks) for status.")


if __name__ == "__main__":
    main()