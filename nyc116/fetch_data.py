"""Re-download the real data behind config.py from NY Open Data (no API key needed).

  python nyc116/fetch_data.py            # refresh: M116 speeds/trips by hour, ridership, station entries
  python nyc116/fetch_data.py --after    # validation: M116 monthly 4-5 pm speeds through the newest month

Run --after once MTA publishes December 2026 (likely mid-January 2027) to compare the real
post-bus-lane speed with the model's prediction (nyc116/results/case_study.csv).
Saves CSVs in nyc116/data/.
"""
import argparse
import csv
import json
import os
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SODA = "https://data.ny.gov/resource/{}.json?"
SEG_SPEEDS = "kufs-yh3x"        # MTA Bus Route Segment Speeds: Beginning 2025
BUS_RIDERSHIP = "gxb3-akrn"     # MTA Bus Hourly Ridership: Beginning 2025
SUBWAY_RIDERSHIP = "5wq4-mkjj"  # MTA Subway Hourly Ridership: Beginning 2025
# M116 timepoint segments covering Madison Ave - 1st Ave
EB_SEG = "next_timepoint_stop_name='1 AV/E 116 ST' AND timepoint_stop_name='E 116 ST/MADISON AV'"
WB_SEG = "timepoint_stop_name='E 116 ST/PLEASANT AV' AND next_timepoint_stop_name='E 116 ST/MADISON AV'"


def soda(dataset, **params):
    url = SODA.format(dataset) + urllib.parse.urlencode({f"${k}": v for k, v in params.items()})
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read())


def save(name, rows):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    print("wrote", path, f"({len(rows)} rows)")


def refresh():
    for tag, seg in (("EB", EB_SEG), ("WB", WB_SEG)):
        rows = soda(SEG_SPEEDS,
                    select="year,hour_of_day,avg(road_distance) as miles,"
                           "avg(average_road_speed) as mph,sum(bus_trip_count) as trips",
                    where=f"route_id='M116' AND {seg} AND year='2025'",
                    group="year,hour_of_day", order="hour_of_day", limit=100)
        save(f"m116_{tag}_speed_by_hour_2025.csv", rows)
    rows = soda(BUS_RIDERSHIP, select="date_extract_hh(transit_timestamp) as hour,sum(ridership) as riders",
                where="bus_route='M116' AND transit_timestamp between '2025-10-01' and '2025-10-31'",
                group="hour", order="hour", limit=100)
    save("m116_ridership_by_hour_oct2025.csv", rows)
    # monthly total per hour of day; divide by 30 for an average day
    rows = soda(SUBWAY_RIDERSHIP, select="date_extract_hh(transit_timestamp) as hour,sum(ridership) as entries_month",
                where="station_complex='116 St (6)' AND transit_timestamp between '2025-10-01' and '2025-10-31'",
                group="hour", order="hour", limit=100)
    save("station_116st_6_entries_by_hour_oct2025.csv", rows)


def after_check():
    """Monthly 4-5 pm speed (mean over day-of-week rows, same as the calibration target): compare months after Dec 2 2026 with the model."""
    for tag, seg in (("EB", EB_SEG), ("WB", WB_SEG)):
        rows = soda(SEG_SPEEDS,
                    select="year,month,avg(average_road_speed) as mph,sum(bus_trip_count) as trips",
                    where=f"route_id='M116' AND {seg} AND hour_of_day='16'",
                    group="year,month", order="year,month", limit=200)
        save(f"m116_{tag}_monthly_4pm.csv", rows)
        for r in rows[-6:]:
            print(tag, r["year"], r["month"], round(float(r["mph"]), 2), "mph")
    print("Bus lanes fully opened Dec 2, 2026; months from 2026-12 on are the 'after' period.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--after", action="store_true")
    a = p.parse_args()
    after_check() if a.after else refresh()
