"""Build customer_history.csv (customer_id,completed_trips) for policy.py."""
import sys
from pathlib import Path
import pandas as pd

# calculate the number of successful trips per customer
pack = Path(sys.argv[1])
cols = ["customer_id", "request_failed"]  # two columns needed

trips = pd.read_csv(pack / "trips.csv", usecols=cols)  # read the older labelled trips
recent = pd.read_csv(pack / "recent_labelled.csv", usecols=cols)  # read the newer labelled trips
both = pd.concat([trips, recent], ignore_index=True)  # concatenate both periods into one table

done = both[both["request_failed"] == 0]  # keep only requests that did not fail
hist = done.groupby("customer_id").size().rename("completed_trips").reset_index()  # count successful trips per customer

out = Path(__file__).resolve().parent / "customer_history.csv"  # store the number of successful trips for each customer
hist.to_csv(out, index=False)  # write the csv without row numbers
print(f"wrote {out} ({len(hist)} customers)")  # report how many customers were found