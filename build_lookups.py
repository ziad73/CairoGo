import pandas as pd
from pathlib import Path

PACK = Path("data/CairoGo_pack_v02")
OUT = Path("models")

zones = pd.read_csv(PACK / "zones.csv")
drivers = pd.read_csv(PACK / "drivers.csv")

# Prepare the lookup tables
zone_lookup = zones[
    ["zone_name", "legacy_name", "zone_type", "has_metro"]
]

driver_lookup = drivers[
    ["driver_id", "rating_avg", "experience_months"]
]

# Saving the lookup tables
zone_lookup.to_csv(OUT / "zone_lookup.csv", index = False)
driver_lookup.to_csv(OUT / "driver_lookup.csv", index=False)

print("Zones:", len(zone_lookup))
print("Drivers:", len(driver_lookup))