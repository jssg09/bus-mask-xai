import pandas as pd

from src.pilot.sample import SAMPLE_CSV, exclude_holdout_patients


def test_exclude_holdout_patients_drops_every_view_of_reserved_cases():
    sample = pd.read_csv(SAMPLE_CSV, dtype={"Case": str})
    reserved = sample.loc[sample["split"] == "comprobacion", "Case"]
    case = reserved.iloc[0]
    df = pd.DataFrame({"ID": [f"bus_{case}-l", f"bus_{case}-r", "bus_x-l"], "Case": [case, case, "no_reservado"]})
    kept = exclude_holdout_patients(df)
    assert list(kept["ID"]) == ["bus_x-l"]
