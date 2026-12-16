"""Data loading, cleaning and merging for the Tourism Experience Analytics project."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AREAS = {1: "Bali", 2: "Malang", 3: "Yogyakarta"}
TABLES = ["City", "Continent", "Country", "Item", "Mode", "Region", "Transaction", "Type", "User"]


def load_raw(path=DATA):
    return {n: pd.read_excel(Path(path) / f"{n}.xlsx") for n in TABLES}


def clean_and_merge(raw, log=print):
    """Clean every table and merge into one master dataset (one row per transaction)."""
    r = {k: v.copy() for k, v in raw.items()}
    # "-" is a placeholder for unknown (ID 0) in the lookup tables
    for t, col in [("City", "CityName"), ("Country", "Country"), ("Region", "Region"),
                   ("Continent", "Continent"), ("Mode", "VisitMode")]:
        r[t][col] = r[t][col].replace("-", np.nan)
    r["User"]["CityId"] = r["User"]["CityId"].fillna(0).astype(int)

    tr = r["Transaction"]
    n0 = len(tr)
    tr = tr.drop_duplicates("TransactionId")
    log(f"duplicate TransactionIds removed: {n0 - len(tr)}")
    n1 = len(tr)
    tr = tr[tr["Rating"].between(1, 5) & tr["VisitMonth"].between(1, 12)]
    log(f"invalid rating/month rows removed: {n1 - len(tr)}")
    tr = tr.dropna(subset=["UserId", "AttractionId", "Rating"])

    user = (r["User"]
            .merge(r["Continent"].rename(columns={"Continent": "UserContinent"}), on="ContinentId", how="left")
            .merge(r["Region"][["RegionId", "Region"]].rename(columns={"Region": "UserRegion"}), on="RegionId", how="left")
            .merge(r["Country"][["CountryId", "Country"]].rename(columns={"Country": "UserCountry"}), on="CountryId", how="left")
            .merge(r["City"][["CityId", "CityName"]].rename(columns={"CityName": "UserCity"}), on="CityId", how="left"))

    # NOTE: Item.AttractionCityId is an *area code* (1 = Bali, 2 = Malang, 3 = Yogyakarta), not a CityId from City.xlsx.
    # All 30 attractions are in Indonesia (see AttractionAddress), so area/country are derived from the code.
    item = r["Item"].drop_duplicates("AttractionId").merge(r["Type"], on="AttractionTypeId", how="left")
    item["AttractionCity"] = item["AttractionCityId"].map(AREAS)
    item["AttractionCountry"] = "Indonesia"

    mode = r["Mode"].rename(columns={"VisitModeId": "VisitModeId"})
    tr = tr.rename(columns={"VisitMode": "VisitModeId"})
    df = (tr.merge(user, on="UserId", how="left")
            .merge(item, on="AttractionId", how="left")
            .merge(mode, on="VisitModeId", how="left"))
    assert len(df) == len(tr), "merge changed the row count - check duplicate keys"
    df["VisitDate"] = pd.to_datetime(dict(year=df.VisitYear, month=df.VisitMonth, day=1))
    log(f"master dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def load_master():
    return pd.read_csv(DATA / "master.csv", parse_dates=["VisitDate"])
