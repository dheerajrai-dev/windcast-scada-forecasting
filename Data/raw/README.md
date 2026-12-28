# Raw SCADA Dataset — Vestas V52 (DkIT Ireland)

## Overview

This directory holds the raw 10-minute SCADA telemetry file for an **850 kW Vestas V52** wind turbine located at Dundalk Institute of Technology (DkIT), Ireland.

- **Authors:** Byrne & MacArtain (2022)
- **License:** Creative Commons Attribution (CC BY)
- **Original File:** `VestasV52_10_min_raw_SCADA_DkIT 30_Jan2006-12_Mar2020.xlsx` (~78 MB)
- **Time Span:** 30 January 2006 to 12 March 2020
- **Size:** 653,103 rows × 22 columns (10-minute intervals)

## Source & Download

- **Mendeley Data Repository (DOI `10.17632/tm988rs48k.2`):** https://data.mendeley.com/datasets/tm988rs48k
- **Data-in-Brief Article (PMC):** https://pmc.ncbi.nlm.nih.gov/articles/PMC10205423/

Place the downloaded `.xlsx` file inside `Data/raw/` before running `data_cleaning.ipynb`.

## What the Dataset Contains

Every row is a 10-minute summary of wind conditions (measured by a 2-D ultrasonic Thies Clima anemometer on the nacelle), turbine mechanical state (rotor/generator RPM and blade pitch angle), electrical output (active and reactive power), and component temperatures.

## Columns & Units

| Column | Description | Unit |
|---|---|---|
| `Timestamps` | Timestamp in 10-minute intervals | Date/Time |
| `WindSpeed` | Average 10-minute wind speed | m/s |
| `StdDevWindSpeed` | Wind speed standard deviation in 10-minute period | m/s |
| `WindDirAbs` | Average 10-minute absolute wind direction | deg |
| `WindDirRel` | Relative direction of nacelle with respect to `WindDirAbs` | deg |
| `Power` | Average 10-minute active power output | kW |
| `MaxPower` | Maximum 10-minute power output | kW |
| `MinPower` | Minimum 10-minute power output | kW |
| `StdDevPower` | Power output standard deviation in 10-minute period | kW |
| `AvgRPow` | Average 10-minute reactive power output | kVAR |
| `Pitch` | Blade pitch angle (in raw Excel SCADA table; omitted from summary PDF) | deg |
| `GenRPM` | Electrical generator speed | RPM |
| `RotorRPM` | Wind turbine rotor speed | RPM |
| `EnvirTemp` | Environmental temperature outside the nacelle | °C |
| `NacelTemp` | Temperature inside the nacelle space | °C |
| `GearOilTemp` | Gearbox oil temperature | °C |
| `GearBearTemp` | Gearbox bearing temperature | °C |
| `GenTemp` | Generator temperature (inactive sensor) | — |
| `GenPh1Temp` | Generator phase 1 winding temperature | °C |
| `GenPh2Temp` | Generator phase 2 winding temperature *(listed as phase 3 in source PDF)* | °C |
| `GenPh3Temp` | Generator phase 3 winding temperature | °C |
| `GenBearTemp` | Generator bearing temperature | °C |

## Documented Special Values & Anomalies

- **Inactive `GenTemp` sensor:** Documented as `-999` (inactive) in the parameter sheet and stored as constant `999` in the raw Excel file; dropped during cleaning.
- **Blade-pitch fault / shutdown states:** When the turbine feathers its blades during shutdowns or faults, `Pitch` locks near `86.6°` (`>= 80°`) and power drops near `0 kW` even in high wind. These rows are masked to `NaN` during cleaning.
- **Gearbox replacement outage:** From `4 October 2018` to `27 July 2019`, the turbine underwent gearbox replacement with no positive power generation. Modeling stops at `30 September 2018`.
- **Negative standby draw & telemetry glitches:** Small negative power values reflect standby electronics draw (clipped to `0 kW`), while impossible 16-bit sensor spikes (e.g., `-3276.8`, `3276.7`, or extreme wind/temperature outliers) are masked to `NaN`.
- **Missing timestamps:** Longer logger dropouts (`> 20 minutes`) are left as `NaN` on a strict 10-minute grid rather than interpolated.
