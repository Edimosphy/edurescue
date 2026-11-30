# EduRescue - Project Brief and Approved Decisions

## Purpose
Help governments, NGOs and donors identify education challenges across Africa and make better-informed
resource decisions, using only the supplied datasets.

## Strict rules
- Never invent data or statistical findings; never treat missing values as zero.
- Join on ISO3 codes. Original datasets in `data/raw/` are never modified.
- Show the observation year for every indicator; do not treat different years as the same year.
- Label the Education Vulnerability Index (EVI) as a constructed analytical index, not an official ranking.
- Projections are illustrative scenarios, never guaranteed results.

## Approved decisions (Phase 1 review)
1. Map file: `data/raw/custom_geo.json`; master country identifier is `properties.iso_a3`.
   Mauritius (MUS) and Seychelles (SYC) are missing from the map; no boundaries are invented.
   Western Sahara (ESH) and Mayotte (MYT) are non-sovereign features and are labelled separately.
2. "Pre-primary age" (children-not-in-school.csv) is UNVERIFIED (definition, unit, source).
   Kept in data-quality documentation only; excluded from EVI and recommendations.
3. Out-of-school children stay as raw counts. No rates without a valid age-specific population
   denominator. GeoJSON `pop_est` is NOT used. Country comparisons must disclose the population-size limitation.
4. Retention and infrastructure indicators are excluded from the initial EVI (no data supplied).
5. Before calculating the EVI, define: indicator direction, normalisation, observation-year treatment,
   weighting, and minimum coverage. Countries without enough comparable data = "Insufficient data".
6. Only one copy of each byte-identical dataset is kept.

## Raw datasets (data/raw/)
- basic_edu_share.csv
- learning_adjusted_years.csv
- out_of_school_children.csv
- gender_edu_gap.csv
- children-not-in-school.csv (unverified indicator)
- custom_geo.json

## Phases
1 Inspect (done) | 2 Setup (this phase) | 3 Clean and integrate | 4 Validate map matching | 5 EVI |
6 Dashboard | 7 Country analysis | 8 Interventions | 9 Resource allocation | 10 Impact monitoring |
11 Reports | 12 Test and deploy. Each phase waits for user confirmation.
