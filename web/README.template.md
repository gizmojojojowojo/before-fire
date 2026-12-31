# Day Before the Fire

**How location affected home loss in {{fires}} wildfires: a lidar study.** Laser scans taken before each fire, matched to what happened to {{homes}} homes.

The site in `docs/` is a 3D view of three real neighborhoods, before and after, plus the findings. It uses plain WebGL2 and no libraries.

By [Joe Unhammer](https://junhammer.com), creator of [LandmAIn](https://landmain.io).

## What it found

- **What happened next door was the best clue.** Of what a full model could explain, nearby homes' outcomes carried {{nbshare}}% and the house itself {{houseshare}}%. On homes with complete inspection forms, with siding, vents, windows and decks added to the house, the split is {{cf_block}}% to {{cf_house}}%.
- **Shuffled tests flatter models.** Given only latitude and longitude, a model scores {{coord}} on shuffled homes, better than any model that measured the homes. On a fire it has never seen it scores {{coordf}}.
- **The honest score is {{logf}}** (95% interval {{lo}} to {{hi}}), averaged over fires the model never saw. It ranks homes modestly, and its predicted percentages run far off on unseen fires.
- **Post-fire inspection forms leak the outcome.** Which boxes were left blank, with nothing else, scores {{leak}} on unseen fires. Holding out whole fires misses the problem.

This study covers past fires. Please don't use it to judge a home standing today.

## Run it

```
cd docs && python3 -m http.server 8000
```

Then open http://localhost:8000. GitHub Pages can publish the `docs/` folder directly from the `main` branch.

## Rebuild it

Downloads several tens of GB of public lidar and takes a few hours on a small machine.

```
pip install -r requirements.txt
python3 src/overture.py       # address points for the Colorado area
curl -o data/damage_residential.pdf https://assets.bouldercounty.gov/wp-content/uploads/2022/01/marshall-fire-damage-assessment-list.pdf
python3 src/match.py          # Colorado damage list
python3 src/study.py          # Colorado study homes, survivors included
python3 src/dins.py           # California inspections
python3 src/lidar_index.py    # which surveys predate which fires
src/runall.sh                 # one lidar pipeline for every fire
python3 src/leak.py           # the inspection-form leak
python3 src/analyze.py        # headline numbers
python3 src/robust.py         # stress tests
python3 src/scene.py && python3 src/scene_score.py
python3 web/build.py          # every number on the page is filled from out/*.json
python3 src/verify.py --dates # independent checks
```

## Design decisions worth knowing

- **One pipeline, no per-fire tuning.** Same code, same maximum point density, every survey. The only per-survey setting is a unit conversion for Sonoma County, whose heights are in feet.
- **No pulse from on or after ignition day** is used. `src/verify.py` samples and prints the dates.
- **Today's building outlines aren't used.** Many were redrawn after the fire and describe the rebuilt home, so roofs are measured from the pre-fire lidar.
- **No field an inspector filled in after the fire** enters a model, except in the stress tests that show why.
- **No addresses or owner names** are published. The site does show real outcomes for real homes, taken from public records.

## Weak spots

- Roofs were found for {{survfound}}% of surviving homes and {{lostfound}}% of lost ones, averaged by fire. Tree-covered homes are underrepresented.
- The share for nearby homes includes anything neighbors have in common: wind, embers, firefighting, the same builder.
- The within-fire score was adopted after an earlier pooled score proved misleading. Nothing was pre-registered.
- Colorado's fire is one of {{fires}}, and its own interval includes a coin flip.
- Newer and older homes differ in many ways, so the building code may explain only part of the gap between them.
- Three Colorado address points in the study cover condo units with mixed outcomes. The site marks those buildings as unclear.
- Beckwourth was processed but had too few usable homes to score.

## Sources

USGS 3D Elevation Program lidar. CAL FIRE damage inspections (CC BY). Boulder County residential damage list, January 6, 2022. Address points from Overture Maps, release 2026-12-16.0. Barlow typeface, SIL Open Font License.
