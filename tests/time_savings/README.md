# Time-savings test

How much time do the new paths save compared with routing on OpenStreetMap (OSM) alone?
Run on 14 December 2026.

## Method

The test runs the map's own routing code in headless Chrome. Every trip is routed twice, with OSM only and with one set
of new paths switched on, and the difference is the time saved. Walking speed is 5 km/h (1.39 m/s).

- **Paths tested:** new paths that join the OSM network in at least two places and are at least 8 m from end to end.
- **Walking:** one trip from end to end of each stretch of new path. Counts as faster from 5 s saved.
- **Walk + transit:** from both ends of each path to Stephansplatz, Hauptbahnhof and Kagran, leaving at 9:00 and 9:11 on
  a weekday. Compares the earliest arrivals. Counts as faster from 30 s saved. Trips where walking all the way was
  fastest are left out. Official paths: a random sample of 350.

## Results

| | Paths | Trips | Faster | Share | Average saving, faster trips | Median saving, faster trips | Average saving, all trips | Best |
|---|---|---|---|---|---|---|---|---|
| Walk, official paths | 1,305 | 1,987 | 597 | 30% | 73 s | 46 s | 21.9 s | 581 s |
| Walk, model paths | 170 | 170 | 42 | 24.7% | 87 s | 64 s | 21.5 s | 295 s |
| Walk + transit, official paths | 350 | 4,146 | 56 | 1.4% | 283 s | 240 s | 3.8 s | 861 s |
| Walk + transit, model paths | 170 | 2,030 | 30 | 1.5% | 322 s | 212 s | 4.8 s | 882 s |

## Limits

- These are best cases: every trip starts right at a new path. In a separate check of 150 random walks across the city
  with both sets of paths on, 5 got faster.
- Official paths cover all of Vienna. Model paths are only in the four test districts (Favoriten, Innere Stadt,
  Mariahilf, Simmering), so the two sets aren't a like-for-like comparison.
- The transit averages rest on few trips (56 and 30), and several of those share a path.
- "Model paths" are picks from Models 1 to 3 that matched an official path, taking the newest model that found each one.
- Times are from the scheduled timetable (typical weekday, 15 October 2026), not live.
- Nobody has checked on the ground that the paths are open to the public.

## Data used

- Map: CapstonePath `map` branch, commit `64c493f`; its `data/web/` files `walk.ef2077abb0f3`, `transit.066d05c1dd06`
  and `newpaths.099286e1e9a3`. These files aren't in CapstonePath's git, but the copies in UrbanBlogs
  (`posts/vienna/data/web/`) are. Rebuilding the map data can change the results.
- New paths: CapstonePath `model` branch, commit `cdf4e3b`. Official paths: GIP Österreich (gip.gv.at), release 26.04,
  CC BY 4.0.
- OSM extract of 18 November 2026.

## Run it again

Needs Node.js 22 or later, Google Chrome, and the map data in `data/web/` (see "Data used"). From the CapstonePath folder:

    node tests/time_savings/time_savings.mjs .         # everything, about 10 minutes
    node tests/time_savings/time_savings.mjs . walk    # walking only

`raw_results.txt` is the output of the 14 December 2026 run, plus the seconds saved on every trip.
