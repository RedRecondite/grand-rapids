# Detail areas

A detail area is a neighbourhood modelled from what is really there instead of generated. The first one is `alpine_estates`: Bristol Avenue x 3 Mile Road NW in Walker, with Bryanwood Drive and
Alpine Estates Park. File format: "Detail areas" in MAP_FORMAT.md. The build picks up every `tools/map/detail/*.json.gz`.

    python3 tools/map/fetch_detail.py              photos and LiDAR to raw/detail/NAME (180 MB)
    python3 tools/map/detail.py alpine_estates     writes tools/map/detail/alpine_estates.json.gz; 4 to 7 minutes, 4 processes, 4.5 GB; needs laspy[lazrs]

## Sources
- USDA NAIP aerial photo, four bands (red, green, blue, near infrared), leaf-on. Public domain.
- USGS LiDAR of Kent County, flown in 2016 without leaves, about 3 points per m2. Public domain.
- OpenStreetMap for outlines, sidewalks, driveway lines, car parks and power lines (ODbL, credited like the rest of the map).

Nothing else. No Google, Bing or other proprietary pictures, neither as data nor to look things up.

## Method
Everything is in game metres. The LiDAR is moved by `shift`, because its datum differs from that of the photo by about 1.3 m. Tall things lean in the photo, away from the flight line; how much is measured
from the roof edges, and every lookup for something above the ground follows that lean.

1. **Roofs.** Points whose neighbours lie in one plane are roof. Around each mapped outline, and each unmapped group of roof points, `Fit` looks for the few overlapping rectangles with gable, hip, flat or
   shed roofs that explain the heights best. Each needs to earn its place, so noise does not become a wing.
2. **Colours.** Roofs: sunlit pixels on the measured roof surface. Walls: the photo sees walls that face east, otherwise a plausible siding colour that depends on the position only.
3. **Trees.** Peaks and watersheds of the LiDAR heights give position, height and crown. A classifier that learns from those crowns tells what the photo still shows, so felled trees go and young ones come.
   Conifers: few laser hits reach the ground through them in winter, and they are bluer.
4. **Pavement.** A second classifier learns from the mapped roads. Driveways, lots and patios are what it finds beside them; under crowns the gap is closed from both sides.
5. **Ground colour.** The lawn of the photo with everything on it taken out, scaled so that ordinary lawn becomes the game's grass.
6. **Hand table.** `AREAS` in `detail.py` holds what no rule finds, measured in the same two sources: the church, the school, one house, the ball field, the shelter, the playground, power poles, fences, islands in
   the car park.

Guessed, not measured: roofs of buildings newer than 2016, walls that face away, mailboxes, whether a round pool stands above the ground, the shape of play equipment (its place and height are measured), wire sag.

## Another area
1. Add its rectangle to `AREAS` in `fetch_detail.py` and run it. About 1.5 km a side is what the memory allows.
2. Add an entry to `AREAS` in `detail.py` with `rect`, `shift`, `sun`, `zones=[]` and `things`, a function that adds hand-measured bodies (`lambda t: None` to begin with). Within the county `shift` is the same.
   `sun` is where the shadow of a point one metre up falls: measure it at a pole in the photo.
3. Run it and read the log: about 88 % of the tree cells and 95 % of the pavement cells should come out right. Much less means that photo and LiDAR do not line up.
   Then lay the result beside the photo. Fill the optional tables where it is wrong: `drop` (mapped as a building but none), `built` (roofs by hand), `kinds`, `paint` (pavement yes or no),
   `zones` (which layer), `walks`, `pools`, `brush` (trees cut since the LiDAR).
