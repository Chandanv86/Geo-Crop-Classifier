# PLAN.md — India Field-Level Crop Intelligence Platform
### (State → District → Village → Field-click → SAM2 Boundary Detection → WorldCereal Presto+CatBoost Inference)

**Document type:** Production engineering + research feasibility report
**Language:** Hinglish (jaisa tune poori chat mein maanga), lekin technical terms English mein hi rahenge kyunki wahi industry-standard hain
**Scope:** Ye ek "book-length" document hai — kisi bhi cheez ko assume nahi kiya gaya ki tujhe already pata hai. Har layer geometry se lekar math tak, phir engineering tak explain hui hai, linearly, bina jump kiye.

---

## PART 0 — Executive Summary (Pehle TL;DR, phir detail)

Tu jo bana raha hai wo teen alag-alag hard problems ka ek stack hai, aur inn teeno ki maturity level bahut alag hai:

| Layer | Kya karna hai | Maturity aaj (2026) | Verdict |
|---|---|---|---|
| 1. Hierarchical UI (State→District→Village→Field click) | Pure frontend/GIS engineering | 100% solved, no research risk | ✅ Fully implementable |
| 2. High-res historical imagery fetch (ESRI) | Data acquisition + licensing | Technically easy, legally grey | ⚠️ Implementable with caveats |
| 3. Field boundary detection (SAM2 + FTW fallback) | Computer vision research problem | Partially solved, actively researched | ⚠️ Implementable but WILL need manual-in-the-loop correction — pure zero-click auto mode is NOT production-reliable in 2026 |
| 4. WorldCereal inference (Presto + CatBoost) | Established, ESA-maintained pipeline | Production-grade, open-source | ✅ Fully implementable, ESA khud production mein chala raha hai |
| 5. India-specific CatBoost fine-tuning | ML engineering + reference data collection | Doable, lekin tere labeled data pe depend karta hai | ⚠️ Implementable, bottleneck reference data hai na ki model |
| 6. Aggregation (pixel → field) | Statistics/engineering | Solved problem, well-known techniques | ✅ Fully implementable |

**Sabse important cheez jo tujhe pehle hi samajhni chahiye (taaki plan realistic bane, hawa mein na ho):**

SAM2 apne aap ("automatic/everything mode") satellite imagery pe field boundaries **reliably** detect NAHI karta — ye maine research paper aur ek hands-on tutorial (Aboutalebi, 2024, Towards Data Science) dono se confirm kiya hai jo tune reference diya tha. Us tutorial mein khud author ne likha: automatic mode ne sirf "kuch blocks" detect kiye, zyada tar miss ho gaye. Manual mode (point-click) mein accuracy kaafi improve hui, lekin phir bhi kuch green patches (actual crop area) boundary se bahar reh gaye — jisse area estimation underestimate hota hai. Isliye tera "click on a field, run SAM2, get boundary" flow **conceptually sahi hai** (ye exactly wahi pattern hai — point-prompt based segmentation), lekin tujhe iske around ek **verification/edit layer** rakhni hi padegi warna production mein galat field boundaries → galat crop classification → galat downstream decisions.

Isi tarah FTW (Fields of The World) dataset — jo tu fallback ke roop mein soch raha hai — technically ek excellent benchmark hai (70,462 samples, 1.6 million field polygons, 24 countries), lekin **India iss list mein nahi hai**. Iska matlab FTW-trained baseline model India pe "zero-shot" chalega — kaam karega, but accuracy country-specific fine-tuned models se kam hogi. Tera intuition sahi tha ki "SAM2 priority, FTW fallback" — hum isi architecture ko formalize karenge, plus ek teesra fallback bhi add karenge (classical CV) jo tune nahi socha tha lekin production mein zaroori hai.

Chal ab har part ko poori depth mein todte hain.

---

## PART 1 — High-Level System Architecture

### 1.1 User Journey (Frontend Flow — Exactly Jaisa Tune Bataya)

```
┌─────────────┐     click      ┌─────────────┐     click      ┌─────────────┐
│  India Map  │ ─────────────▶ │ State View  │ ─────────────▶ │ District    │
│ (all states)│   (state poly) │ (districts) │  (district    │ View        │
└─────────────┘                └─────────────┘   polygon)    └─────────────┘
                                                                     │ click
                                                                     ▼ (village/
                                                              ┌─────────────┐  town polygon)
                                                              │ Village/    │
                                                              │ Subregion   │
                                                              │ View        │
                                                              └─────────────┘
                                                                     │ click
                                                                     ▼ (single point
                                                              ┌─────────────┐  on a field)
                                                              │ Field-level │
                                                              │ Processing  │
                                                              │ Triggered   │
                                                              └─────────────┘
```

Ye ek **drill-down GIS navigation pattern** hai — koi naya invention nahi, but implementation detail matter karti hai. Har level pe alag data aur alag zoom-dependent rendering chahiye.

### 1.2 Har Zoom Level Pe Kya Data Chahiye (Table)

| Level | Boundary source | File format | Approx size (India) | Rendering technique |
|---|---|---|---|---|
| Country (states) | Survey of India / GADM Level-1 / Bhuvan | GeoJSON/TopoJSON | ~5 MB (36 states+UTs, simplified) | Client-side vector layer (Mapbox GL / MapLibre / Leaflet) |
| State (districts) | GADM Level-2 / data.gov.in district shapefiles | GeoJSON per state | ~200KB–2MB per state | Lazy-loaded on state click |
| District (villages/towns/tehsils) | Bhuvan Panchayat/Village boundary, or Census 2011 village shapefiles (India ke paas exhaustive village-level boundary shapefile hai — Census of India + SOI), OR OSM admin_level=10 | GeoJSON per district | ~500KB–5MB per district (India mein ek district mein 500-2000+ villages ho sakte hain) | Server-side vector tiles (recommended) — client GeoJSON district-level tak thík hai, village level pe vector tiles zaroori |
| Village → Field click | No pre-existing polygon — YAHAN SE PROCESSING SHURU HOTI HAI | N/A | N/A | User ek lat/lon point click karta hai |

**Production-grade insight #1:** Village-level tak GeoJSON serve karna client ko directly (jaise state-level) scale nahi karega — India mein ~640,000+ villages hain. Isliye:
- Country/State level: static GeoJSON/TopoJSON, CDN se serve
- District/Village level: **Vector Tiles (MVT — Mapbox Vector Tiles)** generate karo `tippecanoe` tool se, serve karo `pg_tileserv` ya `Martin` (Rust tile server) se PostGIS ke upar
- Ye ek well-known, production-proven pattern hai (jaise Uber, OSM khud use karte hain)

### 1.3 Backend Service Boundaries (Microservice-ish Split)

```
┌────────────────────┐
│  1. Boundary Service │  → Serves state/district/village polygons (vector tiles)
└────────────────────┘
┌────────────────────┐
│  2. Imagery Service  │  → Fetches ESRI Wayback tiles / Sentinel-2 for clicked AOI
└────────────────────┘
┌────────────────────┐
│  3. Segmentation Svc │  → Runs SAM2 (samgeo) on the fetched tile, given click point
└────────────────────┘
┌────────────────────┐
│  4. Field Store      │  → PostGIS table storing user-confirmed field polygons
└────────────────────┘
┌────────────────────┐
│  5. WorldCereal Svc  │  → Runs Presto embedding + CatBoost classification per field
└────────────────────┘
┌────────────────────┐
│  6. Aggregation Svc  │  → Pixel-level probs → field-level single label + confidence
└────────────────────┘
┌────────────────────┐
│  7. Job Orchestrator │  → Celery/Redis (ya Temporal.io — better for this kind of
│                      │     multi-step, long-running, retry-needing pipeline)
└────────────────────┘
```

Kyun ye split zaroori hai (production mindset): SAM2 GPU-heavy hai, WorldCereal/Presto bhi GPU-friendly hai but CPU pe bhi chal sakta hai (chhota model), aur imagery fetch I/O-bound hai. Agar sab ek hi monolith mein daala to GPU service ko I/O-wait ke liye bhi block hona padega — resource wastage. Alag services = alag scaling (imagery service ko 10 replicas, SAM2 service ko 2 GPU replicas, waghera).

---

## PART 2 — Boundary Data (State/District/Village) — Kahan Se Milega

Ye "chhota" lagta hai lekin production mein sabse zyada silent bugs yahin se aate hain (galat/purani boundaries, disputed borders, naming mismatches).

### 2.1 Available Sources (India-specific)

| Source | Level | License | Reliability | Notes |
|---|---|---|---|---|
| **Survey of India (SOI)** | State, District | Official, but access restricted/paid for high-detail | Highest legal accuracy | Disputed border handling (J&K, Arunachal) — SOI is the "correct" legal reference for India |
| **data.gov.in / Datameet (community India shapefiles)** | State, District, sometimes Sub-district | Open (varies) | Good, community-maintained, slightly outdated in places | Datameet's "maps" repo on GitHub is widely used by Indian devs — free |
| **Bhuvan (ISRO NRSC)** | State → District → Tehsil → Village/Panchayat | Government, free for most layers via WMS/WFS | High — ISRO ka apna geoportal, khud satellite agency | Best source for village-level granularity in India |
| **GADM (Database of Global Administrative Areas)** | Country → State → District (Level 0,1,2) | Free for non-commercial/academic; commercial needs license | Good globally, but India's internal boundaries per GADM sometimes don't match India's official position (esp. J&K/Ladakh, Arunachal) — POLITICAL RISK | Avoid for anything customer-facing in India without checking disputed-territory rendering |
| **OpenStreetMap (via Overpass API / Geofabrik extracts)** | All levels including villages (admin_level=8,9,10,11) | ODbL (open, attribution required) | Variable — dense in cities, sparse/inconsistent in rural villages | Good supplementary, not primary, for village polygons |
| **Census of India 2011 village-level shapefiles** | Village (lowest unit) | Government open data | Very good — this is literally the exhaustive administrative village list of India (~640,000 villages) | Best match for "gaon ya kasbe" requirement — use this as primary village layer |

### 2.2 Recommendation (Production Choice)

```
State layer      → Datameet/SOI-aligned simplified state boundaries (avoid GADM for
                    disputed borders — legal/political risk for an India-facing product)
District layer   → data.gov.in district shapefiles, cross-validated against Bhuvan
Village layer    → Census 2011 village boundary shapefiles (primary) +
                    Bhuvan village/panchayat WFS layer (cross-check / gap-fill)
```

**Kyun ye important hai:** Agar tu GADM directly use karega without checking, aur Arunachal Pradesh ya J&K galat render hua, to ye sirf ek "bug" nahi hai — India mein ye legal/regulatory issue ban sakta hai app store listing tak ke liye. Isliye har India-facing geospatial product yahi cross-check karta hai — ye tera "hidden requirement" hai jo tune nahi poocha but production ke liye critical hai.

### 2.3 Preprocessing In Boundary Data

1. **Simplification** — Douglas-Peucker algorithm (`mapshaper` ya `shapely.simplify()`) use karke polygon vertex count kam karo har zoom level ke liye (country view ko village-level detail nahi chahiye — ye "Level of Detail / LOD" concept hai, jaise 3D graphics mein hota hai).
2. **Topology validation** — `geopandas` / `shapely.is_valid` se check karo koi self-intersecting polygon na ho.
3. **CRS standardization** — sab kuch EPSG:4326 (WGS84, lat/lon) mein store karo for web display, lekin area/distance calculation ke liye EPSG:32643/32644 (UTM zones jo India cover karte hain) mein reproject karke calculate karo — kyunki lat/lon degrees mein area calculate karna galat hota hai (jaisa humne pehle discuss kiya tha — equator pe 1° ≈ 111km, poles ke paas kam).
4. **Vector tile generation** — `tippecanoe -o villages.mbtiles -z14 -Z6 villages.geojson` — ye automatic LOD generate karta hai zoom level 6 se 14 tak.

---

## PART 3 — Imagery Acquisition Layer (ESRI Wayback) — Poori Depth Mein

### 3.1 ESRI World Imagery Kya Hai, Bilkul Basic Se

ESRI ek "World Imagery" basemap maintain karta hai jo multiple commercial providers (Maxar/Vantor, Airbus, Earthstar Geographics) ka composite hai. Ye basemap **regularly update hoti hai** — jab naya imagery aata hai, purana replace ho jaata hai aur normal access se gayab ho jaata hai.

**"Wayback"** ESRI ka archive system hai — jo 2014 se lekar ab tak (100+ historical "versions") ki World Imagery basemap ko preserve karta hai. Har version ek specific publish date ka snapshot hai (note: ye **publish date** hai, **acquisition date** nahi — matlab jo tarikh imagery basemap mein publish hui thi, wo zaroori nahi ki wahi tarikh ho jab satellite ne actually photo li thi).

### 3.2 Resolution — Reality Check (Ye Bahut Important Hai)

Jo maine confirm kiya ESRI ki official documentation se:
- World Imagery global baseline: **~15m (TerraColor)** small/mid scales pe
- Most of the world (including most of rural India): **1m resolution**
- Select metropolitan areas: **0.3m** (30cm) resolution
- USA aur parts of Western Europe: **0.5m**
- Community-contributed aerial imagery (kuch specific areas): 0.3m se 0.03m tak

**Iska matlab tere use-case ke liye:** Rural Indian agricultural villages **most likely 1m resolution** pe hi milenge (jab tak koi specific high-res acquisition contribute nahi hui ho). 1m resolution ek chhote (0.1-0.5 hectare) field ke liye bhi kaam chalane layak hai — ek field agar 50m x 50m hai, to wo 50x50 pixels ban jaata hai 1m resolution pe, jo SAM2 jaise segmentation model ke liye reasonable hai, lekin bahut chhote fragmented fields (jo North India mein bhi common hain — 0.1-0.2 hectare) ke liye boundary thoda rough aa sakti hai.

### 3.3 Access Method — Technical

ESRI Wayback tiles publicly accessible hain via a **tile URL template** (XYZ/TMS scheme):

```
https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/
default028mm/MapServer/tile/{release_number}/{z}/{y}/{x}
```

Har "release" ek unique numeric ID hai jo ek specific historical date ko represent karta hai. ESRI ek `wayback.json` / config JSON publish karta hai jisme sab release IDs aur unki corresponding dates hoti hain — is JSON ko periodically fetch karke apne system mein cache rakhna hoga.

**Workflow tere system ke liye:**
1. User field click karta hai → lat/lon milta hai
2. Backend us lat/lon ke around ek bounding box banata hai (jaise ±150m buffer — field ka approximate size assume karke, ya ek fixed AOI jaise 500m x 500m)
3. Backend Wayback release list mein se **latest available high-res release** choose karta hai us location ke liye (ya user ko time-slider dekar historical comparison ka option deta hai — ye ek acha "nice-to-have" feature hai kyunki crop calendar ke hisaab se sahi mahine ki imagery chahiye)
4. Individual XYZ tiles download karta hai us bbox ke liye us specific zoom level pe (zoom 18-19 for ~1m resolution, zoom 20+ agar 0.3m area hai)
5. Tiles ko mosaic/stitch karke ek single GeoTIFF banata hai (`rasterio.merge`)
6. GeoTIFF ko SAM2-compatible format mein convert karta hai (jaisa reference tutorial mein dikhaya — BGR order, 8-bit unsigned, EPSG:4326 reprojected)

### 3.4 LICENSING — Ye Sabse Important Caveat Hai Jo Tujhe Pata Hona Chahiye

**Critical reality:** ESRI World Imagery (Wayback included) **ESRI ki commercial property hai**. Free access ArcGIS Online basemap ke through diya jaata hai for viewing/light use within ESRI's own ecosystem (ArcGIS apps, ArcGIS API/SDK usage under ESRI's terms), lekin:

- **Bulk downloading aur apne khul ke storage mein rakhna** (jo tera pipeline karega — GeoTIFF banake apne server pe save karna, phir dobara reuse karna) ESRI ke Terms of Service ke against ja sakta hai agar tu ek **non-ESRI-licensed commercial product** bana raha hai.
- Agar ye ek **research/personal/prototype project** hai, to short-term/limited access generally tolerated hai (jaisa TDS tutorial mein bhi dikhaya gaya — researchers/hobbyists yahi karte hain), lekin agar tu isko **production SaaS product** banana chahta hai jo customers ko serve karega, tujhe:
  1. **ESRI se proper commercial imagery license lena padega** (ArcGIS Developer/Enterprise license, ya World Imagery ka specific commercial usage tier), YA
  2. **Alternative legally-clean sources use karne padenge** (neeche diye hain)

**Ye "theory" nahi hai — ye ek real blocker hai jo tujhe project ke Day-1 pe decide karna chahiye**, warna tu poori pipeline bana lega aur launch ke time legal issue aayega.

### 3.5 Alternatives to ESRI (Legally Cleaner for India, Production Ke Liye)

| Source | Resolution | Cost | India Coverage | Notes |
|---|---|---|---|---|
| **Bhuvan (ISRO)** — Cartosat-2/3, ResourceSat imagery | Cartosat-3: 0.25-0.3m (but restricted access), Cartosat-2: ~1m, ResourceSat LISS-IV: 5m | Free for most layers, high-res needs approval | Excellent — ISRO ka apna data, India-specific, legally sabse safe | Best long-term option for an India-focused product — no foreign licensing risk |
| **Sentinel-2 (ESA Copernicus)** | 10m (RGB/NIR), 20m (red-edge/SWIR) | Free, open, no restriction | Global, weekly-ish revisit | Yahi WorldCereal khud use karta hai — lower res but zero legal risk, and it's literally the same source your downstream Presto model already needs |
| **PlanetScope (Planet Labs)** | 3-5m daily | Commercial, education/research discounts available | Global | Good middle-ground resolution, proper commercial licensing available |
| **Maxar / Airbus direct licensing** | 0.3-0.5m | Expensive (per km² or subscription) | Global | Same underlying provider as ESRI's high-res tiles, but with a clean direct license |
| **Google Earth Engine (GEE) high-res mosaics** | Varies (some NAIP-like programs, mostly US) | Free for research, commercial needs GEE commercial license | Limited for India high-res | Good research tool, similar licensing consideration as ESRI |

**Meri recommendation (production-grade, India-focused):**

```
Primary imagery for field-boundary detection : Bhuvan (Cartosat) where available
                                                  + ESRI Wayback for prototyping/R&D only
Fallback / always-available                   : Sentinel-2 (10m) — same source used
                                                  by the WorldCereal inference stage anyway,
                                                  so this creates a consistent, legally-clean
                                                  base layer
Production launch                              : Negotiate ESRI Enterprise imagery license
                                                  OR fully shift to Bhuvan Cartosat as primary
```

Isse tu prototype phase mein fast move kar sakta hai (ESRI Wayback se, jaisa research tutorial mein), aur production ke time clean-license path pe switch kar sakta hai bina architecture badle (kyunki tera imagery-fetch layer ek abstraction ke peeche hai — provider swap karna sirf ek adapter change hai).

---

## PART 4 — Field Boundary Detection — SAM2 + Fallbacks (Poori Depth)

### 4.1 SAM2 Kya Hai, Kaise Kaam Karta Hai (Conceptually)

SAM2 (Segment Anything Model 2, Meta AI, 2024) ek **promptable segmentation model** hai. Iska core idea: tu usse ek "prompt" deta hai (ek point, ek bounding box, ya kuch bhi), aur model us prompt ke around ek pixel-accurate mask (segment) return karta hai — bina us specific object class ke liye train hue (isliye naam "Segment Anything" — ye generic hai, "field" ya "car" ya "building" ke liye specifically train nahi hua, lekin visual boundaries (edges, texture changes, color changes) ko detect karne mein generically accha hai).

**Architecture (high-level, without going into full transformer internals since ye already tera pichli chat mein Presto ke through cover ho chuka hai — same transformer family):**
1. **Image Encoder** — ek Hierarchical Vision Transformer (Hiera) jo poori image ko ek dense feature representation mein convert karta hai
2. **Prompt Encoder** — jo point/box prompt ko bhi embedding mein convert karta hai
3. **Mask Decoder** — jo image embedding + prompt embedding combine karke ek segmentation mask predict karta hai

### 4.2 Kyun "Auto Mode" Weak Hai Satellite Imagery Pe (Research-Backed)

SAM/SAM2 **natural images** (COCO, SA-1B dataset — internet photos, everyday objects) pe train hua hai, **satellite/aerial imagery pe nahi**. Iska matlab:
- Natural image mein object boundaries usually high-contrast hoti hain (car vs road, person vs background)
- Agricultural field boundaries **subtle** hote hain — kabhi sirf ek thin bund (soil ridge), kabhi sirf crop-type color difference, kabhi kuch bhi visible nahi (adjacent fields same crop, same growth stage)

Isliye jab TDS tutorial ke author ne **automatic/everything mode** (jo poori image ko generically segment karta hai bina kisi prompt ke) try kiya, sirf **kuch blocks** detect hue, zyada tar miss ho gaye. Jab **manual mode** (ek specific point field ke andar click karke) use kiya, accuracy significantly improve hui — kyunki ab model ko exactly pata hai "yahan se boundary dhundo", jisse false negatives kam ho gaye. Lekin phir bhi kuch actual crop area boundary ke bahar reh gaya (under-segmentation ka opposite — **incomplete segmentation**), jo area-calculation ko underestimate karta hai.

**Tera use-case exactly "manual/point mode" hai** (user field pe click karta hai → wahi point SAM2 ko as prompt jaata hai) — isliye tu already sahi approach choose kar chuka hai research se validate hote hue bhi.

### 4.3 Improving SAM2 Accuracy for Fields — Concrete Techniques

1. **Multi-band input instead of plain RGB** — jaisa TDS article ke conclusion mein suggest kiya gaya: "converting the image from RGB to a single band based on vegetation indices... might improve the algorithm's performance." Matlab: RGB ki jagah tu ek **NDVI-enhanced composite** bana sakta hai (e.g., False Color Infra-red: NIR-Red-Green channels ko RGB slots mein daal ke) — vegetation boundaries NDVI mein zyada sharp dikhti hain kyunki chlorophyll reflectance difference bahut zyada pronounced hai NIR mein compare to visible bands.
2. **Multiple point prompts + negative points** — SAM2 "negative prompts" bhi support karta hai (ye point yahan NAHI hai wale field mein) — user ko sirf ek positive click nahi, balki field ke andar 2-3 points aur boundary ke bahar 1-2 negative points dene ka option dena chahiye for tricky/irregular fields.
3. **Box prompt + point prompt combo** — agar user ek approximate box bhi khींch de (field ke around loosely), SAM2 ka accuracy aur improve hoti hai — box prompt spatial extent ka strong signal deta hai.
4. **Multi-temporal consistency check** — ek hi field ki 2-3 different dates ki imagery pe SAM2 chalao aur overlap check karo — agar mask consistent hai across dates (jab crop nahi hai bhi to bund/boundary same rehti hai), to high confidence; agar inconsistent hai, to flag for manual review.
5. **Post-processing regularization** — `samgeo` package mein ek `regularize()` function hai jo raw segmentation mask ke jagged/noisy edges ko clean geometric shapes (seedha lines, right angles jahan applicable) mein convert karta hai — ye kaafi help karta hai kyunki real fields usually straight-edged polygons hote hain, na ki organic blobs jo raw pixel-level segmentation deta hai.

### 4.4 Fallback Priority Chain (Tera Design, Formalized)

```
┌─────────────────────────────────────────────────────────────────┐
│ USER CLICKS ON A FIELD (lat, lon)                                │
└─────────────────────────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────┐
        │ TRY #1: SAM2 (point-prompt mode)         │
        │  Input: high-res tile (ESRI/Bhuvan) +    │
        │         click point                      │
        │  Success check: mask area within          │
        │  sane bounds (e.g. 0.01 ha – 50 ha),      │
        │  mask touches click point, mask not       │
        │  == entire tile (over-segmentation fail)  │
        └────────────────────────────────────────┘
                    │ pass              │ fail
                    ▼                   ▼
             Use SAM2 mask      ┌────────────────────────────┐
             (send to user      │ TRY #2: FTW pretrained model│
             for confirm/edit)  │  (ftw-baselines U-Net/       │
                                │  Presto-based segmentation   │
                                │  model, zero-shot on India)  │
                                └────────────────────────────┘
                                        │ pass         │ fail
                                        ▼               ▼
                                 Use FTW mask    ┌──────────────────────┐
                                 (lower confidence,│ TRY #3: Classical CV  │
                                 flag for review)  │ fallback: superpixel  │
                                                   │ (SLIC/watershed) +    │
                                                   │ region-growing from   │
                                                   │ click point using     │
                                                   │ NDVI/texture          │
                                                   │ homogeneity           │
                                                   └──────────────────────┘
                                                           │ pass        │ fail
                                                           ▼              ▼
                                                   Use CV mask     Manual draw
                                                   (lowest          fallback —
                                                   confidence,      user manually
                                                   flagged)         traces polygon
                                                                    on the map
                                                                    (always available
                                                                    as last resort)
```

**Kyun ye 4-tier chain zaroori hai (production mindset):** Koi bhi single automatic method 100% reliable nahi hoga — ye tune khud observe kiya (SAM2 "good at some level"). Production system **kabhi bhi silently galat result nahi de sakta** — isliye har tier pe sanity checks hain, aur agar sab automatic tiers fail ho jaayein, system user ko **manual polygon drawing tool** deta hai (jo har GIS app mein hota hai — Leaflet Draw / Mapbox GL Draw jaisi libraries se easily implementable) taaki pipeline kabhi completely stuck na ho.

### 4.5 FTW Ka Reality Check (Jo Tune Poocha)

Tune bilkul sahi observe kiya: **FTW village-level exhaustive coverage nahi deta**. Confirm kiya maine research paper se:
- FTW **24 countries** cover karta hai — Europe, Africa, Asia (kuch), South America
- **70,462 sample chips**, ~1.63 million labeled field polygons, ~166,293 km² total coverage
- Ye ek **benchmark/training dataset** hai, **exhaustive global map nahi** — matlab FTW ka purpose hai models ko train/evaluate karna, na ki har village ka boundary data provide karna
- **India FTW ke 24 countries mein directly list nahi hoti** (jo countries confirm hue: Austria, Belgium, Brazil, Cambodia, aur unke jaisे 20 aur — India inme se ek nahi hai jo maine dekha)

**Iska matlab tere fallback #2 ke liye implication:** FTW se **India ka pre-existing boundary data nahi milega** (isliye "fallback" as "existing polygon lookup" nahi chalega). Lekin FTW se ek **trained segmentation model** (`ftw-baselines` GitHub repo pe available, checkpoint download karke) milta hai jo **zero-shot ya fine-tuned** kisi bhi naye country (India included) pe chalaya ja sakta hai — jaisa paper mein khud dikhaya gaya: "positive qualitative zero-shot results... running on Sentinel-2 scenes over Ethiopia" (Ethiopia bhi FTW training set mein nahi tha specifically for that test, so zero-shot generalization already proven cross-country).

**Isliye updated understanding:** FTW ka use tere pipeline mein "existing polygon database" ke roop mein nahi, balki "ek pretrained U-Net/segmentation-transformer model" ke roop mein hoga jo tu apne India tiles pe chalayega as **Fallback Tier #2** (jab SAM2 fail ho). Agar tere paas thoda bhi labeled India field data hai (jaise 200-500 manually verified fields kisi ek district se), tu FTW checkpoint ko **fine-tune** kar sakta hai — jo paper mein khud recommend kiya gaya hai ("better fine-tuning performance in held-out countries").

### 4.6 Implementation Stack for This Layer

```python
# Core libraries
segment-geospatial   # samgeo — wraps SAM/SAM2 for geospatial rasters, handles
                      # georeferencing, point-prompt-to-lat/lon conversion, output
                      # as GeoTIFF/GeoJSON directly (huge time saver vs raw SAM2 API)
ftw-baselines         # official FTW inference code + pretrained checkpoints
rasterio, geopandas   # raster/vector I/O
shapely               # polygon geometry ops, regularization
scikit-image          # SLIC superpixels, watershed (Fallback Tier #3)
```

---

## PART 5 — Polygon Post-Processing (Sabhi Fallbacks Ke Baad, Ek Common Step)

Chahe SAM2, FTW, classical CV, ya manual draw se polygon aaya ho, sabko ek common cleanup pipeline se guzarna chahiye:

1. **Raster mask → Vector polygon**: `rasterio.features.shapes()` — connected pixel regions ko polygon geometry mein convert karta hai (marching squares jaisa algorithm)
2. **Simplification**: `shapely.simplify(tolerance)` — jagged pixel-edges ko smooth karna
3. **Regularization** (agar samgeo ka `regularize()` use kiya): orthogonal edges enforce karna jahan statistically likely
4. **Area sanity check**: 
   ```
   Area (hectares) = |Polygon area in UTM projection| / 10,000
   ```
   Agar area < 0.01 ha (100 sq. m — bahut chhota, probably noise) ya > 100 ha (bahut bada — probably multiple fields ek mask mein merge ho gaye), flag for manual review.
5. **CRS finalize**: Store polygon as EPSG:4326 in PostGIS (`geometry(Polygon, 4326)` column), lekin ek cached UTM-projected area value bhi column mein store karo (compute-once, reuse many times — production optimization, baar baar reprojection compute karna wasteful hai).
6. **User confirmation UI**: Polygon ko map pe ek editable layer (Mapbox GL Draw / Leaflet.Editable) mein render karo jisse user vertices drag karke correct kar sake before confirming — **ye step skip mat karna**, ye tera quality-control gate hai.

---

## PART 6 — WorldCereal Inference Pipeline (Field Polygon Milne Ke Baad)

Ye part tu already deeply samajh chuka hai pichli conversation se (Presto tokenization, attention math, CatBoost oblivious trees, etc.) — yahan hum sirf usko **iss specific pipeline ke context mein re-anchor** karenge aur **field-polygon-specific adaptations** add karenge, kyunki ab hum "ek random pixel grid" pe nahi, balki "ek user-defined field polygon" pe kaam kar rahe hain.

### 6.1 Field-Polygon-Specific Adaptation

Standard WorldCereal ek tile/grid pe chalta hai (jaisa humne pehle discuss kiya — 10m x 10m pixel grid, poori tile ke liye). Tere use case mein input ek **irregular polygon** hai (SAM2 se aaya field boundary). Do approaches:

**Approach A — Pixel-wise then aggregate (Recommended):**
1. Field polygon ke bounding box ke andar sab Sentinel-1/2 pixels (10m grid) fetch karo jo polygon ke andar/overlap karte hain (`rasterio.mask` with the polygon geometry, `all_touched=False` taaki sirf polygon ke andar wale pixel centers count hon)
2. Har pixel ke liye poora Presto+CatBoost pipeline chalao (jaisa humne PART 4-5 mein discuss kiya tha pichli chat mein — 12-month time series → Presto embedding → CatBoost class probabilities)
3. Sab pixel-level predictions ko **aggregate** karo ek single field-level prediction mein (PART 7 mein detail)

**Approach B — Single "field embedding" (Alternative, Experimental):**
1. Poore field polygon ka **spatial average time series** nikaalo (matlab har band, har month ke liye, polygon ke andar sab pixels ka mean/median value) — ye ek single (T=12, C=~16) time series banata hai poore field ke liye
2. Ye single time series Presto ko dete hain → ek single field-level embedding
3. CatBoost ek hi baar chalta hai field ke liye

**Trade-off:**

| | Approach A (pixel-wise + aggregate) | Approach B (field-averaged) |
|---|---|---|
| Handles mixed/heterogeneous fields (2 crops in one polygon due to bad boundary) | ✅ Yes — detects mixture | ❌ No — averages it away, gives wrong answer |
| Compute cost | Higher (N pixels × inference) | Lower (1 inference per field) |
| Robust to boundary errors | ✅ More robust (outlier pixels visible) | ❌ Sensitive — bad boundary pollutes the single average |
| Confidence/uncertainty estimation | ✅ Natural (pixel agreement %) | ⚠️ Weaker (only CatBoost's own probability) |

**Meri recommendation: Approach A**, kyunki tera boundary-detection step (SAM2) perfect nahi hai (jaisa humne PART 4 mein establish kiya) — isliye pixel-level redundancy tujhe **boundary-error-tolerance** deti hai jo Approach B nahi deta. Ye ek direct consequence hai us fact ka ki tera upstream boundary detection imperfect hai — production mein downstream steps ko upstream ki imperfection ke against robust design karna padta hai.

### 6.2 Data Fetch Scoped to a Field (Not a Full Tile)

Poore Sentinel-2 tile (110km x 110km) download karna ek chhote field ke liye wasteful hai. Production approach: **openEO ka spatial extent parameter** use karo jo sirf polygon ke bounding box (+ small buffer, e.g. 100m, taaki edge pixels bhi mil jaayein) ke liye data fetch karta hai — cloud-side processing ka fayda yahi hai ki tujhe poori tile download nahi karni, sirf jitna chahiye utna hi compute/transfer hota hai.

```python
# Conceptual openEO-style pseudocode
spatial_extent = field_polygon.bounds  # (minx, miny, maxx, maxy) + buffer
temporal_extent = ["2024-01-01", "2024-12-31"]  # crop calendar ke hisaab se adjust
s2_cube = connection.load_collection(
    "SENTINEL2_L2A",
    spatial_extent=spatial_extent,
    temporal_extent=temporal_extent,
    bands=["B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12"]
)
s1_cube = connection.load_collection(
    "SENTINEL1_GRD",
    spatial_extent=spatial_extent,
    temporal_extent=temporal_extent,
    bands=["VV","VH"]
)
```

### 6.3 Full Math Recap (Quick Reference — Detail Pichli Chat Mein Already Cover Hui)

Chunki ye document standalone hona chahiye (book jaisa, kuch bhi assume nahi), ek compressed recap:

**Preprocessing:**
$$\rho_{surface} = \frac{\rho_{TOA} - \rho_{path}}{T_{atm}}$$
(atmospheric correction), phir cloud-masking, phir monthly median compositing:
$$\rho_{month,pixel} = \text{median}(\rho_{pass_1}, \rho_{pass_2}, ..., \rho_{pass_n})$$
phir normalization:
$$x_{norm} = \frac{x - \mu}{\sigma}$$

**Presto (per pixel):**
- Input: $X \in \mathbb{R}^{T \times C}$ (T=12 months, C≈16 channels)
- Tokenize: $\text{Token}_{t,g} = \text{Linear}(X_{t,g}) + PE_t + CE_g$
- Self-attention: $\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$
- Output: pooled embedding $E_{pixel} \in \mathbb{R}^{128}$ (WorldCereal ka Presto specifically **128-dimensional embedding** produce karta hai — ye maine ESA ke official presentation se confirm kiya hai)

**CatBoost (per pixel):**
- Input: $E_{pixel} \in \mathbb{R}^{128}$
- Sequential oblivious trees: $F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)$
- Output: class probabilities $p_{i,c} = \frac{e^{F_c(x_i)}}{\sum_k e^{F_k(x_i)}}$, final class $\hat{y} = \arg\max_c(p_{i,c})$

Ye hi wo pipeline hai — ab hum isko **field-level** context mein use karenge.

---

## PART 7 — Aggregation: Pixel-Level Predictions → Single Field-Level Answer

Ye woh part hai jo tune specifically poocha ("ye sb milakr aggregate kaise kr skte")

### 7.1 Problem Statement

Field polygon ke andar N pixels hain (agar field 0.5 hectare hai, ≈ 50 pixels 10m resolution pe). Har pixel ke liye ek probability distribution hai over C crop classes: $p_i = [p_{i,1}, p_{i,2}, ..., p_{i,C}]$ for $i = 1...N$. Humein ek **single label + confidence** chahiye poore field ke liye.

### 7.2 Aggregation Strategies (Multiple Options, Compared)

**Strategy 1 — Simple Majority Vote:**
$$\hat{y}_{field} = \text{mode}(\hat{y}_1, \hat{y}_2, ..., \hat{y}_N)$$
Har pixel apna independent hard-label deta hai, sabse common label field ka answer banta hai. Simple, but har pixel ko equal weight deta hai chahe uska confidence high ho ya low.

**Strategy 2 — Probability Averaging (Recommended baseline):**
$$\bar{p}_c = \frac{1}{N}\sum_{i=1}^{N} p_{i,c}, \quad \hat{y}_{field} = \arg\max_c(\bar{p}_c)$$
Har pixel ki poori probability distribution average hoti hai (soft voting) — ye majority vote se better hai kyunki low-confidence pixels apne aap kam impact karte hain (unki probability distribution flat/spread-out hoti hai, jabki high-confidence pixel ki distribution peaked hoti hai — average mein peaked distributions dominate karte hain naturally).

**Strategy 3 — Confidence-Weighted Averaging:**
$$\bar{p}_c = \frac{\sum_{i=1}^{N} w_i \cdot p_{i,c}}{\sum_{i=1}^{N} w_i}, \quad w_i = \max_c(p_{i,c})$$
Har pixel ka weight uske apne max-confidence ke barabar hota hai — bahut confident pixels ka vote zyada matter karta hai. Ye Strategy 2 ka ek refinement hai.

**Strategy 4 — Spatial-Trim (Edge-Pixel Exclusion):**
Field ke boundary ke pixels (jo mixed-pixel problem se sabse zyada affected hain — ek boundary pixel mein adjacent field ka bhi signal mix ho sakta hai due to 10m resolution) ko exclude karo aggregation se, sirf **interior pixels** (boundary se kam se kam 1 pixel andar — "erosion" operation morphology se) use karo:
```
interior_mask = binary_erosion(field_mask, iterations=1)
```
Phir Strategy 2/3 in interior pixels pe apply karo. Ye khaas taur pe chhote fields ke liye important hai jahan boundary pixels total pixels ka bada fraction hote hain.

**Strategy 5 — Outlier Rejection (Statistical):**
Agar kisi pixel ka predicted class field ke majority class se drastically different hai AND uska model-confidence bhi low hai, usse "noise/mixed pixel" maan ke discard karo before aggregating — z-score jaisa concept:
$$\text{discard pixel } i \text{ if } p_{i, \hat{y}_{majority}} < \mu - 2\sigma$$

### 7.3 Meri Final Recommendation (Production Pipeline)

```
Step 1: Erode field mask by 1 pixel (remove boundary/mixed pixels) — Strategy 4
Step 2: Compute confidence-weighted probability average on remaining pixels — Strategy 3
Step 3: Final field label = argmax of aggregated probability
Step 4: Field confidence score = the aggregated probability of the winning class
Step 5: Additionally report "pixel agreement %" = fraction of pixels whose individual
        argmax matches the final field label — this is a SEPARATE, human-readable
        uncertainty metric (e.g. "87% pixel agreement" tells the user directly how
        homogeneous/confident the field-level answer is, more intuitive than a
        raw softmax probability)
Step 6: If pixel agreement < some threshold (e.g. 60%), flag the field as
        "mixed/uncertain — possible multi-crop field or boundary error" and surface
        this explicitly in the UI rather than silently reporting one crop.
```

**Kyun Step 6 zaroori hai:** Agar SAM2 ne 2 real adjacent fields ko galti se ek polygon mein merge kar diya (jo ho sakta hai, jaisa humne PART 4 mein establish kiya), to us polygon ke pixels mein do alag crop clusters honge. Simple aggregation silently ek galat "winner" declare kar dega. Pixel-agreement metric ye case catch karta hai aur system ko honest banata hai apni uncertainty ke baare mein — production ML mindset mein ye "silent failure se better hai explicit uncertainty."

---

## PART 8 — CatBoost Training Strategy for India — DagsHub Ke Saath 8-10 Experiments (Poori Depth)

### 8.1 Reference Data Ki Zaroorat (Bottleneck Yahi Hai, Model Nahi)

WorldCereal ka default global CatBoost model **globally-averaged patterns** pe train hai. India-specific crops (jaise specific rice varieties, mustard, sugarcane, cotton, specific intercropping patterns) ke liye accuracy sub-optimal ho sakti hai — isliye tujhe **India-specific reference data** chahiye:

**Reference data sources for India:**
1. **WorldCereal RDM (Reference Data Module)** — `rdm.esa-worldcereal.org` — check karo India ke liye kitna ground-truth already available hai (kuch NGO/government surveys already upload hue ho sakte hain)
2. **India Government schemes data** — PM-KISAN, crop insurance (PMFBY) records mein farmer-reported crop type + GPS location hota hai kai baar (data-sharing agreement chahiye hoga)
3. **State Agriculture Department Crop Cutting Experiment (CCE) data** — India mein official yield-estimation surveys hoti hain jisme exact field location + crop type record hoti hai
4. **Manual field surveys** (agar budget hai) — apne khud ke annotators bhej ke ground-truth collect karna, khaas taur pe pilot districts ke liye
5. **Crowdsourcing via the app itself** — jab user field click karke result dekhta hai, ek "is this correct? [Yes/No/Actual crop: ___]" feedback loop banao — ye **naya training data continuously generate** karega (ye ek production ML system ka standard "human-in-the-loop data flywheel" pattern hai)

### 8.2 DagsHub Setup — Kyun Aur Kaise

DagsHub ek platform hai jo **MLflow (experiment tracking) + DVC (data version control) + Git (code version control)** ko ek jagah integrate karta hai — geospatial ML ke liye especially useful hai kyunki tere paas large raster/tabular datasets hain jo Git handle nahi kar sakta (Git text-diff ke liye bana hai, binary/large files ke liye nahi), aur DVC unhe S3/GCS jaisi storage mein point karta hai while Git sirf metadata track karta hai.

**Setup steps:**
```bash
pip install dagshub dvc mlflow catboost

# Initialize DVC-tracked data
dvc init
dvc remote add origin s3://your-bucket/dvc-store   # or DagsHub's own storage
dvc add data/india_reference_points.geojson
dvc add data/presto_embeddings_train.parquet

# MLflow tracking pointed to DagsHub
import dagshub
dagshub.init(repo_owner='yourname', repo_name='worldcereal-india', mlflow=True)
import mlflow
mlflow.set_experiment("catboost-india-crop-classification")
```

### 8.3 The 8-10 Experiments (Low-Level, Concrete)

| # | Experiment Name | What Changes | Hyperparameters / Config | Hypothesis Being Tested |
|---|---|---|---|---|
| 1 | `baseline-global-model` | No training — just run WorldCereal's default pretrained CatBoost as-is on India test set | N/A (inference only) | Establish the floor — how bad/good is the off-the-shelf global model on India data? |
| 2 | `catboost-india-scratch-v1` | Train CatBoost from scratch on India reference data only, default hyperparams | `iterations=1000, depth=6, learning_rate=0.03, loss_function=MultiClass` | Does a from-scratch India-only model beat the global baseline, or is data too small? |
| 3 | `catboost-india-finetune-v1` | **Fine-tune** (warm-start) the global CatBoost model using India data (`init_model` param in CatBoost) | Same base params, `init_model=global_model.cbm` | Transfer learning hypothesis: does warm-starting from global weights help when India data is scarce? |
| 4 | `hyperparam-sweep-depth` | Vary tree depth: 4, 6, 8, 10 | Grid search on `depth` | Deeper trees = more capacity but overfitting risk on small India dataset — find sweet spot |
| 5 | `hyperparam-sweep-lr-iterations` | Vary `learning_rate` (0.01, 0.03, 0.1) × `iterations` (500, 1000, 3000) with early stopping | `early_stopping_rounds=50`, `eval_metric=MultiClass` | Standard boosting sweep — find best convergence without overfit |
| 6 | `class-imbalance-handling` | India crop distribution is imbalanced (wheat/rice dominate, minor crops rare) — try `class_weights` and/or `auto_class_weights='Balanced'` | Compare against Exp #2/3 baseline (no weighting) | Does class-balancing improve minor-crop (millet, pulses) recall without tanking majority-crop precision? |
| 7 | `feature-ablation-embedding-vs-handcrafted` | Compare pure Presto-128-dim-embedding features vs Presto-embedding + handcrafted features (NDVI peak timing, GDD accumulation, elevation, month-of-max-VH) concatenated | Same CatBoost config, only feature set changes | Does adding domain-knowledge features on top of the foundation-model embedding help, or is Presto already capturing it (as WorldCereal's own ablation study suggested)? |
| 8 | `regional-split-cross-validation` | Instead of random k-fold, split by **geography** (train on North India states, validate on South India states, and vice-versa) | `cv_strategy=spatial_blocked` | Tests true spatial generalization — random splits overestimate accuracy due to spatial autocorrelation (nearby fields look similar — classic geospatial ML pitfall) |
| 9 | `temporal-robustness-test` | Train on 2022-2023 reference data, test on 2024 data (different year) | Same model config as best-performing from Exp 1-8 | Tests robustness to year-to-year weather variation — does the model generalize across seasons or is it overfit to one year's rainfall pattern? |
| 10 | `ordered-boosting-vs-plain` | Compare CatBoost's `boosting_type='Ordered'` (default, better for small data) vs `boosting_type='Plain'` (faster, sometimes better for large data) | `boosting_type` toggle | Validates which mode suits your actual India dataset size — Ordered is theoretically better for small/medium datasets (which India's reference data likely is initially) |

**Each experiment logs to DagsHub/MLflow:**
```python
with mlflow.start_run(run_name="catboost-india-finetune-v1"):
    mlflow.log_params({"depth": 6, "learning_rate": 0.03, "init_model": "global"})
    model = CatBoostClassifier(**params)
    model.fit(X_train, y_train, eval_set=(X_val, y_val))
    preds = model.predict(X_test)
    mlflow.log_metrics({
        "f1_macro": f1_score(y_test, preds, average="macro"),
        "f1_weighted": f1_score(y_test, preds, average="weighted"),
        "accuracy": accuracy_score(y_test, preds),
        "per_class_f1_wheat": ...,  # log per-crop F1 individually — aggregate F1
                                     # hides minor-crop failure
    })
    mlflow.catboost.log_model(model, "model")
    mlflow.log_artifact("confusion_matrix.png")
```

### 8.4 Evaluation Metrics — Kya Track Karna Hai

- **Macro F1** (har class ko equal weight — important kyunki minor crops bhi matter karte hain, na sirf wheat/rice)
- **Per-class F1/Precision/Recall** — ek confusion matrix, kyunki aggregate metric minor-crop failure ko chhupa sakta hai
- **Spatial cross-validation score** (Exp #8 se) — ye "real-world" accuracy ka sabse honest estimate hai
- **Calibration** — kya model ka predicted probability actual correctness ke saath align karta hai? (Reliability diagram / Brier score) — important kyunki tera aggregation layer (PART 7) probability values pe directly depend karta hai

---

## PART 9 — Production Infrastructure (Poora Stack, End-to-End)

```
┌─────────────────────────────────────────────────────────────────────┐
│                            FRONTEND                                   │
│  React + MapLibre GL (open-source, no vendor lock-in unlike Mapbox)  │
│  Mapbox-GL-Draw / Leaflet.Editable for manual polygon correction      │
└─────────────────────────────────────────────────────────────────────┘
                                   │ REST/GraphQL API
┌─────────────────────────────────────────────────────────────────────┐
│                          API GATEWAY (FastAPI)                        │
└─────────────────────────────────────────────────────────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ Boundary Svc │  │ Imagery Svc  │  │ SAM2 Svc      │  │ WorldCereal  │
│ (PostGIS +   │  │ (fetches +   │  │ (GPU pod,     │  │ Svc (Presto  │
│ Martin tile  │  │ mosaics      │  │ K8s auto-scale│  │ + CatBoost,  │
│ server)      │  │ tiles→GeoTIFF│  │ 0→N replicas) │  │ can be CPU   │
│              │  │ cached in S3)│  │               │  │ for CatBoost,│
│              │  │              │  │               │  │ GPU-optional │
│              │  │              │  │               │  │ for Presto)  │
└──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘
          │                │                │                │
          └────────────────┴────────────────┴────────────────┘
                                   │
                         ┌──────────────────┐
                         │ Job Orchestrator   │
                         │ (Celery+Redis, OR  │
                         │  Temporal.io for    │
                         │  better retry/state │
                         │  management across   │
                         │  the multi-step flow)│
                         └──────────────────┘
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                              ▼
          ┌──────────────────┐          ┌──────────────────┐
          │ PostgreSQL+PostGIS │          │ Object Storage    │
          │ (field polygons,   │          │ (S3/MinIO) for     │
          │ predictions,       │          │ imagery tiles,     │
          │ user feedback,     │          │ trained model      │
          │ audit log)         │          │ artifacts, COGs    │
          └──────────────────┘          └──────────────────┘
```

### 9.1 Why Temporal.io Consideration (Not Just Celery)

Tera pipeline ek **long-running, multi-step, failure-prone** workflow hai (imagery fetch fail ho sakta hai network issue se, SAM2 GPU OOM ho sakta hai bade tile pe, WorldCereal openEO job queue mein ghanton reh sakta hai). Plain Celery mein retry logic, state persistence, aur "resume from step 3 if step 4 fails" khud implement karna padta hai. **Temporal.io** (ya AWS Step Functions agar AWS-native rehna hai) exactly isi problem ke liye design hua hai — workflow ka state automatically persist hota hai, failure pe exact step se resume hota hai. Chhote scale pe Celery+Redis bhi thík hai to start with — ye ek "scale hone pe migrate karo" decision hai, Day-1 blocker nahi.

### 9.2 Caching Strategy (Cost Optimization)

- **Imagery tiles**: ek baar fetch hone ke baad, S3/MinIO mein cache karo keyed by `(bbox, date_release)` — same village dobara access hone pe re-fetch na karna pade
- **SAM2 masks**: field polygon ek baar confirm hone ke baad PostGIS mein permanently store, dobara SAM2 chalane ki zaroorat nahi jab tak user explicitly re-detect na maange
- **WorldCereal predictions**: crop classification ek season mein ek baar hi meaningfully change hoti hai — cache per (field_id, season) with a TTL matching the crop calendar, not per-request

---

## PART 10 — Project Folder Structure (For The "Zip")

```
worldcereal-india-platform/
├── frontend/
│   ├── src/
│   │   ├── components/MapView, DistrictSelector, FieldClickHandler, PolygonEditor
│   │   └── api/ (client calls to backend)
│   └── package.json
├── services/
│   ├── boundary_service/
│   │   ├── app.py (FastAPI)
│   │   ├── data/ (state/district/village source shapefiles — via DVC pointer, not raw in git)
│   │   └── tiles/ (generated .mbtiles, served via Martin)
│   ├── imagery_service/
│   │   ├── esri_wayback_client.py
│   │   ├── bhuvan_client.py
│   │   ├── sentinel2_fallback_client.py
│   │   └── mosaic.py
│   ├── segmentation_service/
│   │   ├── sam2_runner.py         # uses segment-geospatial
│   │   ├── ftw_runner.py          # fallback tier 2
│   │   ├── classical_cv_runner.py # fallback tier 3 (SLIC/watershed)
│   │   └── polygon_postprocess.py # regularize, simplify, sanity-check
│   ├── worldcereal_service/
│   │   ├── data_fetch.py          # openEO calls scoped to field bbox
│   │   ├── preprocessing.py       # cloud mask, composite, normalize
│   │   ├── presto_inference.py
│   │   ├── catboost_inference.py
│   │   └── aggregation.py         # PART 7 logic
│   └── orchestrator/
│       └── workflows.py           # Temporal/Celery workflow definitions
├── ml_training/
│   ├── reference_data/            # DVC-tracked
│   ├── experiments/               # one script per experiment (Exp 1-10, PART 8)
│   ├── dagshub_config.py
│   └── evaluation/
├── infra/
│   ├── docker-compose.yml (local dev)
│   ├── k8s/ (production manifests)
│   └── terraform/ (cloud infra as code)
├── docs/
│   └── PLAN.md   ← this document
└── README.md
```

---

## PART 11 — Phased Roadmap (Realistic Timeline Thinking, No Specific Dates — Sequence Matters More)

1. **Phase 0 — Foundations**: Boundary data pipeline (state→district→village), basic map UI, tile serving. (Lowest risk, do first — gives visible progress fast)
2. **Phase 1 — Imagery + Manual Boundary MVP**: Imagery fetch (start with Sentinel-2, legally clean, zero blocker) + **manual polygon drawing only** (no AI yet) → this alone is already a usable product for pilot testing WorldCereal inference end-to-end
3. **Phase 2 — SAM2 Integration**: Add SAM2 point-prompt segmentation as an "auto-suggest" that pre-fills the polygon which user still confirms/edits (never fully автономous initially — build trust incrementally)
4. **Phase 3 — WorldCereal Inference Wiring**: Connect confirmed field polygons to the Presto+CatBoost pipeline, using WorldCereal's **default global model** first (fastest path to end-to-end working system)
5. **Phase 4 — India Reference Data Collection**: Start the human-in-the-loop feedback loop (Part 8.1, point 5) from Day 1 of Phase 3 — every prediction shown to a user is a chance to collect a correction
6. **Phase 5 — India Fine-Tuning (The 8-10 Experiments)**: Once enough reference data exists (even a few hundred verified points is a start), run the DagsHub experiment suite (Part 8.3)
7. **Phase 6 — FTW Fallback + Classical CV Fallback**: Add tier-2 and tier-3 fallbacks once tier-1 (SAM2) failure patterns are well understood from real usage logs
8. **Phase 7 — Licensing Resolution**: Before any public/commercial launch, resolve the ESRI licensing question (Part 3.4) — either commercial license or full migration to Bhuvan/Sentinel-2

---

## PART 12 — Risks, Limitations, Honest Caveats (Book Ka Aakhri, Sabse Important Part)

1. **SAM2 boundary accuracy is fundamentally imperfect** on satellite imagery — this is not a bug you'll "fix" with better prompting alone; it needs human-in-the-loop correction as a permanent feature, not a temporary crutch.
2. **ESRI imagery licensing is a real legal constraint**, not a technicality — resolve this before scaling beyond prototype.
3. **FTW has zero India-specific training data** — treat any FTW-based fallback as zero-shot generalization, expect lower accuracy than a properly fine-tuned India model, and budget for India reference data collection as the actual long-term investment (not the SAM2/model engineering — that part is "solved" open-source software; **your data is your moat**).
4. **10m Sentinel-2 resolution is coarse relative to small Indian field sizes** — mixed pixels at field boundaries are a real source of error, which is exactly why Part 7's aggregation strategy (erosion + confidence weighting) exists — but it's a mitigation, not an elimination, of the problem.
5. **Weather/cloud cover during monsoon (Kharif season)** — Sentinel-2 optical data will have real gaps in India during Jun-Sep; Sentinel-1 SAR becomes load-bearing during this period, not optional, exactly as WorldCereal's own design assumes.
6. **Disputed-boundary rendering (J&K, Arunachal Pradesh)** is a compliance issue for any India-facing map product — use India-government-aligned boundary sources, not raw GADM, for anything customer-facing.

---

*End of document. Ye plan har layer ko "kya real hai, kya theoretical hai, kya alternative hai" ke saath cover karta hai — agla step in phases ko actual code mein convert karna hai, Phase 0 se shuru karke.*
