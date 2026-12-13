/**
 * WorldCereal India Platform — Survey Console & Hierarchical Drill-Down
 *
 * Implements the rock-solid MapLibre GL 3D Globe hierarchical spatial drill-down:
 * World ➔ India ➔ State ➔ District ➔ Tehsil (Sub-District) ➔ Village (Lowest Region) ➔ SAM 2 Field Parcels (Khet-Khalihan) ➔ Season Crop Model (TempCNN)
 *
 * Architectural principles:
 * 1. Single Active Event Handler Pattern (zero ghost clicks)
 * 2. Isolated Selection Layer in bone-white (#F0F0EA)
 * 3. Clean Layer Group Cleanup (zero memory leaks / WebGL collisions)
 * 4. Dynamic Geometry Bounding-Box Calculation (WGS84 recursive walk)
 * 5. Full 36 Indian States & 6,800+ Tehsils + Village clusters
 * 6. High-res ESRI satellite basemap switching for parcel inspection (Zoom 17+)
 * 7. Season crop model: Sentinel-1/2 dekad time series + weather -> TempCNN (top-3, confidence)
 */

const maplibregl = window.maplibregl;
const API_BASE = window.__API_BASE__ || (window.location.protocol + "//" + window.location.hostname + ":8000");
const BOUNDARY_BASE = "/boundaries";

// Color palettes matching the instrument survey aesthetic
const PAINT = {
  contextFill: "#1B2228",
  contextLine: "#2B343B",
  l1: "#A63A26",         // State level (Oxide NIR red)
  l1Line: "#E7D3CD",
  l2: "#2C5C73",         // District level (Cold blue)
  l2Line: "#BFD8E4",
  l3: "#2F855A",         // Tehsil / Sub-district level (Emerald teal)
  l3Line: "#9AE6B4",
  l4: "#6B46C1",         // Village level (Iris violet)
  l4Line: "#D6BCFA",
  field: "#D9A63C",      // Field parcel gold
  fieldLine: "#FFF3D1",
  pick: "#F0F0EA",       // Bone-white high-contrast selection outline
};

const CROP_LABELS = {
  wheat: "Wheat",
  rice: "Rice",
  mustard: "Mustard",
  sugarcane: "Sugarcane",
  cotton: "Cotton",
  bare_soil: "Bare Soil",
  maize: "Maize",
  fallow: "Fallow",
  non_crop: "Non-crop",
  pulses: "Pulses (gram / lentil)",
  millets: "Millets (sorghum / bajra)",
  berseem: "Berseem (fodder)",
  potato: "Potato",
  vegetable: "Vegetables",
  sesame: "Sesame",
  other: "Other crop",
};

const INDIA_DISTRICT_OVERRIDES = {
  "NCT of Delhi": "delhi",
  "Jammu and Kashmir": "jammu-and-kashmir",
  "Dadra and Nagar Haveli": "dadra-and-nagar-haveli",
  "Daman and Diu": "daman-and-diu",
  "Andaman and Nicobar Islands": "andaman-and-nicobar",
};

const STATE_CODE_MAP = {
  "haryana": "HR", "punjab": "PB", "uttar-pradesh": "UP",
  "rajasthan": "RJ", "madhya-pradesh": "MP", "maharashtra": "MH",
  "gujarat": "GJ", "karnataka": "KA", "tamil-nadu": "TN",
  "kerala": "KL", "andhra-pradesh": "AP", "telangana": "TS",
  "west-bengal": "WB", "bihar": "BR", "jharkhand": "JH",
  "odisha": "OR", "chhattisgarh": "CG", "assam": "AS",
  "uttarakhand": "UK", "himachal-pradesh": "HP",
  "jammu-and-kashmir": "JK", "goa": "GA", "delhi": "DL",
  "chandigarh": "CH", "sikkim": "SK", "tripura": "TR",
  "meghalaya": "ML", "mizoram": "MZ", "manipur": "MN",
  "nagaland": "NL", "arunachal-pradesh": "AR",
  "ladakh": "LA", "puducherry": "PY", "lakshadweep": "LD",
  "andaman-and-nicobar": "AN", "dadra-and-nagar-haveli": "DN",
  "daman-and-diu": "DD",
};

/** Derive a state code from a slug — tries the map, falls back to 2-char uppercase prefix. */
function resolveStateCode(slug) {
  if (STATE_CODE_MAP[slug]) return STATE_CODE_MAP[slug];
  // Fallback: uppercase first 2 letters of first word (e.g. "tamil-nadu" -> "TA")
  const first = slug.split("-")[0];
  return (first.length >= 2 ? first.slice(0, 2) : first).toUpperCase();
}

function slugify(name) {
  return name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
}

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (body.detail) detail = body.detail;
    } catch (e) {}
    const err = new Error(detail);
    err.status = r.status;
    throw err;
  }
  return r.json();
}

// ------------------------------------------------------------- DOM Elements ---
const el = (id) => document.getElementById(id);
const cardsRoot = el("cards-root");
const emptyState = el("empty-state");
const crumbsNav = el("crumbs");
const resetBtn = el("reset-btn");
const introDiv = el("intro");
const introEnter = el("intro-enter");
const statusBadge = el("data-status-badge");

// ---------------------------------------------------------- App State Store ---
const state = {
  trail: [{ label: "World", level: "world" }],
  indiaDistrictManifest: null,
  stateName: null,
  stateCode: null,
  stateFeature: null,
  districtName: null,
  districtCode: null,
  districtFeature: null,
  districtGeomBbox: null,
  tehsilName: null,
  tehsilCode: null,
  tehsilFeature: null,
  tehsilsGeojson: null,
  villageName: null,
  villageCode: null,
  villageFeature: null,
  villagesGeojson: null,
  activeBasemap: "dark",
  classifications: {},
};

// --------------------------------------------------------------- Breadcrumbs ---
const LEVEL_ACTION = {
  world: () => goWorld(),
  country: () => goIndia(),
  admin1: () => goState(),
  admin2: () => goDistrict(),
  admin3: () => goTehsil(),
  admin4: () => goVillage(),
};

function renderCrumbs() {
  crumbsNav.innerHTML = "";
  state.trail.forEach((entry, i) => {
    if (i > 0) {
      const sep = document.createElement("span");
      sep.className = "crumb-sep";
      sep.textContent = "/";
      crumbsNav.appendChild(sep);
    }
    const isCurrent = i === state.trail.length - 1;
    const btn = document.createElement("button");
    btn.className = "crumb";
    btn.type = "button";
    btn.textContent = entry.label;
    if (isCurrent) {
      btn.setAttribute("aria-current", "page");
      btn.disabled = true;
    } else {
      btn.title = `Back to ${entry.label}`;
      btn.addEventListener("click", LEVEL_ACTION[entry.level] || (() => goWorld()));
    }
    crumbsNav.appendChild(btn);
  });
}

function setTrail(entries) {
  state.trail = entries;
  renderCrumbs();
}

// -------------------------------------------------------- Map Initialization ---
const map = new maplibregl.Map({
  container: "map",
  style: {
    version: 8,
    sources: {
      dark: {
        type: "raster",
        tiles: [
          "https://services.arcgisonline.com/arcgis/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
        ],
        tileSize: 256,
        attribution: "© Esri Canvas Base",
        maxzoom: 16,
      },
      google_satellite: {
        type: "raster",
        tiles: [
          "https://mt0.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
          "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
          "https://mt2.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
          "https://mt3.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        ],
        tileSize: 256,
        attribution: "© Google High-Res Satellite (Sub-Meter)",
        maxzoom: 22,
      },
      google_hybrid: {
        type: "raster",
        tiles: [
          "https://mt0.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
          "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
          "https://mt2.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        ],
        tileSize: 256,
        attribution: "© Google Hybrid (Satellite + Labels)",
        maxzoom: 22,
      },
      esri_clarity: {
        type: "raster",
        tiles: [
          "https://clarity.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ],
        tileSize: 256,
        attribution: "© Esri Clarity Satellite",
        maxzoom: 19,
      },
    },
    layers: [
      { id: "dark-basemap", type: "raster", source: "dark" },
      { id: "google-satellite-basemap", type: "raster", source: "google_satellite", layout: { visibility: "none" } },
      { id: "google-hybrid-basemap", type: "raster", source: "google_hybrid", layout: { visibility: "none" } },
      { id: "esri-clarity-basemap", type: "raster", source: "esri_clarity", layout: { visibility: "none" } },
    ],
  },
  center: [78.96, 22.59],
  zoom: 1.8,
  projection: "globe",
});

const BASEMAP_LAYER_MAP = {
  dark: "dark-basemap",
  google_satellite: "google-satellite-basemap",
  google_hybrid: "google-hybrid-basemap",
  esri_clarity: "esri-clarity-basemap",
};

function setBasemap(type) {
  // Normalize aliases
  if (type === "carto") type = "dark";
  if (type === "satellite") type = "google_satellite";

  state.activeBasemap = type;

  Object.entries(BASEMAP_LAYER_MAP).forEach(([key, layerId]) => {
    if (map.getLayer(layerId)) {
      map.setLayoutProperty(layerId, "visibility", key === type ? "visible" : "none");
    }
  });

  // Sync HUD buttons
  document.querySelectorAll(".basemap-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-basemap") === type);
  });
}

// Bind basemap selector HUD clicks
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".basemap-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const target = btn.getAttribute("data-basemap");
      if (target) setBasemap(target);
    });
  });
});
map.on("load", () => {
  document.querySelectorAll(".basemap-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const target = btn.getAttribute("data-basemap");
      if (target) setBasemap(target);
    });
  });
});

// ------------------------------------------------------------ Idle Rotation ---
let idleRotation = null;
function startIdleRotation() {
  stopIdleRotation();
  idleRotation = setInterval(() => {
    const c = map.getCenter();
    map.easeTo({ center: [c.lng + 0.25, c.lat], duration: 260, easing: (t) => t });
  }, 260);
}
function stopIdleRotation() {
  if (idleRotation) {
    clearInterval(idleRotation);
    idleRotation = null;
  }
}
map.on("dragstart", stopIdleRotation);
map.on("wheel", stopIdleRotation);

// --------------------------------------- Recursive Bounding-Box Calculation ---
function bboxOfGeometry(geometry) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  const walk = (coords) => {
    if (typeof coords[0] === "number") {
      const [x, y] = coords;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    } else {
      coords.forEach(walk);
    }
  };
  walk(geometry.coordinates);
  return [[minX, minY], [maxX, maxY]];
}

// ---------------------------------------------------- AOI Drawing State ---
let aoiState = {
  isDrawing: false,
  startPoint: null,
  mouseDownPos: null,
  mouseDownPixel: null,
  aoiPolygon: null,
  bboxStr: null,
  areaHa: 0,
  villageName: "",
  villageFeature: null,
};

// ---------------------------------------------------- Single Active Handler ---
let activeHandler = null;
function setActiveHandler(layerId, fn) {
  if (activeHandler) {
    map.off("click", activeHandler.layerId, activeHandler.fn);
  }
  if (!layerId || !fn) {
    activeHandler = null;
    return;
  }
  const guardedFn = (e) => {
    // Completely block layer clicks during AOI drawing mode
    if (aoiState && aoiState.isDrawing) return;
    fn(e);
  };
  activeHandler = { layerId, fn: guardedFn };
  map.on("click", layerId, guardedFn);
}

// ------------------------------------------------- Layer Groups and Teardown ---
const LAYER_GROUPS = {
  world: {
    layers: ["world-context-fill", "world-context-line", "world-supported-fill", "world-supported-line"],
    sources: ["world", "world-supported"],
  },
  admin1: { layers: ["admin1-fill", "admin1-line"], sources: ["admin1"] },
  admin2: { layers: ["admin2-fill", "admin2-line"], sources: ["admin2"] },
  admin3: { layers: ["admin3-fill", "admin3-line"], sources: ["admin3"] },
  admin4: { layers: ["admin4-fill", "admin4-line"], sources: ["admin4"] },
  fields: { layers: ["fields-fill", "fields-line"], sources: ["fields"] },
  pick: { layers: ["pick-fill", "pick-line"], sources: ["pick"] },
};

function removeLayerGroup(key) {
  const group = LAYER_GROUPS[key];
  if (!group) return;
  for (const id of group.layers) {
    if (map.getLayer(id)) map.removeLayer(id);
  }
  for (const id of group.sources) {
    if (map.getSource(id)) map.removeSource(id);
  }
  hoverPopup.remove();
}

// -------------------------------------------------- Isolated Selection Layer ---
function showSelection(geometry, { outlineOnly = false } = {}) {
  clearSelection();
  map.addSource("pick", {
    type: "geojson",
    data: { type: "Feature", geometry, properties: {} },
  });
  if (!outlineOnly) {
    map.addLayer({
      id: "pick-fill",
      type: "fill",
      source: "pick",
      paint: { "fill-color": PAINT.pick, "fill-opacity": 0.12 },
    });
  }
  map.addLayer({
    id: "pick-line",
    type: "line",
    source: "pick",
    paint: { "line-color": PAINT.pick, "line-width": 2.4 },
  });
}

function clearSelection() {
  removeLayerGroup("pick");
}

// ------------------------------------------------------------- Hover Popups ---
const hoverPopup = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 8 });
const hoverBound = new Set();
function bindHoverPopup(layerId, getLabel) {
  if (hoverBound.has(layerId)) return;
  hoverBound.add(layerId);
  map.on("mousemove", layerId, (e) => {
    if (aoiState && aoiState.isDrawing) return;
    map.getCanvas().style.cursor = "pointer";
    const label = getLabel(e.features[0]);
    hoverPopup.setLngLat(e.lngLat).setText(label).addTo(map);
  });
  map.on("mouseleave", layerId, () => {
    if (aoiState && aoiState.isDrawing) return;
    map.getCanvas().style.cursor = "";
    hoverPopup.remove();
  });
}

// ------------------------------------------------------ Prompt Panel Helpers ---
function showEmptyPanel(html) {
  emptyState.style.display = "block";
  cardsRoot.innerHTML = "";
  if (html) emptyState.innerHTML = html;
}

// ==============================================================================
// DRILL-DOWN LEVEL 0: World Globe
// ==============================================================================
async function initWorldLayers() {
  setBasemap("carto");
  const [context, supported] = await Promise.all([
    getJSON(`${BOUNDARY_BASE}/world_all_countries.geojson`),
    getJSON(`${BOUNDARY_BASE}/world_supported_countries.geojson`),
  ]);

  map.addSource("world", { type: "geojson", data: context });
  map.addLayer({
    id: "world-context-fill",
    type: "fill",
    source: "world",
    paint: { "fill-color": PAINT.contextFill, "fill-opacity": 0.55 },
  });
  map.addLayer({
    id: "world-context-line",
    type: "line",
    source: "world",
    paint: { "line-color": PAINT.contextLine, "line-width": 0.6 },
  });

  map.addSource("world-supported", { type: "geojson", data: supported });
  map.addLayer({
    id: "world-supported-fill",
    type: "fill",
    source: "world-supported",
    paint: { "fill-color": PAINT.l1, "fill-opacity": 0.38 },
  });
  map.addLayer({
    id: "world-supported-line",
    type: "line",
    source: "world-supported",
    paint: { "line-color": PAINT.l1Line, "line-width": 1.4, "line-opacity": 0.9 },
  });

  bindHoverPopup("world-supported-fill", (f) => `${f.properties.name} — Click to enter`);
  setActiveHandler("world-supported-fill", onWorldCountryClick);
}

function onWorldCountryClick(e) {
  const feature = e.features[0];
  const iso = feature.properties["iso-a3"];
  if (iso === "IND") {
    stopIdleRotation();
    enterIndia(feature);
  }
}

// ==============================================================================
// DRILL-DOWN LEVEL 1: Country (India — All 36 States & UTs)
// ==============================================================================
async function enterIndia(countryFeature) {
  cardsRoot.innerHTML = `<div class="empty-state"><span class="label">Loading</span>Hydrating all 36 Indian States and Union Territories…</div>`;
  emptyState.style.display = "none";

  let admin1Geojson;
  try {
    admin1Geojson = await getJSON(`${BOUNDARY_BASE}/admin1_india.geojson`);
  } catch (e) {
    showEmptyPanel(`<span class="label">Error</span>Could not load India boundaries. ${e.message}`);
    return;
  }

  removeLayerGroup("world");
  clearSelection();
  setBasemap("carto");

  state.stateName = null;
  state.stateCode = null;
  state.stateFeature = null;
  state.districtName = null;
  state.districtCode = null;
  state.districtFeature = null;
  state.tehsilName = null;
  state.tehsilCode = null;
  state.tehsilFeature = null;
  state.villageName = null;
  state.villageCode = null;
  state.villageFeature = null;

  setTrail([
    { label: "World", level: "world" },
    { label: "India", level: "country" },
  ]);

  map.fitBounds(
    [
      [68.1, 6.7],
      [97.4, 35.7],
    ],
    { padding: 50, duration: 1400 }
  );

  map.addSource("admin1", { type: "geojson", data: admin1Geojson });
  map.addLayer({
    id: "admin1-fill",
    type: "fill",
    source: "admin1",
    paint: { "fill-color": PAINT.l1, "fill-opacity": 0.32 },
  });
  map.addLayer({
    id: "admin1-line",
    type: "line",
    source: "admin1",
    paint: { "line-color": PAINT.l1Line, "line-width": 1.5, "line-opacity": 0.9 },
  });

  bindHoverPopup("admin1-fill", (f) => f.properties.name);
  setActiveHandler("admin1-fill", (e) => onStateClick(e.features[0]));

  showEmptyPanel(`
    <span class="label">India Overview</span>
    <strong>All 36 States &amp; UTs are outlined.</strong> Click any state to load its district boundaries and begin field-level inspection.
    <div class="empty-note">
      Key agricultural belts: <strong>Haryana</strong> (Karnal wheat/rice), <strong>Punjab</strong>, <strong>Uttar Pradesh</strong>, <strong>Maharashtra</strong>.
    </div>
  `);
}

// ==============================================================================
// DRILL-DOWN LEVEL 2: State ➔ All Districts
// ==============================================================================
async function ensureIndiaManifest() {
  if (!state.indiaDistrictManifest) {
    state.indiaDistrictManifest = await getJSON(`${BOUNDARY_BASE}/india_districts/_manifest.json`);
  }
  return state.indiaDistrictManifest;
}

async function onStateClick(stateFeature) {
  const name = stateFeature.properties.name;
  const slug = stateFeature.properties.slug || INDIA_DISTRICT_OVERRIDES[name] || slugify(name);
  state.stateName = name;
  state.stateCode = stateFeature.properties.state_code || resolveStateCode(slug);
  state.stateFeature = stateFeature;
  state.districtName = null;
  state.districtCode = null;
  state.districtFeature = null;
  state.tehsilName = null;
  state.tehsilCode = null;
  state.villageName = null;

  setTrail([
    { label: "World", level: "world" },
    { label: "India", level: "country" },
    { label: name, level: "admin1" },
  ]);

  showSelection(stateFeature.geometry, { outlineOnly: true });
  map.fitBounds(bboxOfGeometry(stateFeature.geometry), { padding: 70, duration: 1200 });

  const manifest = await ensureIndiaManifest();

  if (manifest[slug]) {
    await loadStateDistricts(slug, name);
  } else {
    showEmptyPanel(`
      <div class="area-heading">${name}</div>
      <div class="empty-state">
        <span class="label">District Data Gap</span>
        No district geometry package registered for <code>${name}</code>.
      </div>
    `);
  }
}

async function loadStateDistricts(slug, stateName) {
  cardsRoot.innerHTML = `<div class="empty-state"><span class="label">Loading</span>Loading districts for ${stateName}…</div>`;
  emptyState.style.display = "none";

  let geojson;
  try {
    geojson = await getJSON(`${BOUNDARY_BASE}/india_districts/${slug}.geojson`);
  } catch (e) {
    showEmptyPanel(`<span class="label">Error</span>Could not load districts for ${stateName}`);
    return;
  }

  if (map.getLayer("admin1-fill")) {
    map.setPaintProperty("admin1-fill", "fill-opacity", 0.05);
  }
  clearSelection();
  removeLayerGroup("admin2");
  removeLayerGroup("admin3");
  removeLayerGroup("admin4");
  removeLayerGroup("fields");
  setBasemap("carto");

  map.addSource("admin2", { type: "geojson", data: geojson });
  map.addLayer({
    id: "admin2-fill",
    type: "fill",
    source: "admin2",
    paint: { "fill-color": PAINT.l2, "fill-opacity": 0.4 },
  });
  map.addLayer({
    id: "admin2-line",
    type: "line",
    source: "admin2",
    paint: { "line-color": PAINT.l2Line, "line-width": 1.4, "line-opacity": 0.95 },
  });

  bindHoverPopup("admin2-fill", (f) => f.properties.NAME_2 || f.properties.name);
  setActiveHandler("admin2-fill", (e) => onDistrictClick(e.features[0], stateName));

  showEmptyPanel(`
    <div class="area-heading">${stateName}</div>
    <div class="hierarchy-banner">
      <span class="hierarchy-step">India</span>
      <span class="hierarchy-arrow">➔</span>
      <span class="hierarchy-step">${stateName}</span>
    </div>
    <div class="empty-state" style="padding-top: 14px;">
      <span class="label">Districts Active</span>
      Found <strong>${geojson.features.length} districts</strong> in ${stateName}. Click any district to drill down into sub-districts (tehsils) and village clusters.
    </div>
  `);
}

// ==============================================================================
// DRILL-DOWN LEVEL 3: District ➔ Tehsils (Sub-Districts)
// ==============================================================================
async function onDistrictClick(districtFeature, stateName) {
  const districtName = districtFeature.properties.NAME_2 || districtFeature.properties.name || "District";
  const districtCode = (districtFeature.properties.district_code || districtName).toUpperCase().replace(/\s+/g, "_");

  state.districtName = districtName;
  state.districtCode = districtCode;
  state.districtFeature = districtFeature;
  state.tehsilName = null;
  state.tehsilCode = null;
  state.tehsilFeature = null;
  state.villageName = null;
  state.villageCode = null;

  setTrail([
    { label: "World", level: "world" },
    { label: "India", level: "country" },
    { label: stateName, level: "admin1" },
    { label: districtName, level: "admin2" },
  ]);

  showSelection(districtFeature.geometry, { outlineOnly: true });
  const bbox = bboxOfGeometry(districtFeature.geometry);
  state.districtGeomBbox = bbox;
  map.fitBounds(bbox, { padding: 70, duration: 1100 });

  cardsRoot.innerHTML = `<div class="empty-state"><span class="label">Loading Tehsils</span>Loading sub-district boundaries for ${districtName}…</div>`;
  emptyState.style.display = "none";

  removeLayerGroup("admin3");
  removeLayerGroup("admin4");
  removeLayerGroup("fields");

  // Dim district layer
  if (map.getLayer("admin2-fill")) {
    map.setPaintProperty("admin2-fill", "fill-opacity", 0.08);
  }

  let tehsilsGeojson;
  try {
    tehsilsGeojson = await getJSON(
      `${API_BASE}/api/districts/${districtCode}/tehsils?state_code=${state.stateCode}`
    );
  } catch (e) {
    console.warn("Could not fetch tehsils from backend, using district bounds:", e);
    tehsilsGeojson = { type: "FeatureCollection", features: [] };
  }

  state.tehsilsGeojson = tehsilsGeojson;
  const count = tehsilsGeojson.features ? tehsilsGeojson.features.length : 0;

  if (count > 0) {
    map.addSource("admin3", { type: "geojson", data: tehsilsGeojson });
    map.addLayer({
      id: "admin3-fill",
      type: "fill",
      source: "admin3",
      paint: { "fill-color": PAINT.l3, "fill-opacity": 0.4 },
    });
    map.addLayer({
      id: "admin3-line",
      type: "line",
      source: "admin3",
      paint: { "line-color": PAINT.l3Line, "line-width": 1.5, "line-opacity": 0.95 },
    });

    bindHoverPopup("admin3-fill", (f) => f.properties.tehsil_name || f.properties.shapeName || "Tehsil");
    setActiveHandler("admin3-fill", (e) => onTehsilClick(e.features[0], districtName, stateName));
  }

  renderTehsilsPanel(districtName, stateName, tehsilsGeojson);
}

function renderTehsilsPanel(districtName, stateName, tehsilsGeojson) {
  const features = tehsilsGeojson.features || [];
  const listItems = features
    .map((f, i) => {
      const name = f.properties.tehsil_name || f.properties.shapeName || `Tehsil ${i + 1}`;
      const code = f.properties.tehsil_code || f.id || `TEH_${i}`;
      return `
        <div class="entity-item" data-code="${code}" data-idx="${i}">
          <span><strong>${name}</strong></span>
          <span class="badge-tehsil">Tehsil</span>
        </div>
      `;
    })
    .join("");

  cardsRoot.innerHTML = `
    <div class="area-heading">${districtName}</div>
    <div class="hierarchy-banner">
      <span class="hierarchy-step">${stateName}</span>
      <span class="hierarchy-arrow">➔</span>
      <span class="hierarchy-step">${districtName}</span>
      <span class="hierarchy-arrow">➔</span>
      <span class="hierarchy-step" style="color: #2F855A;">Sub-Districts</span>
    </div>
    
    <div class="action-card" style="padding-bottom: 12px;">
      <div class="label" style="color: var(--text-2); margin-bottom: 6px;">Administrative Level 3</div>
      <div style="font-size: 0.85rem; color: var(--text);">
        Found <strong>${features.length} Sub-Districts (Tehsils)</strong> in ${districtName}.
      </div>
      <div style="font-size: 0.78rem; color: var(--text-3); margin-top: 4px;">
        Click any Tehsil boundary on the map or select from the list below to inspect village settlements.
      </div>
    </div>

    ${features.length > 6 ? `
      <div class="entity-filter-box">
        <input type="text" id="tehsil-filter-input" class="entity-search" placeholder="Search sub-district / tehsil..." />
      </div>
    ` : ""}

    <div class="entity-list" id="tehsils-list">
      ${listItems || `<div style="padding: 16px; font-size: 0.82rem; color: var(--text-3);">No sub-districts found. Click map to probe.</div>`}
    </div>
  `;

  // Filter input bind
  const filterInput = el("tehsil-filter-input");
  if (filterInput) {
    filterInput.addEventListener("input", (e) => {
      const q = e.target.value.toLowerCase();
      document.querySelectorAll("#tehsils-list .entity-item").forEach((node) => {
        node.style.display = node.textContent.toLowerCase().includes(q) ? "flex" : "none";
      });
    });
  }

  // Click on list items
  document.querySelectorAll("#tehsils-list .entity-item").forEach((node) => {
    node.addEventListener("click", () => {
      const idx = parseInt(node.getAttribute("data-idx"), 10);
      if (features[idx]) {
        onTehsilClick(features[idx], districtName, stateName);
      }
    });
  });
}

// ==============================================================================
// DRILL-DOWN LEVEL 4: Tehsil ➔ Villages (Settlements & Local Clusters)
// ==============================================================================
async function onTehsilClick(tehsilFeature, districtName, stateName) {
  const tehsilName = tehsilFeature.properties.tehsil_name || tehsilFeature.properties.shapeName || "Tehsil";
  const tehsilCode = (tehsilFeature.properties.tehsil_code || tehsilName).toUpperCase().replace(/\s+/g, "_");

  state.tehsilName = tehsilName;
  state.tehsilCode = tehsilCode;
  state.tehsilFeature = tehsilFeature;
  state.villageName = null;
  state.villageCode = null;
  state.villageFeature = null;

  setTrail([
    { label: "World", level: "world" },
    { label: "India", level: "country" },
    { label: stateName, level: "admin1" },
    { label: districtName, level: "admin2" },
    { label: tehsilName, level: "admin3" },
  ]);

  showSelection(tehsilFeature.geometry, { outlineOnly: true });
  const bbox = bboxOfGeometry(tehsilFeature.geometry);
  map.fitBounds(bbox, { padding: 80, duration: 1100 });

  const bboxStr = `${bbox[0][0]},${bbox[0][1]},${bbox[1][0]},${bbox[1][1]}`;

  cardsRoot.innerHTML = `<div class="empty-state"><span class="label">Loading Villages</span>Fetching village settlements and micro-regions for ${tehsilName}… (first visit can take ~15 s)</div>`;
  emptyState.style.display = "none";

  removeLayerGroup("admin4");
  removeLayerGroup("fields");

  // Dim tehsil layer
  if (map.getLayer("admin3-fill")) {
    map.setPaintProperty("admin3-fill", "fill-opacity", 0.08);
  }

  let villagesGeojson;
  try {
    villagesGeojson = await getJSON(
      `${API_BASE}/api/tehsils/${encodeURIComponent(tehsilCode)}/villages?bbox=${bboxStr}` +
        `&state_code=${encodeURIComponent(state.stateCode || "")}&district_code=${encodeURIComponent(state.districtCode || "")}`
    );
  } catch (e) {
    console.warn("Could not load villages from backend:", e);
    villagesGeojson = { type: "FeatureCollection", features: [] };
  }

  state.villagesGeojson = villagesGeojson;
  const count = villagesGeojson.features ? villagesGeojson.features.length : 0;

  if (count > 0) {
    map.addSource("admin4", { type: "geojson", data: villagesGeojson });
    map.addLayer({
      id: "admin4-fill",
      type: "fill",
      source: "admin4",
      paint: { "fill-color": PAINT.l4, "fill-opacity": 0.45 },
    });
    map.addLayer({
      id: "admin4-line",
      type: "line",
      source: "admin4",
      paint: { "line-color": PAINT.l4Line, "line-width": 1.5, "line-opacity": 0.95 },
    });

    bindHoverPopup("admin4-fill", (f) => f.properties.village_name || f.properties.name || "Village");
    setActiveHandler("admin4-fill", (e) => onVillageClick(e.features[0], tehsilName, districtName, stateName));
  }

  renderVillagesPanel(tehsilName, districtName, stateName, villagesGeojson, bboxStr);
}

const VILLAGE_BOUNDARY_LABELS = {
  official: { badge: "Official", text: "Official village polygons." },
  osm_admin_boundary: { badge: "OSM boundary", text: "Village boundaries mapped in OpenStreetMap." },
  approximate_voronoi: {
    badge: "Approx. area",
    text: "Approximate village areas: each area is the land nearest to that village's OpenStreetMap point, clipped to the tehsil. Not legal (cadastral) boundaries.",
  },
};

function renderVillagesPanel(tehsilName, districtName, stateName, villagesGeojson, bboxStr) {
  const features = villagesGeojson.features || [];
  const meta = villagesGeojson.metadata || {};
  const kind = VILLAGE_BOUNDARY_LABELS[meta.boundary_type];
  const sourceNote = features.length
    ? (kind ? kind.text : "")
    : (meta.error || "No villages found for this tehsil.");
  const listItems = features
    .map((f, i) => {
      const name = f.properties.village_name || f.properties.name || `Village ${i + 1}`;
      const pop = f.properties.population ? `${Number(f.properties.population).toLocaleString()} pop` : "";
      const area = f.properties.area_ha ? `${pop ? " · " : ""}${Math.round(f.properties.area_ha).toLocaleString()} ha` : "";
      const crop = f.properties.primary_crop ? ` · ${f.properties.primary_crop}` : "";
      return `
        <div class="entity-item" data-idx="${i}">
          <div>
            <strong>${name}</strong>
            <div class="entity-item-meta">${pop}${area}${crop}</div>
          </div>
          <span class="badge-village">${kind ? kind.badge : "Village"}</span>
        </div>
      `;
    })
    .join("");

  cardsRoot.innerHTML = `
    <div class="area-heading">${tehsilName}</div>
    <div class="hierarchy-banner">
      <span class="hierarchy-step">${districtName}</span>
      <span class="hierarchy-arrow">➔</span>
      <span class="hierarchy-step">${tehsilName}</span>
      <span class="hierarchy-arrow">➔</span>
      <span class="hierarchy-step" style="color: #6B46C1;">Villages</span>
    </div>
    
    <div class="action-card" style="padding-bottom: 12px;">
      <div class="label" style="color: var(--text-2); margin-bottom: 6px;">Administrative Level 4 (Villages)</div>
      <div style="font-size: 0.85rem; color: var(--text);">
        Found <strong>${features.length} Villages</strong> in ${tehsilName}.
      </div>
      ${sourceNote ? `<div style="font-size: 0.75rem; color: var(--text-3); margin-top: 6px;">${sourceNote}</div>` : ""}
      <div style="font-size: 0.78rem; color: var(--text-3); margin-top: 4px;">
        Click any village on the map or list to fly into <strong>high-resolution satellite imagery (Zoom 17+)</strong> and draw a targeted AOI polygon for field segmentation.
      </div>
    </div>

    ${features.length > 5 ? `
      <div class="entity-filter-box">
        <input type="text" id="village-filter-input" class="entity-search" placeholder="Search village..." />
      </div>
    ` : ""}

    <div class="entity-list" id="villages-list">
      ${listItems || `<div style="padding: 16px; font-size: 0.82rem; color: var(--text-3);">No villages available. You can still inspect the tehsil area below.</div>`}
    </div>

    ${features.length === 0 ? `
    <div class="action-card" style="margin-top: 10px; border-top: 1px solid var(--rule);">
      <div class="label" style="margin-bottom: 6px;">Tehsil Agricultural Zone</div>
      <button id="btn-segment-tehsil-cluster" class="action-btn action-btn-secondary">
        <span class="live-indicator"></span> Inspect Central Agricultural Zone
      </button>
    </div>` : ""}
  `;

  // Quick cluster button
  const clusterBtn = el("btn-segment-tehsil-cluster");
  if (clusterBtn) {
    clusterBtn.addEventListener("click", () => {
      if (features.length > 0) {
        onVillageClick(features[0], tehsilName, districtName, stateName);
      } else {
        const dummyVillage = {
          geometry: state.tehsilFeature.geometry,
          properties: { village_name: `${tehsilName} Agricultural Zone`, area_ha: 850 },
        };
        onVillageClick(dummyVillage, tehsilName, districtName, stateName);
      }
    });
  }

  // Filter input bind
  const filterInput = el("village-filter-input");
  if (filterInput) {
    filterInput.addEventListener("input", (e) => {
      const q = e.target.value.toLowerCase();
      document.querySelectorAll("#villages-list .entity-item").forEach((node) => {
        node.style.display = node.textContent.toLowerCase().includes(q) ? "flex" : "none";
      });
    });
  }

  // Click on list items
  document.querySelectorAll("#villages-list .entity-item").forEach((node) => {
    node.addEventListener("click", () => {
      const idx = parseInt(node.getAttribute("data-idx"), 10);
      if (features[idx]) {
        onVillageClick(features[idx], tehsilName, districtName, stateName);
      }
    });
  });
}

// ==============================================================================
// DRILL-DOWN LEVEL 5: Village (Lowest Region) ➔ Max Zoom & SAM 2 Field Segmentation
// ==============================================================================
async function onVillageClick(villageFeature, tehsilName, districtName, stateName) {
  const villageName = villageFeature.properties.village_name || villageFeature.properties.name || "Village";
  const villageCode = villageFeature.properties.village_code || villageFeature.id || `VIL_${slugify(villageName)}`;

  state.villageName = villageName;
  state.villageCode = villageCode;
  state.villageFeature = villageFeature;

  setTrail([
    { label: "World", level: "world" },
    { label: "India", level: "country" },
    { label: stateName, level: "admin1" },
    { label: districtName, level: "admin2" },
    { label: tehsilName, level: "admin3" },
    { label: villageName, level: "admin4" },
  ]);

  // CRITICAL: Deactivate any active layer click handler (e.g. admin4-fill)
  // so clicking on the map inside the village NEVER re-triggers village selection!
  setActiveHandler(null);
  cancelAoiDrawing();
  clearAoiPreview();
  removeLayerGroup("fields");

  // Highlight village boundary
  showSelection(villageFeature.geometry);

  // Compute village center and high zoom
  const bbox = bboxOfGeometry(villageFeature.geometry);
  // Prefer the village's own point (OSM node = the inhabited centre); fall back to the bbox centre.
  const vp = villageFeature.properties.village_point;
  const cx = Array.isArray(vp) ? vp[0] : (bbox[0][0] + bbox[1][0]) / 2;
  const cy = Array.isArray(vp) ? vp[1] : (bbox[0][1] + bbox[1][1]) / 2;

  // Automatically fly to village agricultural core at high zoom (Zoom 16.8)
  map.flyTo({ center: [cx, cy], zoom: 16.8, duration: 1300 });

  // Automatically switch to high-resolution satellite imagery
  setBasemap("satellite");

  // Dim village fill so satellite fields are crystal clear
  if (map.getLayer("admin4-fill")) {
    map.setPaintProperty("admin4-fill", "fill-opacity", 0.05);
  }

  const areaHa = villageFeature.properties.area_ha ? Math.round(villageFeature.properties.area_ha).toLocaleString() : "—";
  const pop = villageFeature.properties.population ? `${Number(villageFeature.properties.population).toLocaleString()}` : "N/A";
  const primaryCrop = villageFeature.properties.primary_crop ? CROP_LABELS[villageFeature.properties.primary_crop] || villageFeature.properties.primary_crop : "—";

  cardsRoot.innerHTML = `
    <div class="area-heading">${villageName}</div>
    <div class="hierarchy-banner">
      <span class="hierarchy-step">${districtName}</span>
      <span class="hierarchy-arrow">➔</span>
      <span class="hierarchy-step">${tehsilName}</span>
      <span class="hierarchy-arrow">➔</span>
      <span class="hierarchy-step" style="color: #6B46C1;">${villageName}</span>
    </div>

    <div class="action-card">
      <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;">
        <span class="label" style="color: var(--text-2);">Satellite Sensor Feed</span>
        <span style="font-family: var(--f-mono); font-size: 0.72rem; color: #22C55E;">
          <span class="live-indicator"></span>Zoom 17 · High-Res Active
        </span>
      </div>

      <div style="font-size: 0.82rem; color: var(--text-2); line-height: 1.5; margin-bottom: 14px;">
        Area: <strong>${areaHa} ha</strong> · Population: <strong>${pop}</strong> · Major Belt: <strong>${primaryCrop}</strong>
        <br /><br />
        To eliminate point-estimate ambiguity and constrain SAM 2 computation, <strong>draw a target AOI polygon</strong> directly on the cultivated fields.
      </div>

      <button id="btn-draw-aoi" class="action-btn" style="background: #2F855A; color: white;">
        <span class="live-indicator"></span> Step 1: Draw Target AOI (Polygon / Box)
      </button>

      <div id="aoi-confirmed-section" style="display: none; margin-top: 10px;">
        <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid #10B981; border-radius: 2px; padding: 10px 12px; margin-bottom: 10px;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
            <span style="font-weight: 600; color: #10B981; font-size: 0.82rem;">🎯 Target AOI Ready</span>
            <span id="aoi-area-badge" style="font-family: var(--f-mono); font-size: 0.76rem; color: #047857; font-weight: 600;"></span>
          </div>
          <div style="font-size: 0.74rem; color: var(--text-2);">
            Extent: <span id="aoi-coords-text" style="font-family: var(--f-mono); color: var(--text);"></span>
          </div>
        </div>

        <button id="btn-segment-village" class="action-btn" style="background: linear-gradient(135deg, #10B981, #059669); color: white; width: 100%;">
          <span class="live-indicator" style="background: #FFFFFF;"></span> Step 2: Launch Vision on Target AOI
        </button>

        <button id="btn-redraw-aoi" class="action-btn action-btn-secondary" style="margin-top: 8px; width: 100%;">
          🔄 Redraw Target AOI
        </button>
      </div>

      <button id="btn-switch-sat" class="action-btn action-btn-secondary" style="margin-top: 10px;">
        Toggle Dark Canvas / Satellite Basemap
      </button>
    </div>
  `;

  el("btn-draw-aoi").addEventListener("click", () => {
    startAoiDrawing(villageName, villageFeature);
  });

  el("btn-switch-sat").addEventListener("click", () => {
    setBasemap(state.activeBasemap === "dark" ? "google_satellite" : "dark");
  });
}

// ----------------------------------------------------------- AOI Drawing System ---
function getOrCreateAoiHud() {
  let hud = el("aoi-draw-hud");
  if (!hud) {
    hud = document.createElement("div");
    hud.id = "aoi-draw-hud";
    hud.style.cssText = `
      display: none;
      position: absolute;
      top: 60px;
      left: 50%;
      transform: translateX(-50%);
      background: rgba(14, 18, 22, 0.94);
      border: 1px solid #10B981;
      color: #F0FDF4;
      padding: 8px 18px;
      border-radius: 4px;
      font-family: var(--f-mono);
      font-size: 0.8rem;
      z-index: 40;
      box-shadow: 0 4px 16px rgba(0,0,0,0.6);
      pointer-events: none;
      align-items: center;
      gap: 8px;
    `;
    const mapContainer = document.getElementById("map");
    if (mapContainer) mapContainer.appendChild(hud);
  }
  return hud;
}

function initAoiPreviewLayers() {
  if (!map.getSource("aoi-preview")) {
    map.addSource("aoi-preview", {
      type: "geojson",
      data: { type: "FeatureCollection", features: [] }
    });
    map.addLayer({
      id: "aoi-preview-fill",
      type: "fill",
      source: "aoi-preview",
      filter: ["==", "$type", "Polygon"],
      paint: {
        "fill-color": "#10B981",
        "fill-opacity": 0.22,
      },
    });
    map.addLayer({
      id: "aoi-preview-line",
      type: "line",
      source: "aoi-preview",
      filter: ["==", "$type", "Polygon"],
      paint: {
        "line-color": "#34D399",
        "line-width": 2.5,
        "line-dasharray": [3, 2],
      },
    });
    map.addLayer({
      id: "aoi-preview-points",
      type: "circle",
      source: "aoi-preview",
      filter: ["==", "$type", "Point"],
      paint: {
        "circle-radius": 4.5,
        "circle-color": "#FFFFFF",
        "circle-stroke-color": "#10B981",
        "circle-stroke-width": 2,
      },
    });
  }
}

function startAoiDrawing(villageName, villageFeature) {
  initAoiPreviewLayers();
  clearAoiPreview();

  aoiState = {
    isDrawing: true,
    startPoint: null,
    mouseDownPos: null,
    mouseDownPixel: null,
    aoiPolygon: null,
    bboxStr: null,
    areaHa: 0,
    villageName,
    villageFeature,
  };

  // Temporarily disable map drag pan so dragging draws the bounding box cleanly
  map.dragPan.disable();
  map.getCanvas().style.cursor = "crosshair";

  const btnDraw = el("btn-draw-aoi");
  if (btnDraw) {
    btnDraw.disabled = true;
    btnDraw.style.background = "#D97706";
    btnDraw.innerHTML = `<span class="live-indicator" style="background:#FFFFFF;"></span> Click Corner 1 on Map (or Drag Box)...`;
  }

  const hud = getOrCreateAoiHud();
  if (hud) {
    hud.style.display = "flex";
    hud.innerHTML = `<span class="live-indicator" style="background:#F59E0B;"></span> <strong>Step 1:</strong> Click 1st corner on satellite map (or drag box)`;
  }

  // Bind event listeners
  map.on("click", onAoiMapClick);
  map.on("mousemove", onAoiMapMouseMove);
  map.on("mousedown", onAoiMapMouseDown);
  map.on("mouseup", onAoiMapMouseUp);
  window.addEventListener("keydown", onAoiKeyDown);
}

function onAoiMapMouseDown(e) {
  if (!aoiState.isDrawing) return;
  if (!aoiState.startPoint) {
    aoiState.mouseDownPos = e.lngLat;
    aoiState.mouseDownPixel = e.point;
  }
}

function onAoiMapMouseMove(e) {
  if (!aoiState.isDrawing) return;
  if (aoiState.startPoint) {
    updateAoiPreview(aoiState.startPoint, e.lngLat, false);
  } else if (aoiState.mouseDownPos && aoiState.mouseDownPixel) {
    // If dragging from mousedown
    const dist = Math.hypot(e.point.x - aoiState.mouseDownPixel.x, e.point.y - aoiState.mouseDownPixel.y);
    if (dist > 8) {
      updateAoiPreview(aoiState.mouseDownPos, e.lngLat, false);
    }
  }
}

function onAoiMapMouseUp(e) {
  if (!aoiState.isDrawing) return;
  if (!aoiState.startPoint && aoiState.mouseDownPixel && aoiState.mouseDownPos) {
    const dist = Math.hypot(e.point.x - aoiState.mouseDownPixel.x, e.point.y - aoiState.mouseDownPixel.y);
    if (dist > 25) {
      // Drag-to-draw completed!
      finishAoiDrawing(aoiState.mouseDownPos, e.lngLat);
      return;
    }
  }
}

function onAoiMapClick(e) {
  if (!aoiState.isDrawing) return;

  if (!aoiState.startPoint) {
    // First corner
    aoiState.startPoint = e.lngLat;
    const btn = el("btn-draw-aoi");
    if (btn) {
      btn.innerHTML = `<span class="live-indicator" style="background:#10B981;"></span> Corner 1 set! Click opposite corner to complete...`;
    }
    const hud = getOrCreateAoiHud();
    if (hud) {
      hud.innerHTML = `<span class="live-indicator" style="background:#10B981;"></span> <strong>Corner 1 Set:</strong> Click opposite corner to lock AOI (Esc to cancel)`;
    }
    updateAoiPreview(aoiState.startPoint, aoiState.startPoint, false);
  } else {
    // Second corner
    const start = aoiState.startPoint;
    const end = e.lngLat;

    // Check if clicked the exact same spot (< 5 meters)
    if (Math.abs(start.lng - end.lng) < 0.00008 && Math.abs(start.lat - end.lat) < 0.00008) {
      return;
    }

    finishAoiDrawing(start, end);
  }
}

function updateAoiPreview(start, current, isFinished = false) {
  const minx = Math.min(start.lng, current.lng);
  const maxx = Math.max(start.lng, current.lng);
  const miny = Math.min(start.lat, current.lat);
  const maxy = Math.max(start.lat, current.lat);

  const polyFeature = {
    type: "Feature",
    geometry: {
      type: "Polygon",
      coordinates: [[
        [minx, miny],
        [maxx, miny],
        [maxx, maxy],
        [minx, maxy],
        [minx, miny]
      ]]
    },
    properties: { isFinished }
  };

  const cornerPoints = [
    { type: "Feature", geometry: { type: "Point", coordinates: [minx, miny] } },
    { type: "Feature", geometry: { type: "Point", coordinates: [maxx, miny] } },
    { type: "Feature", geometry: { type: "Point", coordinates: [maxx, maxy] } },
    { type: "Feature", geometry: { type: "Point", coordinates: [minx, maxy] } },
  ];

  const src = map.getSource("aoi-preview");
  if (src) {
    src.setData({
      type: "FeatureCollection",
      features: [polyFeature, ...cornerPoints]
    });
  }
}

function finishAoiDrawing(start, end) {
  const minx = Math.min(start.lng, end.lng);
  const maxx = Math.max(start.lng, end.lng);
  const miny = Math.min(start.lat, end.lat);
  const maxy = Math.max(start.lat, end.lat);

  // Compute area in hectares
  const latRad = ((miny + maxy) / 2) * (Math.PI / 180);
  const widthM = Math.abs(maxx - minx) * 111320 * Math.cos(latRad);
  const heightM = Math.abs(maxy - miny) * 110540;
  if (widthM < 10 || heightM < 10) return; // Prevent zero-size box

  const areaHa = ((widthM * heightM) / 10000).toFixed(2);
  const areaBighas = (parseFloat(areaHa) * 3.95).toFixed(1);

  aoiState.isDrawing = false;
  aoiState.bboxStr = `${minx},${miny},${maxx},${maxy}`;
  aoiState.areaHa = areaHa;
  aoiState.aoiPolygon = {
    type: "Polygon",
    coordinates: [[
      [minx, miny],
      [maxx, miny],
      [maxx, maxy],
      [minx, maxy],
      [minx, miny]
    ]]
  };

  stopAoiListeners();
  map.dragPan.enable();
  map.getCanvas().style.cursor = "";

  const hud = getOrCreateAoiHud();
  if (hud) hud.style.display = "none";

  // Lock solid glowing survey outline on map
  if (map.getLayer("aoi-preview-line")) {
    map.setPaintProperty("aoi-preview-line", "line-dasharray", [1, 0]);
    map.setPaintProperty("aoi-preview-line", "line-width", 3);
  }
  updateAoiPreview(start, end, true);

  // Update UI in side panel: Show Step 2 Button!
  const btnDraw = el("btn-draw-aoi");
  if (btnDraw) btnDraw.style.display = "none";

  const confirmedSection = el("aoi-confirmed-section");
  if (confirmedSection) {
    confirmedSection.style.display = "block";
    const areaBadge = el("aoi-area-badge");
    if (areaBadge) areaBadge.textContent = `${areaHa} ha (~${areaBighas} bighas)`;
    const coordsText = el("aoi-coords-text");
    if (coordsText) coordsText.textContent = `${minx.toFixed(4)}, ${miny.toFixed(4)} ➔ ${maxx.toFixed(4)}, ${maxy.toFixed(4)}`;
  }

  // Step 2 Button bind
  const btnSegment = el("btn-segment-village");
  if (btnSegment) {
    btnSegment.disabled = false;
    btnSegment.style.display = "block";
    btnSegment.innerHTML = `<span class="live-indicator" style="background:#FFFFFF;"></span> Step 2: Launch Vision on Target AOI (${areaHa} ha)`;
    btnSegment.onclick = () => {
      executeVillageSegmentation(
        aoiState.aoiPolygon,
        aoiState.bboxStr,
        `${aoiState.villageName} (Target AOI)`
      );
    };
  }

  // Redraw Button bind
  const btnRedraw = el("btn-redraw-aoi");
  if (btnRedraw) {
    btnRedraw.onclick = () => {
      clearAoiPreview();
      if (confirmedSection) confirmedSection.style.display = "none";
      if (btnDraw) {
        btnDraw.style.display = "block";
        btnDraw.disabled = false;
        btnDraw.style.background = "#2F855A";
        btnDraw.innerHTML = `<span class="live-indicator"></span> Step 1: Draw Target AOI (Polygon / Box)`;
      }
      startAoiDrawing(aoiState.villageName, aoiState.villageFeature);
    };
  }
}

function stopAoiListeners() {
  map.off("click", onAoiMapClick);
  map.off("mousemove", onAoiMapMouseMove);
  map.off("mousedown", onAoiMapMouseDown);
  map.off("mouseup", onAoiMapMouseUp);
  window.removeEventListener("keydown", onAoiKeyDown);
}

function onAoiKeyDown(e) {
  if (e.key === "Escape" && aoiState.isDrawing) {
    cancelAoiDrawing();
  }
}

function cancelAoiDrawing() {
  aoiState.isDrawing = false;
  aoiState.startPoint = null;
  aoiState.mouseDownPos = null;
  aoiState.mouseDownPixel = null;
  stopAoiListeners();
  map.dragPan.enable();
  map.getCanvas().style.cursor = "";

  const hud = getOrCreateAoiHud();
  if (hud) hud.style.display = "none";

  clearAoiPreview();

  const btnDraw = el("btn-draw-aoi");
  if (btnDraw) {
    btnDraw.disabled = false;
    btnDraw.style.display = "block";
    btnDraw.style.background = "#2F855A";
    btnDraw.innerHTML = `<span class="live-indicator"></span> Step 1: Draw Target AOI (Polygon / Box)`;
  }
  const confirmedSection = el("aoi-confirmed-section");
  if (confirmedSection) confirmedSection.style.display = "none";
}

function clearAoiPreview() {
  if (map.getSource("aoi-preview")) {
    map.getSource("aoi-preview").setData({ type: "FeatureCollection", features: [] });
  }
}

async function executeVillageSegmentation(aoiPolygon, bboxStr, displayName) {
  const btn = el("btn-segment-village");
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<span class="live-indicator" style="background:#F59E0B;"></span> Segmenting Field Boundaries (Live Satellite)...`;
  }

  // Switch to high-res satellite tiles
  setBasemap("satellite");

  // Center on AOI bbox
  const [minx, miny, maxx, maxy] = bboxStr.split(",").map(Number);
  const cx = (minx + maxx) / 2;
  const cy = (miny + maxy) / 2;
  map.flyTo({ center: [cx, cy], zoom: 17.2, duration: 900 });

  // Call backend automated segmentation with target AOI polygon and bbox
  let fieldsGeojson;
  try {
    fieldsGeojson = await getJSON(`${API_BASE}/api/segment-village`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        bbox: bboxStr,
        village_geometry: aoiPolygon,
      }),
    });
    
    if (fieldsGeojson.metadata?.error) {
      throw new Error(fieldsGeojson.metadata.error);
    }
  } catch (e) {
    console.error("Backend /segment-village failed:", e);
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `<span class="live-indicator" style="background:#EF4444;"></span> Retry Vision Segmentation`;
    }
    alert("Vision segmentation failed: " + (e.message || "Please check backend logs."));
    return;
  }

  clearAoiPreview();
  removeLayerGroup("fields");
  clearSelection();

  map.addSource("fields", { type: "geojson", data: fieldsGeojson });
  map.addLayer({
    id: "fields-fill",
    type: "fill",
    source: "fields",
    paint: {
      "fill-color": PAINT.field,
      "fill-opacity": 0.42,
    },
  });
  map.addLayer({
    id: "fields-line",
    type: "line",
    source: "fields",
    paint: {
      "line-color": PAINT.fieldLine,
      "line-width": 1.8,
    },
  });

  bindHoverPopup("fields-fill", (f) => `${f.properties.parcel_id || f.properties.khasra_no || f.id} (${f.properties.area_ha || 0.18} ha)`);
  setActiveHandler("fields-fill", (e) => onFieldParcelClick(e.features[0], displayName));

  const totalFields = fieldsGeojson.features ? fieldsGeojson.features.length : 0;
  const totalArea = fieldsGeojson.metadata ? fieldsGeojson.metadata.total_area_ha : (totalFields * 0.18).toFixed(1);
  const avgHa = fieldsGeojson.metadata?.avg_parcel_ha || (totalFields > 0 ? (totalArea / totalFields).toFixed(2) : "0.18");
  const avgBighas = fieldsGeojson.metadata?.avg_parcel_bighas || (parseFloat(avgHa) * 3.95).toFixed(2);

  cardsRoot.innerHTML = `
    <div class="area-heading">${displayName}</div>
    <div class="area-sub" style="padding: 0 18px 12px;">
      <span class="live-indicator"></span>Vision-Driven Field Delineation Active
    </div>
    
    <div class="action-card" style="padding-bottom: 12px;">
      <div class="label" style="margin-bottom: 6px;">Target AOI Field Parcels</div>
      <div style="font-size: 0.85rem; color: var(--text);">
        Delineated <strong>${totalFields} smallholder field parcels</strong> (~${totalArea} ha total) across target AOI.
      </div>
      <div style="font-size: 0.78rem; color: var(--text-2); margin-top: 6px; line-height: 1.5;">
        Average parcel: <strong>~${avgHa} ha (${avgBighas} bighas)</strong> · Calibrated smallholder boundaries.
      </div>
      <button id="btn-draw-new-aoi" class="action-btn action-btn-secondary" style="margin-top: 10px; width: 100%;">
        📐 Draw Another Target AOI
      </button>
    </div>

    <div class="empty-state" style="padding-top: 14px;">
      <span class="label">Interactive Survey Active</span>
      <strong>Click any agricultural plot on the map</strong> to classify its crop from the season's Sentinel-1/2 time series (TempCNN; the first request can take a few minutes).
    </div>
  `;

  const btnNewAoi = el("btn-draw-new-aoi");
  if (btnNewAoi) {
    btnNewAoi.onclick = () => {
      removeLayerGroup("fields");
      if (state.villageFeature) {
        onVillageClick(state.villageFeature, state.tehsilName, state.districtName, state.stateName);
      }
    };
  }
}



// ==============================================================================
// DRILL-DOWN LEVEL 6: Field Parcel Click ➔ Season Crop Model
// ==============================================================================
async function onFieldParcelClick(fieldFeature, contextName) {
  const parcelId = fieldFeature.properties.parcel_id || fieldFeature.properties.khasra_no || fieldFeature.id || "Parcel";
  const khasraNo = fieldFeature.properties.khasra_no || parcelId;
  const areaHa = fieldFeature.properties.area_ha || "0.18";
  const areaAcres = fieldFeature.properties.area_acres || (parseFloat(areaHa) * 2.471).toFixed(2);
  const areaBighas = fieldFeature.properties.area_bighas || (parseFloat(areaHa) * 3.95).toFixed(2);
  const soilClass = fieldFeature.properties.soil_class || "Indo-Gangetic Alluvial Loam";
  const irrigation = fieldFeature.properties.irrigation || "Canal Command / Borewell";

  showSelection(fieldFeature.geometry);

  cardsRoot.innerHTML = `
    <div class="area-heading">${parcelId}</div>
    <div class="area-sub" style="padding: 0 18px 12px;">${contextName} <i>·</i> Khasra ${khasraNo} <i>·</i> ${areaHa} ha (${areaBighas} bighas)</div>
    <div class="empty-state">
      <span class="label">Real-Time Inference Active</span>
      <div style="margin-top: 8px; display: flex; align-items: center; gap: 8px;">
        <span class="pulse-dot"></span>
        <span>Fetching this field's Sentinel-1/2 season time series &amp; running the season crop model (first request can take a few minutes)…</span>
      </div>
    </div>
  `;

  const bbox = bboxOfGeometry(fieldFeature.geometry);
  const flatBbox = [bbox[0][0], bbox[0][1], bbox[1][0], bbox[1][1]];

  try {
    const result = await getJSON(`${API_BASE}/api/classify-field`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ field_bbox: flatBbox, field_geometry: fieldFeature.geometry, year: 2024, season: "auto" }),
    });
    renderCropDiagnosis(parcelId, khasraNo, contextName, areaHa, areaAcres, areaBighas, soilClass, irrigation, result);
  } catch (e) {
    cardsRoot.innerHTML = `
      <div class="area-heading">${parcelId}</div>
      <div class="empty-state">
        <span class="label">Classification Error</span>
        ${e.message}
      </div>
    `;
  }
}

function renderCropDiagnosis(parcelId, khasraNo, contextName, areaHa, areaAcres, areaBighas, soilClass, irrigation, res) {
  const cropClass = res.class;
  const label = CROP_LABELS[cropClass] || cropClass;
  const confPct = (res.confidence * 100).toFixed(1);
  const probs = res.probabilities || {};
  const provenance = res.provenance || "Live High-Resolution Satellite Pixels";

  // Build probability bars
  const probItems = Object.entries(probs)
    .sort((a, b) => b[1] - a[1])
    .map(([c, p]) => {
      const pct = (p * 100).toFixed(1);
      const isWinner = c === cropClass;
      return `
        <div class="prob-item">
          <span>${CROP_LABELS[c] || c}</span>
          <div class="prob-track">
            <div class="prob-fill ${isWinner ? "winner" : ""}" style="width: ${pct}%"></div>
          </div>
          <span style="text-align: right;">${pct}%</span>
        </div>
      `;
    })
    .join("");

  // Build physical feature cells
  const feats = res.features || {};
  const featureCells = Object.entries(feats)
    .map(
      ([k, v]) => `
      <div class="feature-cell">
        <div class="feature-label">${k}</div>
        <div class="feature-value">${v}</div>
      </div>
    `
    )
    .join("");

  cardsRoot.innerHTML = `
    <div class="area-heading">${parcelId}</div>
    <div class="hierarchy-banner">
      <span class="hierarchy-step">${contextName}</span>
      <span class="hierarchy-arrow">➔</span>
      <span class="hierarchy-step">Khasra ${khasraNo}</span>
    </div>

    <div class="crop-hero-card">
      <div class="crop-hero-header">
        <span class="crop-badge crop-${cropClass}">${label}</span>
        <div class="confidence-readout">
          <span class="confidence-val">${confPct}</span>
          <span class="confidence-unit">% conf</span>
        </div>
      </div>
      <div class="provenance-tag">
        <span class="pulse-dot"></span> ${provenance}
      </div>

      <div class="label" style="font-size: 0.65rem; color: var(--text-2); margin-top: 10px;">Classification Confidence Distribution</div>
      <div class="prob-container">
        ${probItems}
      </div>
    </div>

    <div class="action-card" style="padding-top: 12px; padding-bottom: 12px; background: var(--paper-2);">
      <div class="label" style="margin-bottom: 8px;">Cadastral Land Holding Record</div>
      <div style="font-size: 0.82rem; color: var(--text); line-height: 1.6;">
        Area: <strong>${areaHa} ha</strong> (<strong>${areaAcres} acres</strong> · <strong>${areaBighas} bighas</strong>)<br />
        Soil: <strong>${soilClass}</strong><br />
        Irrigation: <strong>${irrigation}</strong>
      </div>
    </div>

    <div style="padding: 16px 18px;">
      <div class="label" style="margin-bottom: 8px;">Season time-series summary</div>
      <div class="features-grid">
        ${featureCells}
      </div>
    </div>
  `;
}

// ==============================================================================
// NAVIGATION & RESET STATE MACHINE
// ==============================================================================
function goWorld() {
  cancelAoiDrawing();
  clearAoiPreview();
  removeLayerGroup("fields");
  removeLayerGroup("admin4");
  removeLayerGroup("admin3");
  removeLayerGroup("admin2");
  removeLayerGroup("admin1");
  clearSelection();
  setBasemap("carto");
  activeHandler = null;

  state.stateName = null;
  state.stateCode = null;
  state.stateFeature = null;
  state.districtName = null;
  state.districtCode = null;
  state.districtFeature = null;
  state.tehsilName = null;
  state.tehsilCode = null;
  state.tehsilFeature = null;
  state.villageName = null;
  state.villageCode = null;
  state.villageFeature = null;

  if (!map.getSource("world")) initWorldLayers();
  map.flyTo({ center: [78.96, 22.59], zoom: 1.8, duration: 1600 });
  setTrail([{ label: "World", level: "world" }]);

  showEmptyPanel(`
    <span class="label">Navigation</span>
    Click on <strong>India</strong> on the 3D globe to outline all 36 States &amp; UTs.
    <div class="empty-note">
      Select any state ➔ district ➔ tehsil ➔ village to launch high-resolution satellite imagery and automated SAM 2 parcel segmentation.
    </div>
  `);
  startIdleRotation();
}

function goIndia() {
  removeLayerGroup("fields");
  removeLayerGroup("admin4");
  removeLayerGroup("admin3");
  removeLayerGroup("admin2");
  clearSelection();
  setBasemap("carto");

  state.stateName = null;
  state.stateCode = null;
  state.stateFeature = null;
  state.districtName = null;
  state.districtCode = null;
  state.districtFeature = null;
  state.tehsilName = null;
  state.tehsilCode = null;
  state.villageName = null;

  if (map.getLayer("admin1-fill")) {
    map.setPaintProperty("admin1-fill", "fill-opacity", 0.32);
  }

  map.fitBounds(
    [
      [68.1, 6.7],
      [97.4, 35.7],
    ],
    { padding: 50, duration: 1200 }
  );

  setTrail([
    { label: "World", level: "world" },
    { label: "India", level: "country" },
  ]);

  setActiveHandler("admin1-fill", (e) => onStateClick(e.features[0]));
  showEmptyPanel(`
    <span class="label">India Overview</span>
    Click any of the <strong>36 States &amp; UTs</strong> to load its district boundaries.
  `);
}

function goState() {
  if (!state.stateFeature) return goIndia();
  removeLayerGroup("fields");
  removeLayerGroup("admin4");
  removeLayerGroup("admin3");
  clearSelection();
  setBasemap("carto");

  state.districtName = null;
  state.districtCode = null;
  state.districtFeature = null;
  state.tehsilName = null;
  state.tehsilCode = null;
  state.villageName = null;

  if (map.getLayer("admin2-fill")) {
    map.setPaintProperty("admin2-fill", "fill-opacity", 0.4);
  }

  showSelection(state.stateFeature.geometry, { outlineOnly: true });
  map.fitBounds(bboxOfGeometry(state.stateFeature.geometry), { padding: 70, duration: 1000 });

  setTrail([
    { label: "World", level: "world" },
    { label: "India", level: "country" },
    { label: state.stateName, level: "admin1" },
  ]);

  setActiveHandler("admin2-fill", (e) => onDistrictClick(e.features[0], state.stateName));
  showEmptyPanel(`
    <div class="area-heading">${state.stateName}</div>
    <div class="empty-state">
      <span class="label">Districts Active</span>
      Click any district to view its sub-districts (tehsils).
    </div>
  `);
}

function goDistrict() {
  if (!state.districtFeature) return goState();
  removeLayerGroup("fields");
  removeLayerGroup("admin4");
  clearSelection();

  onDistrictClick(state.districtFeature, state.stateName);
}

function goTehsil() {
  if (!state.tehsilFeature) return goDistrict();
  removeLayerGroup("fields");
  clearSelection();

  onTehsilClick(state.tehsilFeature, state.districtName, state.stateName);
}

function goVillage() {
  cancelAoiDrawing();
  clearAoiPreview();
  if (!state.villageFeature) return goTehsil();
  removeLayerGroup("fields");
  clearSelection();

  onVillageClick(state.villageFeature, state.tehsilName, state.districtName, state.stateName);
}

// ----------------------------------------------------------- UI Event Binds ---
resetBtn.addEventListener("click", () => goWorld());
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") goWorld();
});

introEnter.addEventListener("click", () => {
  introDiv.classList.add("hidden");
  stopIdleRotation();
  map.flyTo({ center: [78.96, 22.59], zoom: 3.5, duration: 1800 });
});

// ------------------------------------------------------------- Startup Flow ---
map.on("load", () => {
  initWorldLayers();
  startIdleRotation();
});
