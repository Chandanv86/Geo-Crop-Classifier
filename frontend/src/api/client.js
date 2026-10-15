/**
 * WorldCereal India Platform - Frontend API Client
 * Unified client communicating with the production FastAPI backend (default port: 8000).
 */

const API_BASE =
  import.meta.env.VITE_API_BASE_URL ||
  (typeof window !== "undefined"
    ? `${window.location.protocol}//${window.location.hostname}:8000`
    : "http://localhost:8000");

const BOUNDARY_URL = import.meta.env.VITE_BOUNDARY_SERVICE_URL || API_BASE;
const IMAGERY_URL = import.meta.env.VITE_IMAGERY_SERVICE_URL || API_BASE;
const SEGMENTATION_URL = import.meta.env.VITE_SEGMENTATION_SERVICE_URL || API_BASE;
const WORLDCEREAL_URL = import.meta.env.VITE_WORLDCEREAL_SERVICE_URL || API_BASE;

export async function checkBackendHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

export async function getStates() {
  const res = await fetch(`${BOUNDARY_URL}/states`);
  if (!res.ok) throw new Error(`getStates failed: ${res.status}`);
  return res.json();
}

export async function getDistricts(stateCode) {
  const res = await fetch(`${BOUNDARY_URL}/states/${stateCode}/districts`);
  if (!res.ok) throw new Error(`getDistricts failed: ${res.status}`);
  return res.json();
}

export async function getVillages(districtCode) {
  const res = await fetch(`${BOUNDARY_URL}/districts/${districtCode}/villages`);
  if (!res.ok) throw new Error(`getVillages failed: ${res.status}`);
  return res.json();
}

export async function fetchImageryForClick(lat, lon) {
  const res = await fetch(`${IMAGERY_URL}/imagery/for-field-click`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lat, lon }),
  });
  if (!res.ok) throw new Error(`fetchImageryForClick failed: ${res.status}`);
  return res.json();
}

export async function segmentField(geotiffPath, lat, lon) {
  const res = await fetch(`${SEGMENTATION_URL}/segment`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ geotiff_path: geotiffPath, click_lat: lat, click_lon: lon }),
  });
  if (!res.ok) throw new Error(`segmentField failed: ${res.status}`);
  return res.json();
}

export async function segmentVillage(bbox) {
  const res = await fetch(`${SEGMENTATION_URL}/segment-village`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ bbox }),
  });
  if (!res.ok) throw new Error(`segmentVillage failed: ${res.status}`);
  return res.json();
}

export async function classifyField(fieldBbox, year = 2024) {
  const res = await fetch(`${WORLDCEREAL_URL}/classify-field`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ field_bbox: fieldBbox, year }),
  });
  if (!res.ok) throw new Error(`classifyField failed: ${res.status}`);
  return res.json();
}
