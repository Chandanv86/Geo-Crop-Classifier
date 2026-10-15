import React, { useEffect, useRef } from "react";
import maplibregl from "maplibre-gl";
import { getStates } from "../api/client.js";
import FieldClickHandler from "./FieldClickHandler.jsx";

/**
 * Core map component. Renders the appropriate vector layer per `level`
 * (PLAN.md Part 1.2 table) and wires up click handlers that drill down.
 *
 * GAP: village-level rendering here still expects a raw GeoJSON prop
 * (villagesGeojson) rather than a vector-tile source — this matches the
 * boundary_service scaffold's current limitation (see that service's
 * app.py docstring). Swap to `map.addSource({type: "vector", tiles: [...]})`
 * pointing at a Martin/pg_tileserv endpoint once that's stood up.
 */
export default function MapView({
  level,
  districtsGeojson,
  villagesGeojson,
  onStateClick,
  onDistrictClick,
  onFieldClick,
}) {
  const mapContainer = useRef(null);
  const mapRef = useRef(null);

  useEffect(() => {
    const map = new maplibregl.Map({
      container: mapContainer.current,
      style: "https://demotiles.maplibre.org/style.json", // GAP: swap for a
      // real basemap style before production — demotiles is a placeholder.
      center: [78.9629, 22.5937], // roughly the center of India
      zoom: 4,
    });
    mapRef.current = map;

    map.on("load", async () => {
      const states = await getStates();
      map.addSource("states", { type: "geojson", data: states });
      map.addLayer({
        id: "states-fill",
        type: "fill",
        source: "states",
        paint: { "fill-color": "#3388ff", "fill-opacity": 0.2 },
      });
      map.addLayer({
        id: "states-outline",
        type: "line",
        source: "states",
        paint: { "line-color": "#3388ff", "line-width": 1 },
      });
      map.on("click", "states-fill", (e) => {
        onStateClick(e.features[0]);
        map.flyTo({ center: e.lngLat, zoom: 7 });
      });
    });

    return () => map.remove();
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !districtsGeojson) return;
    if (map.getSource("districts")) {
      map.getSource("districts").setData(districtsGeojson);
      return;
    }
    map.addSource("districts", { type: "geojson", data: districtsGeojson });
    map.addLayer({
      id: "districts-fill",
      type: "fill",
      source: "districts",
      paint: { "fill-color": "#ff8833", "fill-opacity": 0.15 },
    });
    map.addLayer({
      id: "districts-outline",
      type: "line",
      source: "districts",
      paint: { "line-color": "#ff8833", "line-width": 1 },
    });
    map.on("click", "districts-fill", (e) => {
      onDistrictClick(e.features[0]);
      map.flyTo({ center: e.lngLat, zoom: 10 });
    });
  }, [districtsGeojson]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !villagesGeojson) return;
    if (map.getSource("villages")) {
      map.getSource("villages").setData(villagesGeojson);
      return;
    }
    map.addSource("villages", { type: "geojson", data: villagesGeojson });
    map.addLayer({
      id: "villages-outline",
      type: "line",
      source: "villages",
      paint: { "line-color": "#33cc55", "line-width": 1 },
    });
  }, [villagesGeojson]);

  return (
    <>
      <div ref={mapContainer} style={{ width: "100%", height: "100%" }} />
      {level === "district" && <FieldClickHandler map={mapRef.current} onFieldClick={onFieldClick} />}
    </>
  );
}
