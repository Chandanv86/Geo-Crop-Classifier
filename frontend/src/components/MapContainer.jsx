import React, { useEffect } from "react";
import { MapContainer as LeafletMap, TileLayer, GeoJSON, useMap } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import { useAppStore } from "../state/appStore";
import { getDistricts, getVillages } from "../api/client";
import VillageViewLayer from "./VillageViewLayer";
import bbox from "@turf/bbox"; // We will need turf for zooming to GeoJSON bounds

function ZoomToGeoJSON({ data }) {
  const map = useMap();
  useEffect(() => {
    if (data && data.features && data.features.length > 0) {
      import("@turf/bbox").then((turfBbox) => {
        const [minx, miny, maxx, maxy] = turfBbox.default(data);
        map.fitBounds([[miny, minx], [maxy, maxx]], { padding: [20, 20], maxZoom: 17 });
      });
    }
  }, [data, map]);
  return null;
}

export default function MapContainer({ statesGeojson }) {
  const {
    level,
    setLevel,
    setSelectedState,
    setSelectedDistrict,
    setSelectedVillage,
    setDistrictsGeojson,
    setVillagesGeojson,
    districtsGeojson,
    villagesGeojson,
    resetVillageData
  } = useAppStore();

  const handleStateClick = async (feature) => {
    const stateCode = feature.properties.state_code;
    const districts = await getDistricts(stateCode);
    setSelectedState(feature);
    setDistrictsGeojson(districts);
    setLevel("district");
  };

  const handleDistrictClick = async (feature) => {
    const districtCode = feature.properties.district_code;
    const villages = await getVillages(districtCode);
    setSelectedDistrict(feature);
    setVillagesGeojson(villages);
    setLevel("village");
  };

  const handleVillageClick = (feature) => {
    setSelectedVillage(feature);
    setLevel("field");
  };

  return (
    <LeafletMap center={[22.5937, 78.9629]} zoom={4} className="w-full h-full z-0">
      <TileLayer
        url="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"
        attribution='&copy; <a href="https://carto.com/">Carto</a>'
      />
      
      {level === "country" && statesGeojson && (
        <>
          <GeoJSON 
            data={statesGeojson} 
            style={{ color: "#3388ff", weight: 1, fillOpacity: 0.2 }}
            onEachFeature={(feature, layer) => {
              layer.on("click", () => handleStateClick(feature));
            }}
          />
          <ZoomToGeoJSON data={statesGeojson} />
        </>
      )}

      {level === "district" && districtsGeojson && (
        <>
          <GeoJSON 
            data={districtsGeojson} 
            style={{ color: "#ff8833", weight: 1, fillOpacity: 0.15 }}
            onEachFeature={(feature, layer) => {
              layer.on("click", () => handleDistrictClick(feature));
            }}
          />
          <ZoomToGeoJSON data={districtsGeojson} />
        </>
      )}

      {level === "village" && villagesGeojson && (
        <>
          <GeoJSON 
            data={villagesGeojson} 
            style={{ color: "#33cc55", weight: 1, fillOpacity: 0.1 }}
            onEachFeature={(feature, layer) => {
              layer.on("click", () => handleVillageClick(feature));
            }}
          />
          <ZoomToGeoJSON data={villagesGeojson} />
        </>
      )}

      {level === "field" && <VillageViewLayer />}
    </LeafletMap>
  );
}
