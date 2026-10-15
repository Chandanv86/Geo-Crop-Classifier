import React, { useEffect, useState } from "react";
import { GeoJSON, useMap, TileLayer } from "react-leaflet";
import bbox from "@turf/bbox";
import { useAppStore } from "../state/appStore";
import { segmentVillage, classifyField } from "../api/client";
import { Loader2 } from "lucide-react";

export default function VillageViewLayer() {
  const map = useMap();
  const { 
    selectedVillage, 
    villageFieldsGeojson, 
    setVillageFieldsGeojson,
    classifications,
    addClassification
  } = useAppStore();
  
  const [loading, setLoading] = useState(false);
  const [loadingMsg, setLoadingMsg] = useState("");

  useEffect(() => {
    if (!selectedVillage) return;

    // Zoom to village
    import("@turf/bbox").then((turfBbox) => {
      const [minx, miny, maxx, maxy] = turfBbox.default(selectedVillage);
      map.fitBounds([[miny, minx], [maxy, maxx]], { padding: [50, 50], maxZoom: 18 });
      
      const bboxStr = `${minx},${miny},${maxx},${maxy}`;
      
      // Trigger automatic batch segmentation for the village
      setLoading(true);
      setLoadingMsg("Running SAM 2 Batch Segmentation...");
      
      segmentVillage(bboxStr)
        .then(data => {
          setVillageFieldsGeojson(data);
        })
        .catch(err => {
          console.error("Batch segmentation failed:", err);
          // show a toast or error state here in a real app
        })
        .finally(() => setLoading(false));
    });
  }, [selectedVillage, map, setVillageFieldsGeojson]);

  const handleFieldClick = async (feature) => {
    const fieldId = feature.id;
    if (classifications[fieldId]) return; // already classified
    
    // Optimistic loading state
    addClassification(fieldId, { loading: true });
    
    import("@turf/bbox").then(async (turfBbox) => {
      const fieldBbox = turfBbox.default(feature);
      try {
        const result = await classifyField(fieldBbox, 2024);
        addClassification(fieldId, result);
      } catch (e) {
        console.error("Classification error:", e);
        addClassification(fieldId, { error: true });
      }
    });
  };

  const getStyle = (feature) => {
    const fieldId = feature.id;
    const cl = classifications[fieldId];
    
    if (!cl) return { color: "#eab308", weight: 2, fillOpacity: 0.1 }; // yellow default
    if (cl.loading) return { color: "#3b82f6", weight: 2, fillOpacity: 0.5 }; // blue loading
    
    const colors = {
      'bare_soil': '#78350f',
      'cotton': '#ffffff',
      'mustard': '#facc15',
      'rice': '#3b82f6',
      'sugarcane': '#16a34a',
      'wheat': '#fbbf24'
    };
    
    return {
      color: colors[cl.class] || "#ef4444",
      weight: 2,
      fillOpacity: 0.6
    };
  };

  return (
    <>
      {/* High-res ESRI imagery fallback for the village area */}
      <TileLayer
        url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        attribution="Tiles &copy; Esri"
        maxZoom={19}
      />

      {loading && (
        <div className="absolute top-4 left-1/2 -translate-x-1/2 z-[1000] bg-white/90 backdrop-blur-md px-6 py-3 rounded-full shadow-xl flex items-center gap-3">
          <Loader2 className="animate-spin text-blue-500" size={24} />
          <span className="text-sm font-semibold text-gray-800">{loadingMsg}</span>
        </div>
      )}

      {villageFieldsGeojson && (
        <GeoJSON
          data={villageFieldsGeojson}
          style={getStyle}
          onEachFeature={(feature, layer) => {
            layer.on("click", () => handleFieldClick(feature));
          }}
        />
      )}
    </>
  );
}
