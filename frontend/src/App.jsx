import React, { useEffect, useState } from "react";
import MapContainer from "./components/MapContainer";
import PredictionSidebar from "./components/PredictionSidebar";
import { useAppStore } from "./state/appStore";
import { getStates } from "./api/client";
import "./index.css";

export default function App() {
  const { level, setLevel, selectedState, selectedDistrict, selectedVillage } = useAppStore();
  const [statesGeojson, setStatesGeojson] = useState(null);

  useEffect(() => {
    getStates().then(setStatesGeojson).catch(console.error);
  }, []);

  const getBreadcrumbs = () => {
    const parts = ["India"];
    if (level === "country") return parts.join(" > ");
    if (selectedState) parts.push(selectedState.properties.state_name);
    if (level === "state") return parts.join(" > ");
    if (selectedDistrict) parts.push(selectedDistrict.properties.district_name);
    if (level === "district") return parts.join(" > ");
    if (selectedVillage) parts.push(selectedVillage.properties.village_name || "Village");
    return parts.join(" > ");
  };

  return (
    <div className="w-screen h-screen relative bg-gray-50 overflow-hidden">
      {/* Header/Breadcrumbs */}
      <div className="absolute top-4 left-4 z-[1000] bg-white/80 backdrop-blur-md px-4 py-2 rounded-xl shadow-lg border border-white/50 flex items-center gap-2">
        <h1 className="font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-blue-600 to-green-500">
          WorldCereal India
        </h1>
        <span className="text-gray-300">|</span>
        <span className="text-sm font-medium text-gray-700">{getBreadcrumbs()}</span>
        
        {level !== "country" && (
          <button 
            onClick={() => setLevel("country")}
            className="ml-4 text-xs bg-gray-200 hover:bg-gray-300 text-gray-700 px-2 py-1 rounded transition-colors"
          >
            Reset
          </button>
        )}
      </div>

      <MapContainer statesGeojson={statesGeojson} />
      <PredictionSidebar />
    </div>
  );
}
