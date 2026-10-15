import React from "react";
import { useAppStore } from "../state/appStore";

export default function PredictionSidebar() {
  const { classifications, level } = useAppStore();

  if (level !== "field") return null;

  // Find the selected one or just list them all? Let's just list the ones classified so far.
  const fields = Object.entries(classifications);

  if (fields.length === 0) return null;

  return (
    <div className="absolute top-4 right-4 z-[1000] w-80 max-h-[80vh] overflow-y-auto bg-white/80 backdrop-blur-md rounded-2xl shadow-2xl border border-white/50 p-4">
      <h2 className="text-lg font-bold text-gray-800 mb-4">Field Predictions</h2>
      <div className="flex flex-col gap-3">
        {fields.map(([id, data]) => (
          <div key={id} className="p-3 bg-white/60 rounded-xl shadow-sm border border-gray-100">
            <div className="flex justify-between items-center mb-2">
              <span className="font-semibold text-gray-700 truncate max-w-[120px]" title={id}>
                {id}
              </span>
              {data.loading ? (
                <span className="text-xs bg-blue-100 text-blue-700 px-2 py-1 rounded-full animate-pulse">
                  Analyzing...
                </span>
              ) : data.error ? (
                <span className="text-xs bg-red-100 text-red-700 px-2 py-1 rounded-full">
                  Failed
                </span>
              ) : (
                <span className={`text-xs px-2 py-1 rounded-full font-bold uppercase
                  ${data.class === 'wheat' ? 'bg-yellow-100 text-yellow-800' : ''}
                  ${data.class === 'rice' ? 'bg-blue-100 text-blue-800' : ''}
                  ${data.class === 'cotton' ? 'bg-gray-100 text-gray-800' : ''}
                  ${data.class === 'sugarcane' ? 'bg-green-100 text-green-800' : ''}
                  ${data.class === 'mustard' ? 'bg-yellow-200 text-yellow-900' : ''}
                  ${data.class === 'bare_soil' ? 'bg-amber-100 text-amber-900' : ''}
                `}>
                  {data.class}
                </span>
              )}
            </div>

            {!data.loading && !data.error && data.features && (
              <div className="text-xs text-gray-600 space-y-1 mt-2 pt-2 border-t border-gray-200/60">
                <div className="flex justify-between">
                  <span>Confidence:</span>
                  <span className="font-medium text-gray-800">{(data.confidence * 100).toFixed(1)}%</span>
                </div>
                <div className="flex justify-between">
                  <span>VARI:</span>
                  <span className="font-medium text-gray-800">{data.features.VARI}</span>
                </div>
                <div className="flex justify-between">
                  <span>Soil Color Index:</span>
                  <span className="font-medium text-gray-800">{data.features["Soil Color Index"]}</span>
                </div>
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
