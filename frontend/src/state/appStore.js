import { create } from "zustand";

export const useAppStore = create((set) => ({
  level: "country", // country -> state -> district -> village -> field
  selectedState: null,
  selectedDistrict: null,
  selectedVillage: null,
  districtsGeojson: null,
  villagesGeojson: null,
  villageFieldsGeojson: null,
  classifications: {}, // field_id -> { class, confidence, features }

  setLevel: (level) => set({ level }),
  setSelectedState: (state) => set({ selectedState: state }),
  setSelectedDistrict: (district) => set({ selectedDistrict: district }),
  setSelectedVillage: (village) => set({ selectedVillage: village }),
  setDistrictsGeojson: (geojson) => set({ districtsGeojson: geojson }),
  setVillagesGeojson: (geojson) => set({ villagesGeojson: geojson }),
  setVillageFieldsGeojson: (geojson) => set({ villageFieldsGeojson: geojson }),
  
  addClassification: (fieldId, classificationData) => 
    set((state) => ({
      classifications: {
        ...state.classifications,
        [fieldId]: classificationData
      }
    })),
    
  resetVillageData: () => set({ villageFieldsGeojson: null, classifications: {} })
}));
