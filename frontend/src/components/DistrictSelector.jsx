import React from "react";

/**
 * Optional sidebar/breadcrumb component (not wired into App.jsx by default,
 * since MapView's click-driven flow covers the core UX) — kept as a
 * lightweight alternative entry point, e.g. for a searchable district
 * dropdown for users who'd rather type than click-drill on the map.
 */
export default function DistrictSelector({ districts, onSelect }) {
  return (
    <select onChange={(e) => onSelect(e.target.value)} defaultValue="">
      <option value="" disabled>
        Select a district
      </option>
      {districts.map((d) => (
        <option key={d.code} value={d.code}>
          {d.name}
        </option>
      ))}
    </select>
  );
}
