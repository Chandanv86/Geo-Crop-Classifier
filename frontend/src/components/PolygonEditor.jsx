import React, { useEffect, useRef } from "react";
import MapboxDraw from "@mapbox/mapbox-gl-draw";
import "@mapbox/mapbox-gl-draw/dist/mapbox-gl-draw.css";

/**
 * This is Tier 4 of the fallback chain (PLAN.md Part 4.4) AND the mandatory
 * confirm/edit step after Tiers 1-3 (PLAN.md Part 5, step 6: "User
 * confirmation UI"). Renders the SAM2/FTW/classical-CV polygon as an
 * editable layer so the user can drag vertices before confirming, and lets
 * the user draw a polygon from scratch if every automatic tier failed.
 *
 * GAP: does not yet surface SAM2's "top-3 candidate masks" UI recommended
 * in the SAM2 deep-dive (Part 10, point 1) — currently only shows the
 * single best mask for editing. Adding a toggle between the 3 candidates
 * before entering edit mode is a concrete, scoped frontend improvement.
 */
export default function PolygonEditor({ initialGeojson, onConfirm }) {
  const drawRef = useRef(null);

  useEffect(() => {
    // NOTE: MapboxGLDraw needs a live maplibre/mapbox map instance passed in
    // via a parent-controlled ref in a real integration — omitted here for
    // scaffold brevity. This component's shape/props are the intended
    // integration point; wire `drawRef.current` to the actual map on mount.
  }, [initialGeojson]);

  function handleConfirmClick() {
    // GAP: bbox computation from the (possibly edited) polygon should use
    // turf.js or a small shapely-equivalent JS geometry lib — not
    // implemented in this stub.
    const bbox = [0, 0, 0, 0]; // placeholder
    onConfirm(initialGeojson, bbox);
  }

  return (
    <div>
      <p style={{ fontSize: 12 }}>
        Drag the polygon vertices to correct the detected boundary, then confirm.
      </p>
      <button onClick={handleConfirmClick}>Confirm boundary &amp; classify crop</button>
    </div>
  );
}
