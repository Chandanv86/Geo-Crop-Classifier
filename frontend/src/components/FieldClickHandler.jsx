import React, { useEffect, useState } from "react";
import { fetchImageryForClick, segmentField, classifyField } from "../api/client.js";
import PolygonEditor from "./PolygonEditor.jsx";

/**
 * Once the user is at village/district zoom, this listens for a raw map
 * click (i.e. a click on a field, not on a village-boundary line) and runs
 * the full imagery -> segmentation -> classification chain
 * (PLAN.md Part 1.1 "Field-level Processing Triggered").
 *
 * GAP: this calls the three services directly and sequentially from the
 * browser. PLAN.md Part 9.1 specifies this should go through the job
 * orchestrator (Celery/Temporal) so long-running steps don't block the UI
 * thread / time out the HTTP connection — this direct-call version is a
 * reasonable Phase 1-2 MVP shortcut only.
 */
export default function FieldClickHandler({ map, onFieldClick }) {
  const [status, setStatus] = useState("idle");
  const [polygon, setPolygon] = useState(null);
  const [classification, setClassification] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!map) return;
    const handler = async (e) => {
      const { lat, lng } = e.lngLat;
      setStatus("fetching_imagery");
      setError(null);
      try {
        const imagery = await fetchImageryForClick(lat, lng);
        setStatus("segmenting");
        const segResult = await segmentField(imagery.geotiff_path, lat, lng);
        setPolygon(segResult.polygon);
        setStatus("awaiting_confirmation"); // user reviews/edits before classification runs
        onFieldClick(lat, lng);
      } catch (err) {
        setError(err.message);
        setStatus("error");
      }
    };
    map.on("click", handler);
    return () => map.off("click", handler);
  }, [map]);

  async function handleConfirmPolygon(confirmedGeojson, bbox) {
    setStatus("classifying");
    try {
      const result = await classifyField(bbox, new Date().getFullYear());
      setClassification(result);
      setStatus("done");
    } catch (err) {
      setError(err.message);
      setStatus("error");
    }
  }

  return (
    <div style={{ position: "absolute", top: 10, right: 10, background: "white", padding: 12, maxWidth: 320 }}>
      <div>Status: {status}</div>
      {error && <div style={{ color: "red" }}>Error: {error}</div>}
      {polygon && status === "awaiting_confirmation" && (
        <PolygonEditor initialGeojson={polygon} onConfirm={handleConfirmPolygon} />
      )}
      {classification && (
        <div>
          <strong>Predicted crop:</strong> {classification.class_name} <br />
          <strong>Confidence:</strong> {(classification.confidence * 100).toFixed(1)}%
        </div>
      )}
    </div>
  );
}
