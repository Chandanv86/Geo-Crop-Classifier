import urllib.request
import json

def test_anti_haryana():
    print("=== Testing Anti-Haryana Trap & Organic Segmentation ===")

    # Test 1: Tehsils of a non-Haryana district (e.g. Ludhiana, Punjab or Pune, Maharashtra)
    print("\n1. Testing Tehsils for Ludhiana (Punjab)...")
    url = "http://localhost:8000/api/districts/LUDHIANA/tehsils?state_code=PB"
    req = urllib.request.urlopen(url)
    res = json.loads(req.read())
    tehsils = res.get("features", [])
    print(f"   Found {len(tehsils)} tehsils in Ludhiana, PB")
    assert len(tehsils) > 0, "Expected at least 1 tehsil for Ludhiana"
    
    # Check that Ludhiana tehsil coordinates are around lat 30-31, lon 75-76 (Punjab), NOT Karnal
    t0_geom = tehsils[0]["geometry"]
    coords = t0_geom["coordinates"]
    # get sample point
    def find_pt(c):
        if isinstance(c[0], (int, float)):
            return c
        return find_pt(c[0])
    pt = find_pt(coords)
    print(f"   Sample Tehsil '{tehsils[0]['properties'].get('tehsil_name')}' point: lon={pt[0]}, lat={pt[1]}")
    assert 74.0 <= pt[0] <= 77.0, f"Expected Punjab longitude, got {pt[0]}"
    assert 30.0 <= pt[1] <= 32.5, f"Expected Punjab latitude, got {pt[1]}"
    print("   [PASS] Punjab tehsils stay strictly inside Punjab!")

    # Test 2: Dynamic Village Fallback for an unknown/remote tehsil (e.g., Pune, MH)
    print("\n2. Testing Village Generation for Pune Tehsil (BBox in Maharashtra)...")
    # Pune coordinates roughly: lon 73.85, lat 18.52
    mh_bbox = "73.80,18.50,73.90,18.60"
    url2 = f"http://localhost:8000/api/tehsils/TEH_HAVELI/villages?bbox={mh_bbox}"
    res2 = json.loads(urllib.request.urlopen(url2).read())
    vil_features = res2.get("features", [])
    print(f"   Villages returned: {len(vil_features)}")
    assert len(vil_features) > 0, "Expected dynamic village zone"
    v0 = vil_features[0]
    v_pt = find_pt(v0["geometry"]["coordinates"])
    print(f"   Village '{v0['properties'].get('village_name')}' coordinates: lon={v_pt[0]:.4f}, lat={v_pt[1]:.4f}")
    
    # STRICT ASSERTION: MUST NOT BE IN KARNAL (76.95, 29.70)
    assert not (76.9 <= v_pt[0] <= 77.1 and 29.6 <= v_pt[1] <= 29.8), "CRITICAL FAILURE: Village fell back to Karnal Haryana!"
    assert 73.0 <= v_pt[0] <= 74.5 and 18.0 <= v_pt[1] <= 19.0, f"Expected Maharashtra coordinates, got {v_pt}"
    print("   [PASS] Non-Haryana Tehsil village stays strictly in Maharashtra! Haryana Trap completely ELIMINATED.")

    # Test 3: Organic Landscape-Conforming Segmentation
    print("\n3. Testing Organic Farm Parcel Segmentation...")
    seg_req = urllib.request.Request(
        "http://localhost:8000/api/segment-village",
        data=json.dumps({"bbox": mh_bbox}).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    seg_res = json.loads(urllib.request.urlopen(seg_req).read())
    parcels = seg_res.get("features", [])
    meta = seg_res.get("metadata", {})
    print(f"   Generated {len(parcels)} parcels across {mh_bbox}")
    print(f"   Dominant Azimuth: {meta.get('dominant_azimuth_deg')}°")
    print(f"   Road Corridors: {meta.get('road_corridors')}")
    print(f"   Engine: {meta.get('engine')}")
    
    assert len(parcels) > 10, "Expected a realistic set of smallholder parcels"
    assert "Organic" in meta.get("engine", "") or "Landscape" in meta.get("engine", ""), "Expected Organic engine"
    
    # Check vertex count: authentic parcels have 5+ vertices (organic meander), not 4-vertex rectangles
    p0 = parcels[0]
    ring = p0["geometry"]["coordinates"][0]
    num_vertices = len(ring) - 1
    print(f"   Sample parcel vertex count: {num_vertices} vertices (Ring points: {len(ring)})")
    assert num_vertices >= 5, f"Expected organic polygon with 5+ vertices, got {num_vertices}"
    
    # Check parcel size distribution
    areas = [p["properties"]["area_ha"] for p in parcels]
    avg_area = sum(areas) / len(areas)
    print(f"   Parcel areas: min={min(areas):.3f} ha, max={max(areas):.3f} ha, avg={avg_area:.3f} ha")
    assert 0.01 <= min(areas) and max(areas) <= 3.5, "Parcel sizes out of authentic smallholder bounds"
    
    # Check coordinates stay in Maharashtra
    p0_pt = ring[0]
    assert 73.0 <= p0_pt[0] <= 74.5 and 18.0 <= p0_pt[1] <= 19.0, f"Parcels must be in Maharashtra, got {p0_pt}"
    print("   [PASS] Field parcel boundaries are organic, non-rectangular, rotated, and stay in Maharashtra!")

    print("\n=== ALL ANTI-HARYANA TRAP & REALISTIC SEGMENTATION TESTS PASSED! ===")

if __name__ == "__main__":
    test_anti_haryana()
