import urllib.request
import json

def test():
    print("=== Testing Deep Hierarchy Pipeline ===")
    # 1. States
    r1 = json.loads(urllib.request.urlopen("http://localhost:8000/api/states").read())
    print("1. States count:", len(r1.get("features", [])))

    # 2. Districts of HR
    r2 = json.loads(urllib.request.urlopen("http://localhost:8000/api/states/HR/districts").read())
    print("2. HR Districts count:", len(r2.get("features", [])))

    # 3. Tehsils of Karnal
    r3 = json.loads(urllib.request.urlopen("http://localhost:8000/api/districts/KARNAL/tehsils?state_code=HR").read())
    tehsils = [f["properties"].get("tehsil_name") for f in r3.get("features", [])]
    print(f"3. Karnal Tehsils count: {len(tehsils)} -> Sample: {tehsils[:6]}")

    # 4. Villages of TEH_KARNAL
    r4 = json.loads(urllib.request.urlopen("http://localhost:8000/api/tehsils/TEH_KARNAL/villages").read())
    villages = [f["properties"].get("village_name") for f in r4.get("features", [])]
    print(f"4. TEH_KARNAL Villages count: {len(villages)} -> Sample: {villages[:6]}")

    # 5. Field Segmentation on Kunjpura Village Bbox
    bbox_str = "76.968,29.695,76.995,29.720"
    req5 = urllib.request.Request(
        "http://localhost:8000/api/segment-village",
        data=json.dumps({"bbox": bbox_str}).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    r5 = json.loads(urllib.request.urlopen(req5).read())
    parcels = r5.get("features", [])
    avg_ha = sum(p["properties"].get("area_ha", 0) for p in parcels) / max(1, len(parcels))
    print(f"5. SAM 2 Batch Segmentation: {len(parcels)} field parcels delineated (Avg size: {avg_ha:.2f} ha)")
    sample_p = parcels[0]["properties"]
    print(f"   Sample Parcel: {sample_p['parcel_id']} ({sample_p['khasra_no']}) - {sample_p['area_ha']} ha ({sample_p['area_acres']} ac) - Soil: {sample_p['soil_class']}")

    # 6. CatBoost Inference on clicked parcel
    sample_bbox = [
        parcels[0]["geometry"]["coordinates"][0][0][0],
        parcels[0]["geometry"]["coordinates"][0][0][1],
        parcels[0]["geometry"]["coordinates"][0][2][0],
        parcels[0]["geometry"]["coordinates"][0][2][1],
    ]
    req6 = urllib.request.Request(
        "http://localhost:8000/api/classify-field",
        data=json.dumps({"field_bbox": sample_bbox, "year": 2024}).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    r6 = json.loads(urllib.request.urlopen(req6).read())
    print(f"6. CatBoost Crop Classification: Predicted = {r6.get('class').upper()} (Confidence: {r6.get('confidence')*100:.1f}%)")
    print("   Probabilities:", {k: f"{v*100:.1f}%" for k, v in r6.get("probabilities", {}).items()})
    print("   Physical Sensor Features Extracted:", len(r6.get("features", {})))
    print("=== Pipeline Test PASSED! ===")

if __name__ == "__main__":
    test()
