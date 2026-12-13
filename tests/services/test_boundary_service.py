"""Boundary hierarchy checks (offline; Overpass is stubbed)."""
import pytest
from shapely.geometry import shape

from backend.services.boundary_service import BoundaryService


@pytest.fixture(scope="module")
def svc():
    return BoundaryService()


def test_states_and_codes(svc):
    feats = svc.get_states()["features"]
    codes = {f["properties"]["state_code"] for f in feats}
    assert len(feats) == 36
    assert {"TS", "AP", "LA", "JK", "RJ"} <= codes          # Telangana / Ladakh are separate


def test_districts_nest_in_state(svc):
    rj_state = next(shape(f["geometry"]) for f in svc.get_states()["features"]
                    if f["properties"]["state_code"] == "RJ")
    dists = svc.get_districts("RJ")["features"]
    assert len(dists) == 33
    assert svc.get_districts("rajasthan")["features"] == dists
    for f in dists:
        g = shape(f["geometry"])
        assert g.difference(rj_state).area / g.area < 0.02, f["properties"]["NAME_2"]


def test_tehsils_belong_to_district(svc):
    fc = svc.get_tehsils("NAGAUR", "RJ")
    names = {f["properties"]["tehsil_name"] for f in fc["features"]}
    assert "Jayal" in names and len(names) == 13
    karnal = {f["properties"]["tehsil_name"] for f in svc.get_tehsils("KARNAL", "HR")["features"]}
    assert "Panipat" not in karnal and "Karnal" in karnal  # border slivers of neighbours are not listed


def test_unknown_district_is_an_error_not_whole_state(svc):
    fc = svc.get_tehsils("NO_SUCH_DISTRICT", "RJ")
    assert fc["features"] == [] and "error" in fc["metadata"]


def test_villages_voronoi_from_osm_points(svc, monkeypatch):
    area, _, _ = svc._tehsil_area("TEH_RJ_JAYAL", "NAGAUR", "RJ")
    minx, miny, maxx, maxy = area.bounds
    pts = []
    k = 0
    for i in range(1, 6):
        for j in range(1, 6):
            k += 1
            pts.append({"type": "node", "id": k, "lon": minx + (maxx - minx) * i / 6,
                        "lat": miny + (maxy - miny) * j / 6,
                        "tags": {"place": "village", "name": f"V{k}", "population": "1,234"}})
    monkeypatch.setattr(svc, "_overpass", lambda a: ({"elements": pts}, "stub"))
    fc = svc.get_villages(tehsil_code="TEH_RJ_JAYAL", district_code="NAGAUR", state_code="RJ")
    feats = fc["features"]
    assert fc["metadata"]["boundary_type"] == "approximate_voronoi"
    assert 5 <= len(feats) <= 25
    union_area = sum(shape(f["geometry"]).area for f in feats)
    assert union_area <= area.area * 1.001                       # cells never leave the tehsil
    for f in feats:
        assert shape(f["geometry"]).buffer(1e-9).contains(shape({"type": "Point", "coordinates": f["properties"]["village_point"]}))
        assert f["properties"]["population"] == 1234


def test_villages_overpass_down_gives_clear_error(svc, monkeypatch):
    monkeypatch.setattr(svc, "_overpass", lambda a: (None, None))
    fc = svc.get_villages(tehsil_code="TEH_RJ_JAYAL", state_code="RJ")
    assert fc["features"] == [] and "unreachable" in fc["metadata"]["error"]
