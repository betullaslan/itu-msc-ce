from campus_wifi.coverage import build_coverage


def test_distance_is_inclusive_and_not_rounded():
    instance = {
        "radius": 5,
        "demand_points": [{"id": "D", "x": 0, "y": 0}],
        "candidate_aps": [
            {"id": "on", "x": 3, "y": 4},
            {"id": "outside", "x": 3, "y": 4.0000000001},
            {"id": "inside", "x": 0, "y": 4},
        ],
    }
    assert build_coverage(instance) == {"D": {"on", "inside"}}
