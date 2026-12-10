import numpy as np

from suction_sim.geometry import Camera
from suction_sim.robust import associate, stable_frames


def test_learned_axis_absence_changes_only_explicit_hybrid_route():
    depth = np.full((80, 96), .76, dtype=np.float32)
    mask = np.ones(depth.shape, dtype=bool)
    camera = Camera(300., 300., 48., 40.)
    rotation = np.diag([1., -1., -1.])
    shift = [.46, -.11, .69]
    observed = [dict(id=0, bounds_xyxy=[.39, -.19, .54, -.02], in_drop_area=False)]
    candidate = {"uv": [48,40], "learned_axis": None}
    args = [candidate], mask, mask, depth, camera, rotation, shift, observed
    pure, reasons = associate(*args,normal_fallback=False,source="learned")
    assert pure == [] and reasons == {"axis_absent":1}
    hybrid, reasons = associate(*args,normal_fallback=True,source="hybrid")
    assert not reasons and len(hybrid)==1 and hybrid[0]["axis_source"]=="pca"
    np.testing.assert_allclose(hybrid[0]["axis"], [0.,0.,-1.],atol=1e-10)
    candidate["learned_axis"] = {"axis_camera":[0.,0.,-1.]}
    learned, _ = associate(*args,normal_fallback=False,source="learned")
    assert len(learned)==1 and learned[0]["axis_source"]=="pointnet"
    depth[37:44,45:52]=np.nan
    assert associate(*args,normal_fallback=True,source="hybrid")[0]==[]


def test_temporal_selection_returns_only_fresh_geometrically_corroborated_points():
    old = dict(xyz=[.40, -.13, -.08],axis=[0,0,-1])
    close = dict(xyz=[.41, -.13, -.08],axis=[0,0,-1])
    moved = dict(xyz=[.50, -.13, -.08],axis=[0,0,-1])
    opposed = dict(xyz=[.40, -.13, -.08],axis=[0,0,1])
    assert stable_frames([[old]])==[]
    assert stable_frames([[old],[],[close,moved,opposed]])==[close]
    assert stable_frames([[old],[]])==[]
