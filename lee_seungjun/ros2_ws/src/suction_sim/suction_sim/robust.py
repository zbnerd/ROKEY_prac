"""Phase 12 learned candidate ranking, independent axis fallback, and temporal verification."""
from collections import Counter
import math

import numpy as np

from .geometry import outward_axis, surface_patch
from .tabletop import inside_xy


ROUTES = ("ml_ranked_frozen", "ml_adapted", "ml_ranked", "ml_temporal", "ml_hybrid")


def decode_mask(raw):
    h, w = raw["shape"]
    valid = np.zeros(h * w, dtype=bool)
    for start, length in raw["positive_runs"]:
        if not (0 <= start <= start + length <= len(valid)):
            raise ValueError("Mask run outside image")
        valid[start:start+length] = True
    return valid.reshape(h, w)


def value_at(mask, u, v, shape):
    h, w = shape
    return mask[min(mask.shape[0]-1, v*mask.shape[0]//h), min(mask.shape[1]-1, u*mask.shape[1]//w)]


def boundary_distance(mask, u, v, shape):
    h, w = shape
    j, i = u*mask.shape[1]//w, v*mask.shape[0]//h
    di, dj = max(1, 20*mask.shape[0]//h), max(1, 20*mask.shape[1]//w)
    top, left = max(0, i-di), max(0, j-dj)
    yy, xx = np.nonzero(~mask[top:i+di+1, left:j+dj+1])
    return min(20., float(np.hypot((yy+top-i)*h/mask.shape[0],
                                   (xx+left-j)*w/mask.shape[1]).min())) if len(yy) else 20.


def associate(candidates, support, region, depth, camera, rot, shift, objects, *, normal_fallback, source):
    rejects = Counter()
    accepted = []
    for item in candidates:
        u, v = item["uv"]
        if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]
                and value_at(support, u, v, depth.shape)):
            rejects["outside_learned_support"] += 1
            continue
        try:
            p, pca, roughness, valid_fraction = surface_patch(depth, camera, u, v)
        except ValueError as error:
            reason = str(error)
            rejects["nonplanar" if "planar" in reason else "depth_or_border"] += 1
            continue
        p_base = rot @ p + shift
        if not inside_xy(*p_base[:2]) or (rot @ pca)[2] < .87:
            rejects["surface_workspace_or_tilt"] += 1
            continue
        matches = [obj for obj in objects if not obj["in_drop_area"]
                   and obj["bounds_xyxy"][0] - .004 <= p_base[0] <= obj["bounds_xyxy"][2] + .004
                   and obj["bounds_xyxy"][1] - .004 <= p_base[1] <= obj["bounds_xyxy"][3] + .004]
        if len(matches) != 1:
            rejects["instance_association"] += 1
            continue
        learned = item.get("learned_axis")
        selected_axis, axis_source, disagreement = None, "pointnet", None
        if learned is not None:
            try:
                selected_axis = rot @ outward_axis(learned["axis_camera"], pca)
                disagreement = math.degrees(math.acos(np.clip((-rot @ pca) @ selected_axis, -1., 1.)))
            except (KeyError, ValueError, TypeError):
                pass
        if selected_axis is None or selected_axis[2] > -.87:
            if not normal_fallback:
                rejects["axis_absent" if learned is None else "axis_alignment"] += 1
                continue
            selected_axis, axis_source = -rot @ pca, "pca"
        edge = boundary_distance(support, u, v, depth.shape)
        region_vote = float(value_at(region, u, v, depth.shape))
        quality = .45*(edge/20) + .25*region_vote + .20*valid_fraction + .10*math.exp(-roughness/.002)
        accepted.append(dict(uv=[u, v], xyz=p_base.tolist(), axis=selected_axis.tolist(),
                             object_id=matches[0]["id"], source=source, axis_source=axis_source,
                             pca_disagreement_deg=disagreement, score=quality, edge_px=edge,
                             surface_rmse_m=roughness, in_suction_region=bool(region_vote)))
    return accepted, dict(rejects)


def rank(candidates, objects):
    by_group = {obj["id"]: obj for obj in objects}

    def ordering(candidate):
        x, y = by_group[candidate["object_id"]]["center"][:2]
        reach_cost = abs(x - .48) + .25 * abs(y)
        return (reach_cost > .15, -candidate["score"], reach_cost)

    return sorted(candidates, key=ordering)


def routes(product, depth, camera, rot, shift, objects, geometric):
    extra = product["phase12"]
    support = decode_mask(extra["point_support"])
    region = decode_mask(product["suction_region"])
    frozen, frozen_rejects = associate(product["candidates"], support, region, depth, camera, rot, shift,
                                       objects, normal_fallback=False, source="frozen_heatmap_ranked")
    adapted = extra.get("adapted")
    learned, merged, adapted_rejects, hybrid_rejects = [], [], {}, {}
    if adapted:
        support = decode_mask(adapted["support"])
        region = decode_mask(adapted["suction_region"])
        learned, adapted_rejects = associate(adapted["candidates"], support, region, depth, camera, rot,
                                              shift, objects, normal_fallback=False,
                                              source="adapted_heatmap")
        merged, hybrid_rejects = associate(adapted["candidates"], support, region, depth, camera, rot,
                                            shift, objects, normal_fallback=True,
                                            source="hybrid_heatmap")
    out = dict(ml_ranked_frozen=rank(frozen, objects), ml_adapted=learned,
               ml_ranked=rank(learned, objects), ml_temporal=rank(learned, objects),
               ml_hybrid=rank(merged, objects))
    seen = {obj["id"]: obj for obj in objects}
    out["ml_hybrid"].extend(dict(c, source="hybrid_geometry_candidate", axis_source="pca")
                            for c in geometric if not seen[c["object_id"]]["in_drop_area"])
    metrics = dict(semantic_boxes=extra["semantic_boxes"], display_instances=extra["display_instances"],
                   frozen_support_instances=extra["point_support_instances"],
                   adapted_instances=adapted["instances"] if adapted else 0,
                   frozen_heatmap=len(product["candidates"]),
                   frozen_axes=sum(bool(c.get("learned_axis")) for c in product["candidates"]),
                   adapted_heatmap=len(adapted["candidates"]) if adapted else 0,
                   adapted_axes=sum(bool(c.get("learned_axis")) for c in adapted["candidates"]) if adapted else 0,
                   frozen_rejects=frozen_rejects, adapted_rejects=adapted_rejects,
                   hybrid_rejects=hybrid_rejects)
    return out, metrics


def stable_frames(frames, *, distance=.018, cosine=.95):
    """Return fresh candidates with a supporting point in a separate frame."""
    if len(frames) < 2:
        return []
    last = frames[-1]
    earlier = [candidate for frame in frames[:-1] for candidate in frame]
    return [c for c in last if any(
        math.dist(c["xyz"], prior["xyz"]) <= distance
        and np.dot(c["axis"], prior["axis"]) >= cosine for prior in earlier)]
