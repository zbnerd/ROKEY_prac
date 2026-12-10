"""Product RGB-D inference and optional, separately observed robot state."""
from time import perf_counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from ultralytics import YOLO

from ..artifacts import read_manifest
from ..geometry import backproject_depth_code, neighbor_points, neighborhood
from ..models.product import EarlyHead, ROIHeatmap, SurfacePointNet, UNetLite, build, load_axis_ensemble
from ..preprocessing.product import batch, encode_cloud, encode_region, one_model, point_output, points, roi_predictions, warp
from .robot import RobotObservations
from .synthetic_mask import SyntheticTopMask


def predict_axis(depth, intr, pixel, networks, radii, samples=160):
    axes = []
    for radius in radii:
        support = neighbor_points(depth, intr, *pixel, radius=radius)
        encoded = encode_cloud(support[0]) if support is not None else None
        if encoded is not None:
            cloud, valid = encoded
            for net in networks:
                axes.append(one_model(net, cloud[None, :samples], valid[None, :samples]).cpu().numpy()[0])
    if not axes:
        return None
    axes = np.stack(axes)
    eigenvalues, basis = np.linalg.eigh((axes.T @ axes)/len(axes))
    direction = basis[:, -1]
    direction *= np.sign(direction[np.abs(direction).argmax()])
    return dict(axis_camera=direction.tolist(), sign_is_arbitrary=True, ensemble_agreement=float(eigenvalues[-1]),
                radii_px=list(radii))


def predict_axes(depth, intr, pixels, networks, radii, samples):
    """Compute the same PointNet estimates in batches over independently centered patches."""
    grouped = [[] for _ in pixels]
    for radius in radii:
        patches = []
        indices = []
        for index, pixel in enumerate(pixels):
            support = neighbor_points(depth, intr, *pixel, radius=radius)
            patch = encode_cloud(support[0]) if support is not None else None
            if patch is not None:
                patches.append(patch)
                indices.append(index)
        if not patches:
            continue
        clouds, valid = map(np.stack, zip(*patches))
        for model in networks:
            estimates = one_model(model, clouds[:, :samples], valid[:, :samples]).cpu().numpy()
            for index, vector in zip(indices, estimates):
                grouped[index].append(vector)
    axes = []
    for estimates in grouped:
        if not estimates:
            axes.append(None)
            continue
        vectors = np.stack(estimates)
        values, frame = np.linalg.eigh(vectors.T @ vectors / len(vectors))
        direction = frame[:, -1]
        direction *= np.sign(direction[np.abs(direction).argmax()])
        axes.append(dict(axis_camera=direction.tolist(), ensemble_agreement=float(values[-1]),
                         sign_is_arbitrary=True, radii_px=list(radii)))
    return axes


class ProductInference:
    def __init__(self, config, *, classification=True):
        self.config = config
        mask_checkpoint = config.get("phase12_gazebo_mask")
        self.adapted_mask = SyntheticTopMask(mask_checkpoint) if mask_checkpoint else None
        self.detectors = {}
        for key in ("display_segmentation", "point_segmentation"):
            self.detector(config[key])
        state = torch.load(config["point_checkpoint"], map_location="cpu", weights_only=True)
        self.kind, self.size, self.depth_scale = state["kind"], state["size"], state["depth_scale"]
        self.point = (ROIHeatmap() if self.kind == "roi" else EarlyHead(True)).cuda().eval()
        self.point.load_state_dict(state["model"])
        state = torch.load(config["region_checkpoint"], map_location="cpu", weights_only=True)
        self.region = UNetLite(5).cuda().eval()
        self.region.load_state_dict(state["model"])
        self.region_scale = float(state["depth_raw_p95"])
        if config.get("axis_checkpoint"):
            axis = SurfacePointNet(False).eval()
            weights = torch.load(config["axis_checkpoint"], map_location="cpu", weights_only=True)
            axis.load_state_dict(weights["model"])
            self.axis_models = [axis]
            self.radii = weights["radii"]
            self.axis_samples = weights.get("samples", 160)
        else:
            self.axis_models = load_axis_ensemble(config["phase7_axis"])
            self.radii = [23]
            self.axis_samples = 160
        self.classification = config.get("product_categories") if classification else None
        self.roi = None
        if self.classification:
            paths = self.classification["checkpoint"]
            self.detector(paths[0])
            if self.classification["method"] == "localization_roi":
                state = torch.load(paths[1], map_location="cpu", weights_only=True)
                self.names = state["names"]
                self.roi = build(self.names).eval()
                self.roi.load_state_dict(state["model"])
            else:
                self.names = self.detector(paths[0]).names

    def detector(self, path):
        if path not in self.detectors:
            self.detectors[path] = YOLO(path)
        return self.detectors[path]

    @torch.inference_mode()
    def predict(self, rgb, depth, intrinsics, *, diagnostics=False):
        start = perf_counter()
        frame = rgb[:, :, ::-1].copy()
        predicted = {}
        for kind in ("display_segmentation", "point_segmentation"):
            path = self.config[kind]
            if path not in predicted:
                predicted[path] = self.detector(path).predict(frame, imgsz=512, device=0, conf=.25, max_det=50,
                                                               retina_masks=True, verbose=False)[0]
        display = predicted[self.config["display_segmentation"]]
        support = predicted[self.config["point_segmentation"]]
        side = 192
        if support.masks is None:
            mask = np.zeros((1, side, side), dtype=bool)
        else:
            image = support.masks.data.amax(0)[None, None].float()
            mask = F.interpolate(image, size=(side, side), mode="nearest")[:, 0].cpu().numpy() > 0
        sample = {
            "rgb": np.array(Image.fromarray(rgb).resize((side, side), Image.Resampling.BILINEAR))[None],
            "depth": np.array(Image.fromarray(depth).resize((side, side), Image.Resampling.NEAREST))[None],
        }
        uv, region = self.grasp(sample, mask)
        candidates = self.candidates(uv[0], depth, intrinsics, per_candidate_axis=diagnostics)
        first = candidates[0]["uv"] if candidates else None
        plane = neighborhood(depth, intrinsics, *first, 23) if first else None
        axis = (candidates[0].get("learned_axis") if diagnostics else
                predict_axis(depth, intrinsics, first, self.axis_models, self.radii, self.axis_samples)) if first else None
        class_boxes = self.categories(frame, rgb)
        masks = [coordinates.tolist() for coordinates in display.masks.xy] if display.masks is not None else []
        result = dict(instance_polygons=masks, detection_boxes=display.boxes.xyxy.cpu().tolist(),
                      product_categories=class_boxes, suction_region=encode_region(region[0]),
                      candidates=candidates, pixel_candidate=first,
                      candidate_position_camera_depth_code=candidates[0]["camera_depth_code_xyz"] if candidates else None,
                      candidate_surface_normal_camera=plane[0].tolist() if plane else None, learned_axis=axis,
                      success_probability=None, transform_applied=False)
        if diagnostics:
            supports = [xy.tolist() for xy in support.masks.xy] if support.masks is not None else []
            extra = dict(display_instances=len(masks), point_support_instances=len(supports),
                         point_support_polygons=supports,
                         point_support=encode_region(mask[0]), semantic_boxes=len(class_boxes),
                         adapted=None)
            if self.adapted_mask is not None:
                extra["adapted"] = self.adapted_grasp(sample, rgb, depth, intrinsics)
            result["phase12"] = extra
        result["elapsed_ms"] = (perf_counter() - start) * 1000
        return result

    def grasp(self, sample, mask, k=None):
        point_config = self.config.get("point_operating", {})
        transform = warp(mask, point_config.get("padding", .10)) if self.kind == "roi" else None
        ids = np.arange(len(mask))
        with torch.autocast("cuda", dtype=torch.float16):
            sample_input = batch(sample, mask, ids, self.depth_scale, self.size, transform)
            heatmap = point_output(self.point, sample_input, self.kind)
            heat_scale = point_config.get("heat_scale", 1.)
            if heat_scale != 1.:
                size = round(heatmap.shape[-1] * heat_scale)
                heatmap = F.interpolate(heatmap[:, None], size=(size, size), mode="bilinear",
                                        align_corners=False)[:, 0]
            uv = points(heatmap, sample_input[2], k or point_config.get("top_k", 5),
                        transform.cuda() if transform is not None else None,
                        threshold=point_config.get("peak", 0.),
                        separation=point_config.get("separation", 1))
            area_rgb, area_z, area_mask = batch(sample, mask, ids, self.region_scale, 128)
            logits = self.region(torch.cat((area_rgb, area_z), dim=1))
            threshold = self.config.get("region_operating", {}).get("threshold", .50)
            threshold_logit = float(np.log(threshold / (1-threshold)))
            region = logits.ge(threshold_logit) & area_mask[:, 0].gt(0)
        return uv, region.cpu().numpy()

    def candidates(self, uv, depth, intrinsics, *, per_candidate_axis):
        h, w = depth.shape
        candidates = []
        for guess in uv[np.isfinite(uv).all(1)]:
            px = np.clip(guess*[w,h], [0,0], [w-1,h-1]).astype(int).tolist()
            candidates.append(dict(uv=px, camera_depth_code_xyz=backproject_depth_code(depth, px, intrinsics)))
        if per_candidate_axis and candidates:
            axes = predict_axes(depth, intrinsics, [c["uv"] for c in candidates],
                               self.axis_models, self.radii, self.axis_samples)
            for candidate, axis in zip(candidates, axes):
                candidate["learned_axis"] = axis
        return candidates

    def adapted_grasp(self, sample, rgb, depth, intrinsics):
        from scipy import ndimage

        support = self.adapted_mask.predict(rgb, depth)
        labels, count = ndimage.label(support)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        components = [i for i in np.argsort(sizes[1:])[::-1] + 1 if sizes[i] >= 120][:4]
        if not components:
            return dict(instances=0, candidates=[], support=encode_region(support),
                        suction_region=encode_region(np.zeros((128, 128), dtype=bool)))
        size = sample["depth"].shape[-1]
        masks = np.stack([np.asarray(Image.fromarray((labels == i).astype(np.uint8)).resize(
            (size, size), Image.Resampling.NEAREST), dtype=bool) for i in components])
        per_instance = {key: np.repeat(value, len(masks), axis=0) for key, value in sample.items()}
        uv, region = self.grasp(per_instance, masks, k=3)
        picks = self.candidates(uv.reshape(-1, 2), depth, intrinsics, per_candidate_axis=True)
        return dict(instances=len(components), candidates=picks, support=encode_region(support),
                    suction_region=encode_region(region.any(0)))

    def categories(self, frame, rgb):
        class_boxes = []
        if self.classification:
            checkpoint = self.classification["checkpoint"][0]
            proposal = self.detector(checkpoint).predict(frame, imgsz=512, device=0, conf=.001, max_det=100,
                                                         iou=self.classification.get("nms", .7),
                                                         quantize=16, verbose=False)[0]
            confidence = proposal.boxes.conf.cpu().numpy()
            bbox = proposal.boxes.xyxy.cpu().numpy()
            if self.roi is not None:
                ids, confidence = roi_predictions(self.roi, Image.fromarray(rgb), bbox, confidence)
            else:
                ids = proposal.boxes.cls.cpu().numpy().astype(int)
            cutoff = self.classification["confidence"]
            class_confidence = self.classification.get("class_confidence")
            thresholds = np.asarray(class_confidence)[ids] if class_confidence is not None else np.full(len(ids), cutoff)
            class_boxes = [dict(product=self.names[idx], bbox=bounds.tolist(), score=float(score))
                           for idx, bounds, score, threshold in zip(ids, bbox, confidence, thresholds) if score >= threshold]
        return class_boxes


class Observations:
    def __init__(self, manifest: Path):
        self.config = read_manifest(manifest)
        self.product = ProductInference(self.config)
        self.robot = None

    def predict(self, rgb, depth, intrinsics, *, robot_image=None, joints=None, diagnostics=False):
        perception = self.product.predict(rgb, depth, intrinsics, diagnostics=diagnostics)
        robot = None
        if robot_image is not None:
            if self.robot is None:
                self.robot = RobotObservations(self.config["robot_manifest"])
                updated = self.config.get("robot_action_checkpoint")
                if updated:
                    state = torch.load(updated, map_location="cpu", weights_only=True)
                    self.robot.model.fusion.load_state_dict(state["model"])
                    if self.config.get("robot_action_scaler"):
                        import joblib

                        self.robot.model.q_action = joblib.load(self.config["robot_action_scaler"])
            robot = self.robot.predict(robot_image, joints)
        return dict(product_observation=perception, robot_observation=robot,
                    cross_sensor_registration="unverified", product_used_in_robot_forecast=False)
