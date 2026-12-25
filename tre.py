"""Physical-coordinate 3D landmark TRE; research software, version 1.0.0.

Run ``python tre.py --help``. Only NumPy is needed for the compute command.
The other commands import pydicom as needed. No image registration is performed.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

__version__ = "1.0.0"
FLIP = np.diag([-1.0, -1.0, 1.0])


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def vector(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("A point must contain three finite physical coordinates")
    return a


def to_lps(point, system):
    if system not in ("LPS", "RAS"):
        raise ValueError("Coordinate system must be explicitly LPS or RAS")
    return vector(point) if system == "LPS" else FLIP @ vector(point)


def rigid_matrix(value, tolerance=1e-3):
    """Validate, but do not fit or orthogonalize, a modeling transform."""
    t = np.asarray(value, dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError("Transform must be a finite 4-by-4 matrix")
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError("Invalid homogeneous last row")
    r = t[:3, :3]
    if np.max(np.abs(r.T @ r - np.eye(3))) > tolerance:
        raise ValueError("Expected a rigid rotation (scaling/shear not supported)")
    if abs(np.linalg.det(r) - 1) > tolerance:
        raise ValueError("Expected a proper rotation with determinant +1")
    return t


def compute_tre(points, transforms):
    """Compute one patient's, one reader's paired landmark distances.

    p and q are original physical coordinates. The matrix maps ORIGINAL moving
    points to the fixed frame. It is a modeling transform, not an ITK resampling
    transform. RAS/LPS declarations must agree; no implicit conversion is made.
    Geometry verification is a caller declaration, not clinical validation.
    """
    system = points.get("coordinate_system")
    if system not in ("LPS", "RAS") or transforms.get("coordinate_system") != system:
        raise ValueError("Points and transforms must declare the same LPS/RAS system")
    if points.get("units") != "mm" or transforms.get("units") != "mm":
        raise ValueError("All physical coordinates and transforms must use mm")
    if transforms.get("direction") != "MRCP_to_CBCT":
        raise ValueError("Transform direction must be explicitly MRCP_to_CBCT")
    verified = points.get("geometry_verified", {})
    if not all(verified.get(side) is True for side in ("moving", "fixed")):
        raise ValueError("Both source geometries must be verified before computing TRE")
    if points.get("coordinate_space") != "original_physical":
        raise ValueError("Use original physical coordinates, not already transformed points")
    pairs = points.get("pairs", [])
    ids = [p.get("id") for p in pairs]
    if not ids or any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError("Supply nonempty landmark pairs with nonempty string IDs")
    if len(ids) != len(set(ids)):
        raise ValueError("Landmark IDs must be unique")
    ts = {name: rigid_matrix(t) for name, t in transforms.get("transforms", {}).items()}
    if not ts:
        raise ValueError("No transforms supplied")
    rows = []
    for pair in pairs:
        p, q = vector(pair["moving_mm"]), vector(pair["fixed_mm"])
        for method, t in ts.items():
            predicted = (t @ np.r_[p, 1.0])[:3]
            residual = predicted - q
            rows.append({"id": pair["id"], "method": method,
                         "moving_original_mm": p.tolist(), "fixed_reference_mm": q.tolist(),
                         "predicted_mm": predicted.tolist(), "residual_mm": residual.tolist(),
                         "TRE_mm": float(np.linalg.norm(residual))})
    summary = {}
    for method in ts:
        x = np.array([r["TRE_mm"] for r in rows if r["method"] == method])
        summary[method] = {"n_landmarks": len(x), "mean_mm": float(x.mean()),
                           "median_mm": float(np.median(x)), "min_mm": float(x.min()),
                           "max_mm": float(x.max()), "RMS_mm": float(np.sqrt(np.mean(x*x))),
                           "sample_SD_mm": float(x.std(ddof=1)) if len(x) > 1 else None}
    return {"software_version": __version__, "case_id": points.get("case_id", "unspecified"),
            "reader_id": points.get("reader_id", "unspecified"), "coordinate_system": system,
            "units": "mm", "landmark_review_status": points.get("landmark_review_status", "not_specified"),
            "results": rows, "summary": summary}


def read_markups(path, label):
    """Read one defined Slicer point; convert its stored coordinates to LPS.

    Standalone JSON does NOT establish absence of parent transforms or prove
    image identity. associatedNodeID is deliberately not used as an identifier.
    """
    matches = []
    for item in load_json(path).get("markups", []):
        if item.get("coordinateUnits") != "mm":
            raise ValueError("Markups must explicitly use mm")
        for cp in item.get("controlPoints", []):
            if cp.get("label") == label:
                if cp.get("positionStatus") != "defined":
                    raise ValueError("Landmark is not defined")
                matches.append(to_lps(cp["position"], item.get("coordinateSystem")))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one defined point with label {label!r}")
    return matches[0]


def prepare_points(manifest, base):
    pairs = []
    for pair in manifest["pairs"]:
        row = {"id": pair["id"]}
        for side, output in [("moving", "moving_mm"), ("fixed", "fixed_mm")]:
            ref = pair[side]
            row[output] = read_markups(base / ref["file"], ref["label"]).tolist()
        pairs.append(row)
    return {"target": manifest.get("target"), "case_id": manifest.get("case_id", "unspecified"),
            "reader_id": manifest.get("reader_id", "unspecified"),
            "coordinate_system": "LPS", "units": "mm", "coordinate_space": "original_physical",
            "geometry_verified": manifest.get("geometry_verified", {"moving": False, "fixed": False}),
            "landmark_review_status": manifest.get("landmark_review_status", "not_specified"),
            "pairs": pairs}


def read_series(directory):
    """Read one single-frame, parallel, monochrome DICOM volume (headers only).

    Sort by dot(ImagePositionPatient, slice normal), NEVER by filename or
    InstanceNumber. Mixed series, orientations and duplicate positions fail.
    """
    import pydicom
    from pydicom.errors import InvalidDicomError
    datasets = []
    for path in sorted(Path(directory).rglob("*")):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except InvalidDicomError:
            continue
        if not all(hasattr(ds, k) for k in ("Rows", "Columns", "ImagePositionPatient", "ImageOrientationPatient")):
            continue
        if int(ds.get("NumberOfFrames", 1)) != 1 or int(ds.get("SamplesPerPixel", 1)) != 1:
            raise ValueError("Only single-frame monochrome image series are supported")
        datasets.append((path, ds))
    if len(datasets) < 2:
        raise ValueError("Need at least two DICOM image slices")
    ds = datasets[0][1]
    orientation = np.array(ds.ImageOrientationPatient, dtype=float)
    if orientation.shape != (6,):
        raise ValueError("Invalid image orientation")
    a, b = orientation[:3], orientation[3:]
    normal = np.cross(a, b)
    if abs(np.linalg.norm(a)-1) > 1e-3 or abs(np.linalg.norm(b)-1) > 1e-3 or abs(a @ b) > 1e-3:
        raise ValueError("Nonorthogonal DICOM image orientation")
    normal = normal / np.linalg.norm(normal)
    for _, x in datasets:
        for key in ("SeriesInstanceUID", "FrameOfReferenceUID", "Rows", "Columns"):
            if x.get(key) != ds.get(key):
                raise ValueError("Mixed series/frame/size in input directory")
        if not np.allclose(x.ImageOrientationPatient, orientation, atol=1e-6, rtol=0):
            raise ValueError("Varying image orientations are unsupported")
        if not np.allclose(x.PixelSpacing, ds.PixelSpacing, atol=1e-6, rtol=0):
            raise ValueError("Varying pixel spacing is unsupported")
    datasets.sort(key=lambda x: float(vector(x[1].ImagePositionPatient) @ normal))
    positions = np.array([x.ImagePositionPatient for _, x in datasets], dtype=float)
    if np.any(np.diff(positions @ normal) <= 1e-5):
        raise ValueError("Duplicate or invalid slice positions")
    uids = [str(x.SOPInstanceUID) for _, x in datasets]
    if len(set(uids)) != len(uids):
        raise ValueError("Duplicate SOP instances")
    return {"paths": [p for p, _ in datasets], "positions": positions,
            "orientation": orientation, "spacing_rc": np.array(ds.PixelSpacing, dtype=float),
            "shape": (len(datasets), int(ds.Rows), int(ds.Columns)),
            "frame_uid": str(ds.FrameOfReferenceUID), "sop_uids": set(uids)}


def reg_to_registered(ds, series):
    items = [x for x in ds.RegistrationSequence
             if str(x.get("FrameOfReferenceUID", "")) == series["frame_uid"]]
    if len(items) != 1:
        raise ValueError("REG does not uniquely identify this source frame")
    item = items[0]
    refs = {str(x.ReferencedSOPInstanceUID) for x in item.get("ReferencedImageSequence", [])}
    if refs != series["sop_uids"]:
        raise ValueError("REG referenced image set differs from input series")
    registrations = item.MatrixRegistrationSequence
    if len(registrations) != 1 or len(registrations[0].MatrixSequence) != 1:
        raise ValueError("This release supports one matrix per source frame; composite REG is rejected")
    matrix = registrations[0].MatrixSequence[0]
    if matrix.FrameOfReferenceTransformationMatrixType != "RIGID":
        raise ValueError("Only RIGID registrations are supported")
    t = np.array(matrix.FrameOfReferenceTransformationMatrix, dtype=float).reshape(4, 4)
    w = float(t[3, 3])
    if not np.isfinite(t).all() or abs(w-1) > 1e-3 or np.max(np.abs(t[3, :3])) > 1e-9:
        raise ValueError("Invalid REG homogeneous representation")
    # Preserve projective equivalence of rounded homogeneous matrices. No SVD
    # fitting is used. 
    return t, w


def extract_transforms(moving, fixed, registrations):
    import pydicom
    matrices, audit = {}, {}
    for method, path in registrations.items():
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        if str(ds.SOPClassUID) != "1.2.840.10008.5.1.4.1.1.66.1":
            raise ValueError("Expected DICOM Spatial Registration Storage")
        m, wm = reg_to_registered(ds, moving)
        f, wf = reg_to_registered(ds, fixed)
        t = np.linalg.solve(f, m)
        t = t / t[3, 3]
        rigid_matrix(t)
        matrices[method] = t.tolist()
        audit[method] = {"moving_image_set_match": True, "fixed_image_set_match": True,
                         "moving_count": len(moving["paths"]), "fixed_count": len(fixed["paths"]),
                         "raw_moving_homogeneous_w": wm, "raw_fixed_homogeneous_w": wf,
                         "determinant": float(np.linalg.det(t[:3, :3])),
                         "orthogonality_max_error": float(np.max(np.abs(t[:3, :3].T @ t[:3, :3] - np.eye(3))))}
    return {"coordinate_system": "LPS", "units": "mm", "direction": "MRCP_to_CBCT",
            "transforms": matrices, "extraction_audit": audit}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("compute", help="Compute TRE from original physical point pairs")
    p.add_argument("--points", required=True)
    p.add_argument("--transforms", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("prepare", help="Convert explicitly paired Slicer Markups to LPS points")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("extract-reg", help="Extract and verify two DICOM rigid REG transforms")
    p.add_argument("--mrcp-dir", required=True)
    p.add_argument("--cbct-dir", required=True)
    p.add_argument("--fhh-reg", required=True)
    p.add_argument("--t12-reg", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "compute":
        result = compute_tre(load_json(args.points), load_json(args.transforms))
    elif args.command == "prepare":
        manifest_path = Path(args.manifest)
        result = prepare_points(load_json(manifest_path), manifest_path.parent)
    elif args.command == "extract-reg":
        result = extract_transforms(read_series(args.mrcp_dir), read_series(args.cbct_dir),
                                    {"FHH": args.fhh_reg, "T12": args.t12_reg})
    save_json(args.output, result)
    print(f"Saved {args.command} output")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError) as exc:
        sys.exit(f"Input validation failed: {exc}")


