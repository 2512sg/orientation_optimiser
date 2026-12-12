"""
predict_and_export.py
────────────────────────
The actual "production" use of the trained model: run ANY new STL file
through this and get the SAME KIND of output Trial.py itself produces
(ground-contact check, exported oriented STL) — but with the expensive
200-candidate raycast search replaced by an instant ML prediction.

WHAT THIS DOES, STEP BY STEP
-------------------------------
1. Loads the mesh (Trial.py's own load_model — identical to normal use).
2. Runs the CHEAP, non-raycasting geometry steps exactly as Trial.py's
   main() does: label_faces, cluster_flat_faces, compute_surface_properties,
   score_for_metal_printing — this finds the "detected flat surface"
   candidate, same as normal.
3. THE REPLACED STEP: instead of Trial.py's find_best_orientation()
   raycasting 200 directions, the trained model scores 200 candidate
   directions INSTANTLY (feature extraction + model.predict(), no
   raycasting) to pick the search candidate.
4. Same final decision logic as Trial.py's export_overhang_comparison:
   as-loaded / detected flat surface / ML-picked direction / top
   flat-groups are compared using the real (but now single-intersector,
   cheap) _fast_score_orientation, and the genuine winner is picked.
5. The WINNING direction gets the exact same real treatment Trial.py
   gives it: _evaluate_orientation() actually rotates the mesh,
   analyze_ground_contact() runs for real, and the result is exported
   as an STL — this is real geometry, not a prediction, for whichever
   single orientation actually wins.

So the ML model only ever replaces the "which directions are worth
raycasting in the first place" step — the final answer you get is
always verified with real raycasting on the winning candidate, never
just trusted blindly from the model.

USAGE
-----
    python predict_and_export.py --analyzer-path Trial.py \
        --model orientation_scorer.json --file new_part.stl \
        --out-dir ./oriented_output
"""

import argparse
import importlib.util
import os
import time

import numpy as np
import trimesh


ANGLE_BIN_EDGES = np.array([0, 15, 30, 45, 60, 80, 100, 120, 135, 150, 165, 180])


def golden_spiral_directions(n: int) -> np.ndarray:
    golden = np.pi * (3.0 - np.sqrt(5.0))
    idx = np.arange(n)
    y = 1.0 - (idx / max(n - 1, 1)) * 2.0
    r = np.sqrt(np.maximum(1.0 - y ** 2, 0.0))
    theta = golden * idx
    return np.column_stack([np.cos(theta) * r, np.sin(theta) * r, y])


def extract_features(pc: dict, d: np.ndarray, overhang_angle_deg: float = 45.0) -> np.ndarray:
    V, faces = pc["vertices"], pc["faces"]
    normals  = pc["face_normals"]
    areas    = pc["face_areas"]
    diag     = pc["bbox_diag"]
    com      = pc["com"]
    total_area = pc["total_area"]

    d = d / np.linalg.norm(d)
    dots = np.clip(normals @ d, -1.0, 1.0)
    ang_deg = np.degrees(np.arccos(dots))

    hist, _ = np.histogram(ang_deg, bins=ANGLE_BIN_EDGES, weights=areas)
    hist_frac = hist / total_area

    z = -(V @ d)
    zmin = float(z.min())
    z_shift = z - zmin
    build_height = float(z_shift.max())
    height_norm = build_height / max(diag, 1e-6)

    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, ref); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    basis = np.column_stack([u, v])
    xy = V @ basis

    footprint_area = (xy[:, 0].max() - xy[:, 0].min()) * (xy[:, 1].max() - xy[:, 1].min())
    footprint_frac_diag2 = footprint_area / max(diag ** 2, 1e-6)
    aspect_footprint_h2 = footprint_area / max(build_height ** 2, 1e-6)

    com_z = -(com @ d) - zmin
    com_height_frac = com_z / max(build_height, 1e-6)
    com_xy = com @ basis
    footprint_center = xy.mean(axis=0)
    lateral_com_frac = float(np.linalg.norm(com_xy - footprint_center)) / max(np.sqrt(footprint_area), 1e-6)

    near_tol = max(diag * 0.01, 0.5)
    face_zmin = z_shift[faces].min(axis=1)
    near_mask = face_zmin < near_tol
    near_ground_area_frac = float(areas[near_mask].sum() / total_area)
    downward_near_ground_frac = float(areas[near_mask & (dots > 0.3)].sum() / total_area)

    upward_area_frac = float(areas[ang_deg > (180.0 - overhang_angle_deg)].sum() / total_area)
    overhang_angle_area_frac = float(areas[ang_deg < overhang_angle_deg].sum() / total_area)

    return np.concatenate([
        hist_frac,
        [height_norm, footprint_frac_diag2, aspect_footprint_h2,
         com_height_frac, lateral_com_frac, near_ground_area_frac,
         downward_near_ground_frac, upward_area_frac, overhang_angle_area_frac],
    ])


def load_ml_model(path: str):
    if path.endswith(".json"):
        from xgboost import XGBRegressor
        model = XGBRegressor()
        model.load_model(path)
        return model
    import joblib
    return joblib.load(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyzer-path", default="Trial.py")
    ap.add_argument("--model", default="orientation_scorer.json")
    ap.add_argument("--file", required=True)
    ap.add_argument("--out-dir", default="./oriented_output")
    ap.add_argument("--n-candidates", type=int, default=200)
    ap.add_argument("--overhang-angle-deg", type=float, default=45.0)
    ap.add_argument("--no-viewer", action="store_true",
                    help="Skip opening the interactive trimesh window (still exports the STL)")
    ap.add_argument("--screenshot", default=None,
                    help="Optional path to save a PNG of the comparison scene instead of/as well as showing it")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("surface_analyzer", args.analyzer_path)
    sa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sa)

    ml_model = load_ml_model(args.model)

    mesh = sa.load_model(args.file)
    pc = sa._precompute_orientation_data(mesh)
    ref_scale = float(np.linalg.norm(mesh.bounding_box.extents))
    std_down = np.array([0.0, 0.0, -1.0])

    # ── Cheap, non-raycasting geometry steps — identical to Trial.py's main() ──
    labels, adj = sa.label_faces(mesh, sa.FLATNESS_ANGLE_DEG, sa.CURVE_ANGLE_DEG)
    flat_surfaces = sa.cluster_flat_faces(mesh, labels, sa.FLATNESS_ANGLE_DEG, adj=adj)
    curved_regions = sa.flood_fill_curved(mesh, labels, adj, sa.MIN_CURVE_FACES)
    all_surfaces = sa.compute_surface_properties(mesh, flat_surfaces + curved_regions)
    all_surfaces = sa.score_for_metal_printing(mesh, all_surfaces)
    flat_ranked = [s for s in all_surfaces if s["type"] == "flat"]
    selected = next((s for s in flat_ranked if s.get("rank") == 1), None)

    # ── THE REPLACED STEP: instant ML prediction instead of 200-candidate raycasting ──
    t0 = time.perf_counter()
    dirs = golden_spiral_directions(args.n_candidates)
    feats = np.array([extract_features(pc, d, args.overhang_angle_deg) for d in dirs])
    predicted_scores = ml_model.predict(feats)
    ml_dir = dirs[int(np.argmax(predicted_scores))]
    ml_dir = ml_dir / np.linalg.norm(ml_dir)
    ml_time = time.perf_counter() - t0
    print(f"ML search-candidate picked in {ml_time*1000:.1f}ms "
          f"(vs. Trial.py's normal ~seconds-to-minutes raycast search)")

    # ── Same final decision as Trial.py's export_overhang_comparison:
    #    compare the real candidates with the shared-intersector fast
    #    scorer, then do ONE real rotation for the actual winner ──
    candidates = {"as-loaded orientation": std_down, "ML-predicted direction": ml_dir}
    if selected is not None:
        candidates["detected flat surface"] = selected["normal"] / np.linalg.norm(selected["normal"])
    groups = sa._group_flat_surfaces_by_normal(flat_surfaces) if flat_surfaces else []
    seen_normals = []
    for g in sorted(groups, key=lambda x: -x["total_area"])[:4]:
        n = g["normal"] / np.linalg.norm(g["normal"])
        if not any(np.allclose(n, s, atol=1e-3) for s in seen_normals):
            candidates[f"flat-group ({g['total_area']:.0f}mm²)"] = n
            seen_normals.append(n)

    best_label, best_score, best_has_base, best_dir = "as-loaded orientation", -1e30, False, std_down
    print(f"\n{'label':32s} {'score':>9s} {'overhang%':>10s} {'has_base':>9s}")
    for label, direction in candidates.items():
        pct, has_base, score = sa._fast_score_orientation(pc, direction, args.overhang_angle_deg, ref_scale)
        better = (has_base and not best_has_base) or (has_base == best_has_base and score > best_score)
        marker = "  <-- winner" if better else ""
        if better:
            best_label, best_score, best_has_base, best_dir = label, score, has_base, direction
        print(f"{label:32s} {score:9.3f} {pct:10.2f} {str(has_base):>9s}{marker}")

    # ── "Before" — always computed, exactly like Trial.py's own
    # export_overhang_comparison(), so the viewer has a real left-hand
    # panel to compare against even when the winner IS the as-loaded pose ──
    mesh_before = mesh.copy()
    c = mesh_before.centroid
    mesh_before.apply_translation([-c[0], -c[1], -mesh_before.bounds[0][2]])
    before = sa.detect_overhangs(mesh_before, std_down, args.overhang_angle_deg)

    # ── Real rotation + real ground-contact check for the actual winner ──
    optimised = best_label != "as-loaded orientation"
    if optimised:
        mesh_after, after = sa._evaluate_orientation(mesh, best_dir, std_down, args.overhang_angle_deg)
    else:
        mesh_after, after = mesh_before, before
    gc_after = sa.analyze_ground_contact(mesh_after)

    os.makedirs(args.out_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.file))[0]
    out_path = os.path.join(args.out_dir, f"{base_name}_oriented.stl")
    mesh_after.export(out_path)

    improvement = before["overhang_pct"] - after["overhang_pct"]

    print(f"\n{'─'*55}")
    print(f"  FINAL RESULT")
    print(f"{'─'*55}")
    print(f"  Winning orientation : {best_label}")
    print(f"  Overhang% (before)  : {before['overhang_pct']:.2f}")
    print(f"  Overhang% (after)   : {after['overhang_pct']:.2f}")
    print(f"  Has real base       : {gc_after['has_real_base']}")
    print(f"  Exported STL        : {out_path}")
    print(f"  Total time          : {ml_time*1000:.1f}ms for search + real geometry for the winner")

    # ── Build the SAME colored side-by-side scene Trial.py's
    # export_overhang_comparison() builds — reusing its exact helper
    # functions (_color_mesh, _make_ground_plane, _make_down_arrow) via the
    # already-imported analyzer module `sa`, so the ML path produces a
    # visually identical viewer, not a re-implementation of it. ──
    if not args.no_viewer or args.screenshot:
        show_orientation_comparison(
            sa, mesh_before, before, mesh_after, after, gc_after,
            optimised=optimised, best_label=best_label, improvement=improvement,
            show=not args.no_viewer, screenshot_path=args.screenshot,
        )


def show_orientation_comparison(sa, mesh_before, before, mesh_after, after, gc_after,
                                optimised, best_label, improvement,
                                show=True, screenshot_path=None):
    """Same visualization Trial.py's export_overhang_comparison() builds
    (blue=base / red=overhang / green=safe, grey build plate, red down
    arrow, before on the left / after on the right) — just fed the ML
    pipeline's before/after meshes instead of the raycast-search ones."""

    gap    = max(mesh_before.bounding_box.extents[0],
                 mesh_after.bounding_box.extents[0]) * 0.6
    offset = max(mesh_before.bounding_box.extents[0],
                 mesh_after.bounding_box.extents[0]) + gap

    colored_before = sa._color_mesh(mesh_before, before["mask"])
    colored_after  = sa._color_mesh(mesh_after,  after["mask"])
    T_offset = np.eye(4); T_offset[0, 3] = offset
    colored_after.apply_transform(T_offset)

    plate_before = sa._make_ground_plane(mesh_before, offset_x=0)
    plate_after  = sa._make_ground_plane(mesh_after,  offset_x=offset)
    arrow_before = sa._make_down_arrow(mesh_before, offset_x=0)
    arrow_after  = sa._make_down_arrow(mesh_after,  offset_x=offset)

    print(f"\n  {'─'*55}")
    print(f"  OVERHANG COMPARISON — interactive 3D viewer")
    print(f"  {'─'*55}")
    print(f"\n  WHAT YOU WILL SEE:")
    print(f"    LEFT  model = BEFORE (as-loaded, raw orientation)")
    if optimised:
        print(f"    RIGHT model = AFTER  (ML-picked — {improvement:.1f}% less overhang, via {best_label})")
    else:
        print(f"    RIGHT model = SAME   (as-loaded was already the winner)")
    print(f"\n  COLOR KEY:")
    print(f"    BLUE  = base — genuine physical contact with the plate")
    print(f"    RED   = overhang — needs support during printing")
    print(f"    GREEN = safe — self-supporting, no support needed")
    if not gc_after["has_real_base"]:
        n_blobs = len(gc_after["blobs"])
        print(f"\n  ⚠ NO REAL FLAT BASE in the final orientation — resting on "
              f"{n_blobs} point/edge contact location(s).")

    scene = trimesh.Scene([
        colored_before, plate_before, arrow_before,
        colored_after,  plate_after,  arrow_after,
    ])
    scene.set_camera()
    scene_scale = max(float(np.linalg.norm(scene.extents)), 1.0)
    scene.camera.z_near = max(scene_scale * 0.001, 1e-3)
    scene.camera.z_far  = scene_scale * 10.0

    if screenshot_path:
        try:
            png = scene.save_image(resolution=(1600, 900))
            with open(screenshot_path, "wb") as f:
                f.write(png)
            print(f"\n  Saved screenshot to {screenshot_path}")
        except Exception as e:
            print(f"\n  Could not save screenshot ({e}) — "
                  f"this usually means no display/GL context is available "
                  f"(e.g. running over SSH without a virtual display).")

    if show:
        print(f"\n  Opening viewer … (close the window to continue)")
        scene.show()


if __name__ == "__main__":
    main()