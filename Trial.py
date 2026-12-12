import trimesh
import numpy as np
from scipy.spatial import ConvexHull
from collections import defaultdict
import sys
import os


# ─────────────────────────────────────────────
#  CONFIGURATION — tweak these if needed
# ─────────────────────────────────────────────
FLATNESS_ANGLE_DEG = 5.0    # faces within ±5° of a plane are "flat"
CURVE_ANGLE_DEG    = 20.0   # kept for API compatibility (not used in labelling)
MIN_FACE_CLUSTER   = 2      # minimum faces to form a flat surface group
MIN_CURVE_FACES    = 4      # minimum faces to report a curved region
SUPPORT_PENALTY_W  = 0.40
FOOTPRINT_AREA_W   = 0.30
SURFACE_QUALITY_W  = 0.15
HEIGHT_W           = 0.10
STABILITY_W        = 0.05


# ─────────────────────────────────────────────
#  STEP 1 — Load model
# ─────────────────────────────────────────────
def load_model(filepath: str) -> trimesh.Trimesh:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")

    mesh = trimesh.load(filepath, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Could not load a valid triangle mesh.")

    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fix_winding(mesh)

    print(f"\n{'─'*55}")
    print(f"  Model loaded : {os.path.basename(filepath)}")
    print(f"  Faces        : {len(mesh.faces):,}")
    print(f"  Vertices     : {len(mesh.vertices):,}")
    print(f"  Watertight   : {mesh.is_watertight}")
    bx, by, bz = mesh.bounding_box.extents
    print(f"  Bounding box : {bx:.2f} × {by:.2f} × {bz:.2f} mm")
    print(f"{'─'*55}\n")
    return mesh


# ─────────────────────────────────────────────
#  STEP 2A — Label each face: FLAT or CURVED
# ─────────────────────────────────────────────
def label_faces(mesh: trimesh.Trimesh,
                flat_thresh_deg: float = FLATNESS_ANGLE_DEG,
                curve_thresh_deg: float = CURVE_ANGLE_DEG):
    """
    Labels every face as 'flat' or 'curved' — works generally across
    shapes (boxes, hex nuts, cylinders, cones, spheres, tori, fillets).
    """
    F       = len(mesh.faces)
    normals = mesh.face_normals

    # Build face adjacency list (still needed downstream by
    # cluster_flat_faces/_split_by_connectivity). This loop is only over
    # the ~1.5*F adjacency EDGES, not a nested per-face scan, so it stays
    # cheap even at 150k+ faces.
    adj = [[] for _ in range(F)]
    for fa, fb in mesh.face_adjacency:
        adj[fa].append(fb)
        adj[fb].append(fa)

    COPLANAR_MAX      = 0.5    # below this = same flat surface, ignore
    HARD_EDGE_MIN      = 45.0   # at/above this = hard polygon corner, stop flood
    RING_FACE_THRESHOLD = 10    # min faces in a patch to call it genuinely curved

    # ── Vectorized replacement for the old per-face Python double-loop ──
    # The previous version built a Python list-of-lists "face_dihedral"
    # and then, for EVERY face, scanned its neighbour list in pure Python
    # to decide if it's "bendy", followed by a manual stack-based BFS
    # flood fill over all faces. Both steps are O(F) or worse in pure
    # Python, which dominates runtime on organic/high-poly meshes
    # (150k+ faces). mesh.face_adjacency / mesh.face_adjacency_angles are
    # already flat numpy arrays, so the whole computation below is done
    # with vectorized numpy ops plus one scipy sparse connected-components
    # call — identical result, no per-face Python loop.
    fa_idx  = mesh.face_adjacency[:, 0]
    fb_idx  = mesh.face_adjacency[:, 1]
    ang_deg = np.degrees(mesh.face_adjacency_angles)

    bendy_edge = (ang_deg > COPLANAR_MAX) & (ang_deg < HARD_EDGE_MIN)
    bendy = np.zeros(F, dtype=bool)
    bendy[fa_idx[bendy_edge]] = True
    bendy[fb_idx[bendy_edge]] = True

    labels = np.full(F, 'flat', dtype=object)

    if bendy.any():
        # Flood-fill traversal in the original code only ever continued
        # through edges with ang < HARD_EDGE_MIN, and only between faces
        # that are already "bendy". Build a sparse graph restricted to
        # exactly those edges and let scipy's C-level connected-components
        # do the flood fill instead of a manual Python stack.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        trav_edge = (ang_deg < HARD_EDGE_MIN) & bendy[fa_idx] & bendy[fb_idx]
        ea, eb = fa_idx[trav_edge], fb_idx[trav_edge]

        graph = coo_matrix((np.ones(len(ea), dtype=np.int8), (ea, eb)),
                           shape=(F, F))
        n_comp, comp_labels = connected_components(graph, directed=False)

        bendy_idx      = np.where(bendy)[0]
        comp_of_bendy  = comp_labels[bendy_idx]
        counts         = np.bincount(comp_of_bendy, minlength=n_comp)
        big_components = np.where(counts >= RING_FACE_THRESHOLD)[0]

        if len(big_components):
            is_big_comp = np.zeros(n_comp, dtype=bool)
            is_big_comp[big_components] = True
            curved_mask = is_big_comp[comp_labels] & bendy
            labels[curved_mask] = 'curved'

    return labels, adj


def flood_fill_curved(mesh: trimesh.Trimesh,
                      labels: np.ndarray,
                      adj: list,
                      min_faces: int = MIN_CURVE_FACES):
    F         = len(mesh.faces)
    is_curved = (labels == 'curved')
    regions   = []

    if not is_curved.any():
        return regions

    # Same idea as label_faces(): use mesh.face_adjacency directly (numpy)
    # and scipy's connected-components instead of a manual per-face
    # Python stack BFS, which is what previously made this function scale
    # poorly on meshes with large curved regions (e.g. an organic statue
    # with tens of thousands of curved faces).
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    fa_idx = mesh.face_adjacency[:, 0]
    fb_idx = mesh.face_adjacency[:, 1]
    edge_mask = is_curved[fa_idx] & is_curved[fb_idx]
    ea, eb = fa_idx[edge_mask], fb_idx[edge_mask]

    graph = coo_matrix((np.ones(len(ea), dtype=np.int8), (ea, eb)), shape=(F, F))
    n_comp, comp_labels = connected_components(graph, directed=False)

    curved_idx     = np.where(is_curved)[0]
    comp_of_curved = comp_labels[curved_idx]
    order          = np.argsort(comp_of_curved, kind='stable')
    sorted_comp    = comp_of_curved[order]
    sorted_faces   = curved_idx[order]
    _, split_at    = np.unique(sorted_comp, return_index=True)
    clusters       = np.split(sorted_faces, split_at[1:])

    for face_indices in clusters:
        if len(face_indices) >= min_faces:
            normals_c    = mesh.face_normals[face_indices]
            areas_c      = mesh.area_faces[face_indices]

            avg_normal = (normals_c * areas_c[:, None]).sum(axis=0)
            n_len      = np.linalg.norm(avg_normal)
            avg_normal = avg_normal / n_len if n_len > 1e-8 else normals_c[0]

            axis = None
            if len(face_indices) >= 6:
                # IMPORTANT: full_matrices=False. With the default
                # full_matrices=True, numpy allocates a U matrix of shape
                # (n_faces, n_faces). For a single large curved region on a
                # complex/organic statue (tens of thousands of faces), that
                # is an O(n^2) memory blow-up (an 18k-face cluster needs a
                # ~2.5 GB U matrix we never even use) and kills the process.
                # We only ever read Vt (always 3x3 here regardless), so
                # this is free and numerically identical.
                _, _, Vt = np.linalg.svd(normals_c - normals_c.mean(axis=0),
                                         full_matrices=False)
                axis = Vt[-1]

            regions.append({
                "type":         "curved",
                "face_indices": face_indices,
                "face_count":   len(face_indices),
                "area":         float(areas_c.sum()),
                "avg_normal":   avg_normal,
                "axis":         axis,
            })

    return regions


def _split_by_connectivity(face_list: np.ndarray, adj: list) -> list:
    """
    Given a set of face indices that share a normal+offset bucket, split
    them into groups that are actually spatially/topologically connected
    on the mesh (adjacent faces), rather than assuming coplanarity implies
    a single contiguous surface. Without this, unrelated flat details on
    opposite sides of a complex/organic mesh that happen to share a plane
    (e.g. a flattened ear + a flattened paw pad both lying on the same
    plane) get incorrectly welded into one fictitious "surface" with a
    wildly inflated convex-hull footprint.
    """
    face_set = set(int(f) for f in face_list)
    visited  = set()
    groups   = []
    for f in face_list:
        f = int(f)
        if f in visited:
            continue
        stack, comp = [f], []
        while stack:
            x = stack.pop()
            if x in visited:
                continue
            visited.add(x)
            comp.append(x)
            for nb in adj[x]:
                if nb in face_set and nb not in visited:
                    stack.append(nb)
        groups.append(np.array(comp))
    return groups


def cluster_flat_faces(mesh: trimesh.Trimesh,
                       labels: np.ndarray,
                       angle_threshold_deg: float = FLATNESS_ANGLE_DEG,
                       adj: list = None):
    flat_mask = (labels == 'flat')
    flat_idx  = np.where(flat_mask)[0]

    if len(flat_idx) == 0:
        return []

    normals   = mesh.face_normals[flat_idx]
    centroids = mesh.triangles.mean(axis=1)[flat_idx]

    cos_thresh = np.cos(np.radians(angle_threshold_deg))
    bucket_res = angle_threshold_deg / 90.0
    norm_keys  = np.round(normals / bucket_res).astype(int)
    norm_tuples = [tuple(int(x) for x in n) for n in norm_keys]

    normal_groups = defaultdict(list)
    for local_i, key in enumerate(norm_tuples):
        normal_groups[key].append(local_i)

    flat_surfaces = []
    bbox_diag  = np.linalg.norm(mesh.bounding_box.extents)
    offset_tol = max(0.5, bbox_diag * 0.01)

    # IMPORTANT: this floor must scale with the model's own physical
    # SIZE (an actual area, like its footprint), not with its total
    # surface area. Total surface area balloons for detailed/organic/
    # furry statues -- a ~1m tall German Shepherd sculpt can easily have
    # 700,000+ mm^2 of total surface area from all the curved fur/body
    # detail, which has nothing to do with whether a given flat patch
    # (a paw pad, an ear tip) is physically big enough to be a usable
    # base. Using 0.5% of TOTAL surface area as the floor made that
    # floor ~3,700 mm^2 on the German Shepherd model, which silently
    # discarded every real paw-pad patch (148-1,538 mm^2 each, after
    # correctly splitting them into physically-connected pieces) before
    # they were ever scored -- cluster_flat_faces returned zero flat
    # surfaces even though hundreds of faces were correctly labelled
    # "flat". Scaling off bbox_diag^2 instead (a genuine area quantity
    # tied to the model's own footprint scale) keeps small-but-real
    # contact patches on any organic model, while still discarding
    # genuine one-off numerical noise (a handful of near-coplanar
    # triangles by chance).
    MIN_SURFACE_AREA_FRAC = 0.0001
    min_surface_area      = max(bbox_diag * bbox_diag * MIN_SURFACE_AREA_FRAC, 2.0)

    for key, local_indices in normal_groups.items():
        if len(local_indices) < MIN_FACE_CLUSTER:
            continue

        local_indices = np.array(local_indices)
        global_fi     = flat_idx[local_indices]
        avg_normal    = normals[local_indices].mean(axis=0)
        norm_len      = np.linalg.norm(avg_normal)
        if norm_len < 1e-8:
            continue
        avg_normal /= norm_len

        offsets      = centroids[local_indices] @ avg_normal
        sorted_idx   = np.argsort(offsets)
        sorted_off   = offsets[sorted_idx]
        sorted_faces = global_fi[sorted_idx]

        sub_start = 0
        for j in range(1, len(sorted_off) + 1):
            if j == len(sorted_off) or (sorted_off[j] - sorted_off[j-1]) > offset_tol:
                sub_faces = sorted_faces[sub_start:j]

                # Coplanarity alone doesn't mean these faces form one
                # physical surface — split into actually-connected groups
                # first (see _split_by_connectivity docstring).
                connected_groups = (_split_by_connectivity(sub_faces, adj)
                                    if adj is not None else [sub_faces])

                for group_faces in connected_groups:
                    sub_norms = mesh.face_normals[group_faces]
                    cos_vals  = sub_norms @ avg_normal
                    sub_area  = float(mesh.area_faces[group_faces].sum())
                    if (len(group_faces) >= MIN_FACE_CLUSTER
                            and np.all(cos_vals >= cos_thresh)
                            and sub_area >= min_surface_area):
                        flat_surfaces.append({
                            "type":         "flat",
                            "face_indices": group_faces,
                            "normal":       avg_normal.copy(),
                            "offset":       (mesh.triangles.mean(axis=1)[group_faces] @ avg_normal).mean(),
                            "face_count":   len(group_faces),
                        })
                sub_start = j

    return flat_surfaces


def compute_surface_properties(mesh: trimesh.Trimesh, surfaces: list) -> list:
    face_areas = mesh.area_faces

    for s in surfaces:
        fi   = s["face_indices"]
        tris = mesh.triangles[fi]
        pts  = tris.reshape(-1, 3)

        s["area"]     = float(face_areas[fi].sum())
        s["centroid"] = pts.mean(axis=0)

        n = s["normal"] if s["type"] == "flat" else s["avg_normal"]
        s["normal"] = n

        ref   = np.array([1, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1, 0])
        u     = np.cross(n, ref);  u /= np.linalg.norm(u)
        v     = np.cross(n, u)
        pts2d = np.column_stack([pts @ u, pts @ v])
        try:
            hull = ConvexHull(pts2d)
            s["projected_area"] = float(hull.volume)
        except Exception:
            s["projected_area"] = s["area"]

        s["is_downward"] = float(n[2]) < -0.5

    return surfaces


def score_for_metal_printing(mesh: trimesh.Trimesh, surfaces: list) -> list:
    flat_surfaces = [s for s in surfaces if s["type"] == "flat"]

    if not flat_surfaces:
        return surfaces

    max_dim  = mesh.bounding_box.extents.max()
    com      = mesh.center_mass if mesh.is_watertight else mesh.centroid
    areas    = np.array([s["projected_area"] for s in flat_surfaces])
    max_area = areas.max() if areas.max() > 0 else 1.0

    for s in flat_surfaces:
        n = s["normal"]

        height_above_base = abs(float((com - s["centroid"]) @ (-n)))
        support_score     = 1.0 - min(height_above_base / max(max_dim, 1.0), 1.0)

        area_score    = s["projected_area"] / max_area
        quality_score = 0.0 if s["is_downward"] else 1.0

        along_n      = mesh.vertices @ n
        build_h      = float(along_n.max() - along_n.min())
        height_score = 1.0 - (build_h / max_dim)

        com_offset   = com - s["centroid"]
        lateral_dist = np.linalg.norm(com_offset - np.dot(com_offset, n) * n)
        ref_dim      = np.sqrt(s["projected_area"]) if s["projected_area"] > 0 else 1.0
        stability    = 1.0 - min(lateral_dist / (ref_dim + 1e-6), 1.0)

        total = (SUPPORT_PENALTY_W * support_score +
                 FOOTPRINT_AREA_W  * area_score    +
                 SURFACE_QUALITY_W * quality_score +
                 HEIGHT_W          * height_score  +
                 STABILITY_W       * stability)

        s["scores"] = {
            "support_minimisation": round(support_score * 100, 1),
            "footprint_area":       round(area_score    * 100, 1),
            "surface_quality":      round(quality_score * 100, 1),
            "build_height":         round(height_score  * 100, 1),
            "com_stability":        round(stability      * 100, 1),
            "total":                round(total          * 100, 1),
        }

    ranked = sorted(range(len(flat_surfaces)),
                    key=lambda i: flat_surfaces[i]["scores"]["total"],
                    reverse=True)
    for rank, idx in enumerate(ranked):
        flat_surfaces[idx]["rank"] = rank + 1

    for s in surfaces:
        if s["type"] == "curved":
            s["rank"]   = None
            s["scores"] = None

    return surfaces


def suggest_artificial_base(mesh: trimesh.Trimesh, n_candidates: int = 60) -> dict:
    com = mesh.center_mass if mesh.is_watertight else mesh.centroid
    bounds_min, bounds_max = mesh.bounds
    extent = bounds_max - bounds_min

    best       = None
    best_score = -1.0

    for frac in np.linspace(0.05, 0.5, n_candidates):
        z_cut         = bounds_min[2] + frac * extent[2]
        plane_origin  = np.array([com[0], com[1], z_cut])
        plane_normal  = np.array([0.0, 0.0, 1.0])

        try:
            section = mesh.section(plane_origin=plane_origin, plane_normal=plane_normal)
            if section is None:
                continue
            planar, _ = section.to_2D()
            area = planar.area
        except Exception:
            continue

        height_score = 1.0 - frac
        area_score   = area / max(extent[0] * extent[1], 1e-6)
        score        = 0.6 * area_score + 0.4 * height_score

        if score > best_score:
            best_score = score
            best = {
                "z_height":    z_cut,
                "height_frac": frac,
                "area":        area,
                "score":       score,
            }

    return best


def print_artificial_base_plan(cut: dict, mesh: trimesh.Trimesh):
    bounds_min, bounds_max = mesh.bounds
    height_above_cut = float(bounds_max[2] - cut["z_height"])

    print(f"\n{'═'*60}")
    print("  NO NATURAL FLAT SURFACE FOUND")
    print(f"{'═'*60}")
    print("  This model has no region flat enough to act as a build base")
    print("  (this is common for spheres, organic shapes, and statues —")
    print("  it is a property of the geometry, not a detection error).")
    print()
    print("  Suggested artificial base: slice the model horizontally")
    print(f"    Cut height        : {cut['z_height']:.2f} mm "
          f"({cut['height_frac']*100:.1f}% up from the bottom)")
    print(f"    Resulting base area: {cut['area']:.2f} mm²")
    print(f"    Material removed   : ~{cut['height_frac']*100:.1f}% of total height")
    print(f"    Remaining height   : {height_above_cut:.2f} mm")
    print()
    print("  Recommendations:")
    print("    • Cut/flatten the model at this height in your CAD tool")
    print("    • Alternatively, add a small flat pedestal/raft under the")
    print("      lowest point instead of removing material")
    print("    • For metal AM, expect significant support structures")
    print("      regardless of base choice on fully curved geometry")
    print(f"\n{'═'*60}\n")


def describe_normal(n: np.ndarray) -> str:
    directions = {
        (0,  0,  1): "Top (facing UP)",
        (0,  0, -1): "Bottom (facing DOWN)",
        (1,  0,  0): "Right side",
        (-1, 0,  0): "Left side",
        (0,  1,  0): "Front face",
        (0, -1,  0): "Back face",
    }
    best, best_dot = "Angled surface", -2.0
    for ref, label in directions.items():
        d = float(np.dot(n, np.array(ref, dtype=float)))
        if d > best_dot:
            best_dot, best = d, label
    if best_dot < 0.85:
        nx, ny, nz = n
        angle_deg  = np.degrees(np.arctan2(ny, nx))
        if abs(nz) < 0.15:
            best = f"Hex side at {angle_deg:.1f}°"
        else:
            best = f"Angled ({nx:+.2f}, {ny:+.2f}, {nz:+.2f})"
    return best


def print_report(surfaces: list):
    flat   = [s for s in surfaces if s["type"] == "flat"]
    curved = [s for s in surfaces if s["type"] == "curved"]

    print(f"\n{'═'*60}")
    print(f"  SURFACE DETECTION RESULTS")
    print(f"  Flat surfaces   : {len(flat)}")
    print(f"  Curved regions  : {len(curved)}")
    print(f"{'═'*60}")

    if curved:
        print(f"\n  ── Curved regions (not usable as base) ──")
        for i, s in enumerate(curved, 1):
            ax     = s.get("axis")
            ax_str = (f"  axis ≈ ({ax[0]:+.2f},{ax[1]:+.2f},{ax[2]:+.2f})"
                      if ax is not None else "")
            print(f"  C{i}  faces: {s['face_count']:,}   "
                  f"area: {s['area']:.1f} mm²{ax_str}")

    print(f"\n  ── Flat surfaces (candidates for build base) ──")
    for s in sorted(flat, key=lambda x: x["rank"]):
        tag = "  ★ RECOMMENDED" if s["rank"] == 1 else ""
        print(f"\n  [{s['rank']}] {describe_normal(s['normal'])}{tag}")
        print(f"      Face count   : {s['face_count']:,}")
        print(f"      Surface area : {s['area']:.2f} mm²")
        sc = s["scores"]
        print(f"      Scores (out of 100):")
        print(f"        Support minimisation : {sc['support_minimisation']:5.1f}")
        print(f"        Footprint / base area: {sc['footprint_area']:5.1f}")
        print(f"        Surface quality      : {sc['surface_quality']:5.1f}")
        print(f"        Build height         : {sc['build_height']:5.1f}")
        print(f"        CoM stability        : {sc['com_stability']:5.1f}")
        print(f"        ─────────────────────────────")
        print(f"        TOTAL SCORE          : {sc['total']:5.1f} / 100")

    print(f"\n{'═'*60}\n")


def interactive_selection(surfaces: list) -> dict:
    flat = [s for s in surfaces if s["type"] == "flat"]
    if not flat:
        print("  No flat surfaces found — cannot select a base.")
        sys.exit(1)

    best = next(s for s in flat if s["rank"] == 1)
    N    = len(flat)

    print(f"  Recommended base : [{best['rank']}] {describe_normal(best['normal'])}")
    print(f"  Score            : {best['scores']['total']:.1f}/100\n")
    print("    [A] Accept recommendation")
    print("    [M] Manually pick a different flat surface")
    print("    [Q] Quit\n")

    while True:
        choice = input("  Your choice (A / M / Q): ").strip().upper()
        if choice == "Q":
            sys.exit(0)
        elif choice == "A":
            return best
        elif choice == "M":
            print(f"\n  Available flat surfaces:")
            for s in sorted(flat, key=lambda x: x["rank"]):
                print(f"    [{s['rank']}] {describe_normal(s['normal'])}"
                      f"  (score: {s['scores']['total']:.1f})")
            while True:
                try:
                    num   = int(input("\n  Enter surface number: ").strip())
                    match = next((s for s in flat if s["rank"] == num), None)
                    if match:
                        return match
                    print(f"  Enter a number between 1 and {N}.")
                except ValueError:
                    print("  Please enter a valid integer.")
        else:
            print("  Please type A, M, or Q.")


def print_final_plan(selected: dict, mesh: trimesh.Trimesh):
    n       = selected["normal"]
    build_h = float((mesh.vertices @ n).max() - (mesh.vertices @ n).min())

    print(f"\n{'═'*60}")
    print("  FINAL METAL 3D PRINTING BUILD PLAN")
    print(f"{'═'*60}")
    print(f"  Selected base    : {describe_normal(n)}")
    print(f"  Surface area     : {selected['area']:.2f} mm²")
    print(f"  Build height     : {build_h:.2f} mm")
    print(f"  Overall score    : {selected['scores']['total']:.1f}/100")
    print()
    print("  Metal AM recommendations:")
    print("    • Process        : SLM / DMLS")
    print("    • Layer thickness: 20–50 μm")
    print("    • Support attach.: Solid block supports on build plate")
    print("    • Stress relief  : Anneal before removing from plate")
    print("    • Post-process   : EDM wire-cut, HIP if required")
    sc = selected["scores"]
    print()
    if sc["support_minimisation"] > 70:
        print("    ✔ Low overhang — minimal supports needed.")
    else:
        print("    ⚠ Significant overhangs — plan support removal.")
    if sc["surface_quality"] < 50:
        print("    ⚠ Critical surfaces face downward — rougher finish there.")
    if sc["com_stability"] < 60:
        print("    ⚠ CoM offset — verify build plate adhesion.")
    print(f"\n{'═'*60}\n")


def detect_overhangs(mesh: trimesh.Trimesh,
                     down_dir: np.ndarray,
                     overhang_angle_deg: float = 45.0) -> dict:
    down      = down_dir / np.linalg.norm(down_dir)
    centroids = mesh.triangles_center
    normals   = mesh.face_normals
    areas     = mesh.area_faces
    F         = len(mesh.faces)

    dots     = np.clip(normals @ down, -1, 1)
    ang_down = np.degrees(np.arccos(dots))

    base_mask = _get_base_mask(mesh)

    angle_mask  = (ang_down < overhang_angle_deg) & ~base_mask
    upward_mask = (ang_down > (180.0 - overhang_angle_deg)) | base_mask

    vertical_wall = (ang_down >= 80.0) & (ang_down <= 100.0)
    raycast_candidate = ~angle_mask & ~upward_mask & ~vertical_wall & ~base_mask

    raycast_mask  = np.zeros(F, dtype=bool)
    candidate_idx = np.where(raycast_candidate)[0]

    if len(candidate_idx) > 0:
        try:
            origins_c    = centroids[candidate_idx] + normals[candidate_idx] * 1e-4
            directions_c = np.tile(-down, (len(candidate_idx), 1))
            intersector  = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
            result_ids   = intersector.intersects_id(
                ray_origins      = origins_c,
                ray_directions   = directions_c,
                multiple_hits    = False,
                return_locations = False,
            )
            hit_global = candidate_idx[result_ids[1]]
            supported  = np.zeros(F, dtype=bool)
            supported[hit_global] = True
            raycast_mask[candidate_idx] = ~supported[candidate_idx]
        except Exception:
            pass

    final_mask = angle_mask | raycast_mask
    return {
        "mask":          final_mask,
        "overhang_pct":  100.0 * float(areas[final_mask].sum()) / float(areas.sum()),
        "overhang_area": float(areas[final_mask].sum()),
        "total_area":    float(areas.sum()),
    }


def _group_flat_surfaces_by_normal(flat_surfaces: list, angle_tol_deg: float = 3.0) -> list:
    """
    cluster_flat_faces() (correctly) keeps physically-disconnected flat
    patches as separate entries -- e.g. a 4-legged statue's four paw
    pads are four separate connected components, since the paws don't
    touch each other. But physically, the model rests on ALL FOUR
    simultaneously; that's what a "base" means for a legged object.

    Picking only the single highest-ranked flat_surfaces entry (as the
    rest of this pipeline used to do) keeps exactly one paw and throws
    the other three away, so the resulting orientation only checks
    against one small patch and never gets credit for -- or even tests
    -- the genuinely stable, four-point base that actually exists.

    This groups entries whose normals agree within angle_tol_deg (they
    already share near-identical plane offsets by construction of
    cluster_flat_faces) and returns one candidate per group with the
    COMBINED area and patch count, so a "4 small paws" group can
    correctly outrank a single larger-but-lone incidental flat facet
    elsewhere on the body.
    """
    if not flat_surfaces:
        return []

    used = [False] * len(flat_surfaces)
    groups = []
    cos_tol = np.cos(np.radians(angle_tol_deg))

    for i, s in enumerate(flat_surfaces):
        if used[i]:
            continue
        members = [s]
        used[i] = True
        for j in range(i + 1, len(flat_surfaces)):
            if used[j]:
                continue
            if float(np.dot(s["normal"], flat_surfaces[j]["normal"])) >= cos_tol:
                members.append(flat_surfaces[j])
                used[j] = True

        avg_normal = np.mean([m["normal"] for m in members], axis=0)
        nlen = np.linalg.norm(avg_normal)
        if nlen < 1e-8:
            continue
        avg_normal /= nlen

        total_area = sum(m.get("projected_area", m.get("area", 0.0)) for m in members)
        groups.append({
            "normal":     avg_normal,
            "total_area": total_area,
            "n_patches":  len(members),
            "members":    members,
        })

    groups.sort(key=lambda g: g["total_area"], reverse=True)
    return groups


def _precompute_orientation_data(mesh: trimesh.Trimesh) -> dict:
    """
    One-time setup used by the fast 360-degree orientation search below.

    The old search rotated a COPY of the whole mesh for every single
    candidate direction (mesh.copy() + apply_transform), and — far more
    costly — built a brand-new trimesh.ray.RayMeshIntersector (a fresh
    spatial index over every triangle) on each rotated copy, 200 times
    over. The BVH/index build is the expensive part; the geometry never
    actually changes between candidates, only the "down" direction does.

    Since rotation is a rigid transform, everything detect_overhangs()/
    analyze_ground_contact() need can be computed directly from the
    ORIGINAL (unrotated) vertices/normals for an arbitrary candidate
    "down" direction d, with no rotation at all:
      - face angle-from-down   = original_face_normals · d   (dot products
        are rotation-invariant between vectors expressed in the same,
        consistently-rotated frame)
      - height "up the build"  = -(vertex · d)   (the z-coordinate a
        vertex would have if the mesh WERE rotated so d points to
        world -Z; true because for any rotation R with R d = -ẑ,
        (R v)_z = v · (R^T ẑ) = -(v · d))
      - ray casts for the raycast-overhang check only need a direction
        (-d in original coordinates) and can reuse ONE persistent
        RayMeshIntersector built once, up front, on the un-rotated mesh.

    This function builds that one persistent intersector plus all the
    per-vertex/per-face arrays the fast scorer needs, so the 200-way
    search below does zero mesh copies and zero index rebuilds.
    """
    return {
        "vertices":         mesh.vertices.view(np.ndarray),
        "faces":            mesh.faces.view(np.ndarray),
        "face_normals":     mesh.face_normals.view(np.ndarray),
        "face_areas":       mesh.area_faces,
        "total_area":       float(mesh.area_faces.sum()),
        "triangles_center": mesh.triangles_center,
        "com":              mesh.center_mass if mesh.is_watertight else mesh.centroid,
        "bbox_diag":        float(np.linalg.norm(mesh.bounding_box.extents)),
        "intersector":      trimesh.ray.ray_triangle.RayMeshIntersector(mesh),
    }


def _fast_score_orientation(pc: dict,
                            d: np.ndarray,
                            overhang_angle_deg: float,
                            ref_scale: float):
    """
    Fast equivalent of _score_orientation() for the 360-degree search only
    — see _precompute_orientation_data() docstring for why this is exact,
    not an approximation, of the original rotate-and-measure approach.
    Returns (overhang_pct, has_real_base, score) — no mesh objects, since
    the search loop only needs the numbers to pick a winner.
    """
    V       = pc["vertices"]
    faces   = pc["faces"]
    normals = pc["face_normals"]
    areas   = pc["face_areas"]
    centers = pc["triangles_center"]
    diag    = pc["bbox_diag"]

    dots     = np.clip(normals @ d, -1.0, 1.0)
    ang_down = np.degrees(np.arccos(dots))

    z    = -(V @ d)
    zmin = float(z.min())
    z    = z - zmin                      # match original: mesh translated so zmin == 0

    face_zmax = z[faces].max(axis=1)

    tol_abs   = max(diag * 0.0008, 0.05)
    # NOTE ON SIGN: `dots` above is normal_original·d, which equals
    # (rotated_normal · std_down) — i.e. it already matches the ang_down
    # convention used elsewhere in this function (verified: ang_down==0
    # for a face pointing exactly along d, same as the real-rotation
    # code). But the ORIGINAL _get_base_mask() checks the rotated mesh's
    # own face_normals[:, 2] < -0.3 (pointing toward -world-Z), and
    # rotated_normal_z = -(normal_original · d) = -dots. So the
    # equivalent condition here is dots > 0.3, not dots < -0.3.
    base_mask = (face_zmax < tol_abs) & (dots > 0.3)

    angle_mask        = (ang_down < overhang_angle_deg) & ~base_mask
    upward_mask       = (ang_down > (180.0 - overhang_angle_deg)) | base_mask
    vertical_wall     = (ang_down >= 80.0) & (ang_down <= 100.0)
    raycast_candidate = ~angle_mask & ~upward_mask & ~vertical_wall & ~base_mask

    F = len(faces)
    raycast_mask  = np.zeros(F, dtype=bool)
    candidate_idx = np.where(raycast_candidate)[0]
    if len(candidate_idx) > 0:
        try:
            origins_c    = centers[candidate_idx] + normals[candidate_idx] * 1e-4
            directions_c = np.tile(-d, (len(candidate_idx), 1))
            result_ids   = pc["intersector"].intersects_id(
                ray_origins      = origins_c,
                ray_directions   = directions_c,
                multiple_hits    = False,
                return_locations = False,
            )
            hit_global = candidate_idx[result_ids[1]]
            supported  = np.zeros(F, dtype=bool)
            supported[hit_global] = True
            raycast_mask[candidate_idx] = ~supported[candidate_idx]
        except Exception:
            pass

    final_mask   = angle_mask | raycast_mask
    overhang_pct = 100.0 * float(areas[final_mask].sum()) / pc["total_area"]

    # ── ground contact, in the same virtual (unrotated) frame ──────────
    ref  = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u    = np.cross(d, ref);  u /= np.linalg.norm(u)
    v    = np.cross(d, u)
    basis = np.column_stack([u, v])          # (3, 2)

    xy           = V @ basis
    bbox_xy_area = (xy[:, 0].max() - xy[:, 0].min()) * (xy[:, 1].max() - xy[:, 1].min())
    contact_area = float(areas[base_mask].sum()) if base_mask.any() else 0.0

    MIN_BASE_AREA_FRAC = 0.02
    has_real_base = base_mask.any() and (
        contact_area / max(bbox_xy_area, 1e-9) >= MIN_BASE_AREA_FRAC)

    near_tol  = max(diag * 0.01, 0.5)
    near_idx  = np.where(z < near_tol)[0]
    blobs = []
    if len(near_idx):
        pts3  = np.column_stack([xy[near_idx], z[near_idx]])
        blobs = _cluster_points_xy(pts3, eps=max(diag * 0.03, 2.0))

    build_height = float(z.max())
    com    = pc["com"]
    com_xy = com @ basis

    if blobs:
        support_xy       = np.array([b["centroid"][:2] for b in blobs])
        support_centroid = support_xy.mean(axis=0)
        lateral          = float(np.linalg.norm(com_xy - support_centroid))
        stability        = 1.0 / (1.0 + 5.0 * lateral / max(ref_scale, 1e-6))
    else:
        stability = 0.0

    pillar_penalty = 0.0
    if not has_real_base and blobs:
        total_pillar_h = sum(max(b["min_z"], 0.0) for b in blobs)
        pillar_penalty = 10.0 * (total_pillar_h / max(ref_scale, 1e-6))

    score = (
        -1.0  * overhang_pct
        + (15.0 if has_real_base else 0.0)
        + 20.0 * stability
        - 10.0 * (build_height / max(ref_scale, 1e-6))
        - pillar_penalty
    )
    return overhang_pct, has_real_base, score


def _score_orientation(mesh: trimesh.Trimesh,
                       direction: np.ndarray,
                       std_down: np.ndarray,
                       overhang_angle_deg: float,
                       ref_scale: float):
    """
    SINGLE source of truth for "how good is this build orientation".

    Rotates `mesh` so `direction` points straight down, drops it onto the
    plate, and returns (rotated_mesh, overhang_stats, ground_contact,
    composite_score). Both the 360-degree candidate search AND the final
    as-loaded/detected/searched comparison in export_overhang_comparison()
    call this SAME function, so the two stages can never disagree about
    which orientation is actually best.

    This matters specifically for organic/sculpted statues: on a rounded
    shape, overhang percentage alone barely changes between a genuinely
    upright, stably-based pose and a tumbled/sideways one (curved
    surfaces are largely self-supporting at almost any angle). Judging
    orientations by overhang_pct alone -- as an earlier version of this
    tool did in export_overhang_comparison() -- meant the "as-loaded"
    pose (whatever tilt the STL happened to be authored in) usually won
    by default even when a much better, upright, flat-base orientation
    existed. The composite score below also weighs whether there's a
    real flat base, how well the centre of mass sits over the support,
    and build height/pillar cost, which is what actually distinguishes
    "upright and stable" from "lying on its side but technically similar
    overhang %".
    """
    m, stats = _evaluate_orientation(mesh, direction, std_down, overhang_angle_deg)

    # analyze_ground_contact uses the FIXED-tolerance _get_base_mask, so
    # base contact area here is physically real (never larger than the
    # model's own footprint) and correctly flags the very common organic
    # case of point/edge contact needing supports.
    gc = analyze_ground_contact(m)

    build_height = m.bounds[1][2] - m.bounds[0][2]
    com = m.center_mass if m.is_watertight else m.centroid

    if gc["blobs"]:
        support_xy       = np.array([b["centroid"][:2] for b in gc["blobs"]])
        support_centroid = support_xy.mean(axis=0)
        lateral          = float(np.linalg.norm(com[:2] - support_centroid))
        # normalised by the model's own scale, so this term behaves
        # consistently regardless of whether the statue is 50mm or 500mm
        stability = 1.0 / (1.0 + 5.0 * lateral / max(ref_scale, 1e-6))
    else:
        stability = 0.0

    pillar_penalty = 0.0
    if not gc["has_real_base"] and gc["blobs"]:
        # Taller / more material-hungry auto-generated support pillars
        # cost print time and post-processing (EDM wire-cut), so an
        # orientation needing shorter pillars is preferred over one
        # needing tall ones, all else equal.
        total_pillar_h = sum(max(b["min_z"], 0.0) for b in gc["blobs"])
        pillar_penalty = 10.0 * (total_pillar_h / max(ref_scale, 1e-6))

    score = (
        -1.0  * stats["overhang_pct"]                      # dominant term
        + (15.0 if gc["has_real_base"] else 0.0)             # real flat base bonus
        + 20.0 * stability                                    # CoM over support
        - 10.0 * (build_height / max(ref_scale, 1e-6))       # prefer shorter builds
        - pillar_penalty
    )
    return m, stats, gc, score


def find_best_orientation(mesh: trimesh.Trimesh,
                          n_candidates: int = 100,
                          overhang_angle_deg: float = 45.0,
                          pc: dict = None):

    golden = np.pi * (3.0 - np.sqrt(5.0))
    idx = np.arange(n_candidates)

    y = 1.0 - (idx / (n_candidates - 1)) * 2.0
    r = np.sqrt(np.maximum(1.0 - y**2, 0.0))
    theta = golden * idx

    candidates = np.column_stack([
        np.cos(theta) * r,
        np.sin(theta) * r,
        y
    ])

    std_down = np.array([0.,0.,-1.])

    # Fixed reference scale (the model's OWN bounding-box diagonal, taken
    # once, before any candidate rotation) used to normalise height and
    # stability terms below. Using a fixed reference keeps scores
    # comparable across all 200 candidates; using each candidate's own
    # (rotation-dependent) extents would let the normalisation itself
    # shift the ranking.
    ref_scale = np.linalg.norm(mesh.bounding_box.extents)

    best_dir = std_down.copy()
    best_score = -1e30
    best_pct = 100.0
    best_has_base = False

    # See _precompute_orientation_data()/_fast_score_orientation() — this
    # avoids per-candidate mesh.copy()/apply_transform() and, much more
    # importantly, avoids rebuilding a RayMeshIntersector (a full spatial
    # index over every triangle) 200 separate times. The index is built
    # ONCE here, up front, and every candidate direction below reuses it.
    # If the caller already built this (e.g. export_overhang_comparison,
    # which needs the same intersector for its own candidate scoring),
    # reuse it instead of building a second full spatial index.
    if pc is None:
        pc = _precompute_orientation_data(mesh)

    for d in candidates:
        pct, has_base, score = _fast_score_orientation(
            pc, d, overhang_angle_deg, ref_scale)

        # HARD preference: any orientation with a genuine flat base beats
        # every orientation without one, no matter the score. A statue
        # that CAN stand on real flat surfaces (paws, a flattened belly,
        # etc.) must never lose out to a tip/point-balanced pose just
        # because the tip pose happens to score marginally better on
        # overhang or build height -- printing balanced on a random tip
        # instead of on the feet it was clearly meant to stand on is not
        # an acceptable tradeoff regardless of the numbers.
        better = (has_base and not best_has_base) or \
                 (has_base == best_has_base and score > best_score)

        if better:
            best_score    = score
            best_dir      = d.copy()
            best_pct      = pct
            best_has_base = has_base

    return best_dir, best_pct, pc


def _rotation_to_align(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    src   = src / np.linalg.norm(src)
    dst   = dst / np.linalg.norm(dst)
    cross = np.cross(src, dst)
    dot   = float(np.dot(src, dst))
    if np.linalg.norm(cross) < 1e-8:
        if dot > 0:
            return np.eye(4)
        perp = np.array([1,0,0]) if abs(src[0]) < 0.9 else np.array([0,1,0])
        axis = np.cross(src, perp)
        axis /= np.linalg.norm(axis)
        return trimesh.transformations.rotation_matrix(np.pi, axis)
    axis  = cross / np.linalg.norm(cross)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    return trimesh.transformations.rotation_matrix(angle, axis)


def _get_base_mask(mesh, tol_abs: float = None):
    """
    Faces in GENUINE physical contact with the build plate (z == zmin).

    IMPORTANT - this must use a small, near-ABSOLUTE tolerance, not a
    tolerance that scales up as a fraction of the model's bounding-box
    diagonal. A percentage-of-diagonal tolerance grows with model size:
    on a ~200mm-tall organic statue, a 2% fallback becomes ~4-5mm, and
    that band easily overlaps a whole neighbouring curved patch (the
    underside of a limb, a fold, part of a loop) that is really floating
    several millimetres above the plate. That is exactly what produced
    the impossible result where the "blue" (base) area was reported
    larger than the model's own footprint - faces were being coloured
    as "touching the plate" when they were nowhere near it.

    Real SLM/DMLS contact tolerance is on the order of tens to a couple
    hundred microns (recoater clearance, part flatness), so we use a
    small fixed floor in mm that only grows very gently with model size,
    and there is no second "wide" fallback tier that can runaway like
    the old one did. If nothing is within this tight tolerance, the
    model has NO real flat base in this orientation (point/edge contact)
    - that is a fact about the geometry, not something to paper over by
    inflating the tolerance. Use analyze_ground_contact() to detect and
    handle that case (support pillars) instead of stretching this mask.
    """
    zmin = mesh.bounds[0][2]
    diag = np.linalg.norm(mesh.bounding_box.extents)
    if tol_abs is None:
        tol_abs = max(diag * 0.0008, 0.05)   # ~0.05mm floor, gentle scaling

    face_verts_z = mesh.vertices[mesh.faces, 2]
    face_zmax    = face_verts_z.max(axis=1)

    on_plate = (face_zmax - zmin) < tol_abs
    downward = mesh.face_normals[:, 2] < -0.3

    return on_plate & downward


def _cluster_points_xy(points: np.ndarray, eps: float) -> list:
    """
    Group 3D points into spatial blobs based on XY proximity (union-find
    over a KD-tree neighbour graph). Used to find the distinct locations
    where an organic model touches (or nearly touches) the ground plane
    - e.g. two feet, a tail tip and a paw - so a separate support pillar
    can be planned under each one, rather than treating the whole
    lowest region as a single (possibly disconnected) blob.
    """
    from scipy.spatial import cKDTree

    n = len(points)
    if n == 0:
        return []

    xy     = points[:, :2]
    tree   = cKDTree(xy)
    pairs  = tree.query_pairs(r=eps)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in pairs:
        union(a, b)

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    blobs = []
    for idxs in groups.values():
        pts = points[np.array(idxs)]
        blobs.append({
            "centroid": pts.mean(axis=0),
            "min_z":    float(pts[:, 2].min()),
            "count":    len(idxs),
        })
    return blobs


def analyze_ground_contact(mesh: trimesh.Trimesh) -> dict:
    """
    Describes exactly how a mesh touches the build plate in its CURRENT
    orientation:
      - base_mask      : faces genuinely flush with the plate (a real
                          flat base - printable with no support beneath).
      - has_real_base  : True only if that flat contact covers a
                          meaningful fraction of the model's footprint,
                          not just an incidental sliver.
      - blobs          : distinct low-point clusters (feet, tail, paw,
                          a single balancing point, etc.) used to plan
                          support pillars when there is no real base.
    """
    zmin = mesh.bounds[0][2]
    diag = np.linalg.norm(mesh.bounding_box.extents)

    base_mask    = _get_base_mask(mesh)
    bbox_xy_area = mesh.bounding_box.extents[0] * mesh.bounding_box.extents[1]
    contact_area = float(mesh.area_faces[base_mask].sum()) if base_mask.any() else 0.0

    MIN_BASE_AREA_FRAC = 0.02   # a real base should cover >=2% of the footprint
    has_real_base = base_mask.any() and (
        contact_area / max(bbox_xy_area, 1e-9) >= MIN_BASE_AREA_FRAC)

    # For blob-finding (support planning) we look a bit wider than the
    # strict contact tolerance -- purely to catch the lowest-hanging
    # vertices, NOT to redefine what counts as "touching the plate".
    near_tol     = max(diag * 0.01, 0.5)
    v            = mesh.vertices
    near_ground  = np.where((v[:, 2] - zmin) < near_tol)[0]
    blobs        = _cluster_points_xy(v[near_ground], eps=max(diag * 0.03, 2.0)) \
                   if len(near_ground) else []

    return {
        "base_mask":     base_mask,
        "contact_area":  contact_area,
        "bbox_xy_area":  bbox_xy_area,
        "has_real_base": has_real_base,
        "blobs":         blobs,
    }


def _color_mesh(mesh: trimesh.Trimesh,
                mask: np.ndarray,
                base_face_indices: np.ndarray = None) -> trimesh.Trimesh:
    faces     = mesh.faces
    verts     = mesh.vertices
    base_mask = _get_base_mask(mesh)

    new_verts = verts[faces].reshape(-1, 3)
    new_faces = np.arange(len(faces) * 3).reshape(-1, 3)

    colors = np.zeros((len(faces), 4), dtype=np.uint8)
    colors[mask & ~base_mask]  = [220, 50,  50,  255]
    colors[~mask & ~base_mask] = [50,  200, 50,  255]
    colors[base_mask]          = [50,  100, 220, 255]

    vertex_colors = np.repeat(colors, 3, axis=0)
    colored = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)
    colored.visual = trimesh.visual.ColorVisuals(
        mesh=colored, vertex_colors=vertex_colors)
    return colored


def _make_ground_plane(mesh, offset_x=0.0):
    bx, by = mesh.bounding_box.extents[0], mesh.bounding_box.extents[1]
    size   = max(bx, by) * 1.5
    z      = mesh.bounds[0][2]
    cx     = mesh.centroid[0] + offset_x
    cy     = mesh.centroid[1]
    plate  = trimesh.creation.box(extents=[size, size, 1.0])
    plate.apply_translation([cx, cy, z - 0.5])
    c = np.full((len(plate.faces), 4), [160, 160, 160, 220], dtype=np.uint8)
    plate.visual = trimesh.visual.ColorVisuals(mesh=plate, face_colors=c)
    return plate


def _make_down_arrow(mesh, offset_x=0.0):
    bz  = mesh.bounding_box.extents[2]
    cx  = mesh.centroid[0] + offset_x
    cy  = mesh.centroid[1]
    top = mesh.bounds[1][2]

    shaft_h = bz * 0.35
    shaft   = trimesh.creation.cylinder(radius=bz*0.025, height=shaft_h, sections=8)
    shaft.apply_translation([cx, cy, top + bz*0.12 + shaft_h/2])

    tip_h = bz * 0.15
    tip   = trimesh.creation.cone(radius=bz*0.07, height=tip_h, sections=8)
    tip.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1,0,0]))
    tip.apply_translation([cx, cy, top + bz*0.12])

    arrow = trimesh.util.concatenate([shaft, tip])
    c = np.full((len(arrow.faces), 4), [255, 60, 60, 255], dtype=np.uint8)
    arrow.visual = trimesh.visual.ColorVisuals(mesh=arrow, face_colors=c)
    return arrow


def _evaluate_orientation(mesh: trimesh.Trimesh,
                          direction: np.ndarray,
                          std_down: np.ndarray,
                          overhang_angle_deg: float):
    """Rotate `mesh` so that `direction` points along std_down, drop it onto
    the plate, and return (rotated_mesh, overhang_stats)."""
    R = _rotation_to_align(direction, std_down)
    m = mesh.copy()
    m.apply_transform(R)
    c = m.centroid
    m.apply_translation([-c[0], -c[1], -m.bounds[0][2]])
    stats = detect_overhangs(m, std_down, overhang_angle_deg)
    return m, stats


def export_overhang_comparison(mesh: trimesh.Trimesh,
                               selected_normal: np.ndarray,
                               output_path: str,
                               overhang_angle_deg: float = 45.0,
                               n_candidates: int = 200,
                               flat_surfaces: list = None) -> dict:
    std_down = np.array([0.0, 0.0, -1.0])

    mesh_before = mesh.copy()
    c = mesh_before.centroid
    mesh_before.apply_translation([-c[0], -c[1], -mesh_before.bounds[0][2]])
    before      = detect_overhangs(mesh_before, std_down, overhang_angle_deg)

    print(f"  Searching best orientation ({n_candidates} candidates) …")
    ref_scale        = np.linalg.norm(mesh.bounding_box.extents)

    # Build the spatial index ONCE and reuse it for both the 360° search
    # and for scoring every other candidate orientation below (as-loaded,
    # detected flat surface, flat-groups). Previously each of those ~8
    # candidate evaluations rebuilt a full RayMeshIntersector from scratch
    # inside _score_orientation()/detect_overhangs() — by far the most
    # expensive step on a 150k+ triangle mesh — even though the mesh
    # geometry never changes, only the candidate "down" direction does.
    pc               = _precompute_orientation_data(mesh)
    searched_dir, _, pc = find_best_orientation(mesh, n_candidates, overhang_angle_deg, pc=pc)
    selected_base    = selected_normal / np.linalg.norm(selected_normal)

    # Evaluate every real candidate orientation on EQUAL footing using the
    # SAME composite score _score_orientation() uses internally during the
    # 360-degree search -- not raw overhang percentage. This fixes a real
    # bug: overhang percentage alone barely differs between a genuinely
    # upright, stable pose and a tumbled/sideways one on organic/sculpted
    # geometry, because curved surfaces are largely self-supporting at
    # almost any angle. An earlier version of this function only switched
    # away from the as-loaded (whatever-tilt-the-STL-was-authored-in)
    # orientation if overhang_pct improved by >=1 percentage point, which
    # this near-tie in overhang % almost never triggered -- so the model
    # was left standing in its raw, often sideways, file orientation even
    # though the 360-degree search had already found a genuinely upright,
    # flat-based, well-balanced pose.
    candidates = {
        "as-loaded orientation":   std_down,
        "detected flat surface":   selected_base,
        "360° orientation search": searched_dir,
    }

    # Physically-disconnected but coplanar flat patches (e.g. 4 separate
    # paw pads on 4 separate legs) are combined here into single
    # multi-patch base candidates, and tested EXACTLY -- not hoped-for
    # via the 200-sample 360-degree search, which can miss the precise
    # angle needed for widely-spaced contact points to land in the same
    # plane simultaneously (a tiny angular error is amplified by the
    # horizontal distance between legs). Testing the group's own
    # measured-from-mesh normal directly guarantees an exact match when
    # one exists.
    if flat_surfaces:
        groups = _group_flat_surfaces_by_normal(flat_surfaces)
        for g in groups[:4]:
            label = f"flat-group ({g['n_patches']} patch(es), {g['total_area']:.0f}mm²)"
            candidates[label] = g["normal"]

    # ── Fast pre-screen using the SAME composite score as
    # find_best_orientation()/_score_orientation(), but computed via
    # _fast_score_orientation() (no mesh rotation, no rebuilt spatial
    # index — see _precompute_orientation_data() docstring for why this
    # is exact, not an approximation). This picks the winning candidate
    # in a handful of vectorized numpy calls; only the ONE winning
    # direction then gets an actual rotated mesh built below, instead of
    # rotating + re-indexing the whole mesh once per candidate.
    best_label      = "as-loaded orientation"
    best_score      = -1e30
    best_has_base   = False
    best_direction  = std_down
    for label, direction in candidates.items():
        pct_c, has_base, score_c = _fast_score_orientation(
            pc, direction, overhang_angle_deg, ref_scale)

        # Same HARD preference as find_best_orientation: a real flat base
        # always beats a tip/point-balanced pose, regardless of score.
        # Only compare on score within the same has_real_base tier.
        better = (has_base and not best_has_base) or \
                 (has_base == best_has_base and score_c > best_score)

        if better:
            best_score     = score_c
            best_has_base  = has_base
            best_label     = label
            best_direction = direction

    optimised = best_label != "as-loaded orientation"
    if not optimised:
        mesh_after, after = mesh_before, before
    else:
        mesh_after, after = _evaluate_orientation(
            mesh, best_direction, std_down, overhang_angle_deg)

    improvement = before["overhang_pct"] - after["overhang_pct"]

    if not optimised:
        print(f"  As-loaded orientation already scores best — keeping it.")
    else:
        print(f"  Best orientation found via: {best_label}  "
              f"({improvement:+.1f}% overhang vs. as-loaded)")

    gap    = max(mesh_before.bounding_box.extents[0],
                 mesh_after.bounding_box.extents[0]) * 0.6
    offset = max(mesh_before.bounding_box.extents[0],
                 mesh_after.bounding_box.extents[0]) + gap

    colored_before = _color_mesh(mesh_before, before["mask"])
    colored_after  = _color_mesh(mesh_after,  after["mask"])
    T_offset = np.eye(4); T_offset[0,3] = offset
    colored_after.apply_transform(T_offset)

    plate_before = _make_ground_plane(mesh_before, offset_x=0)
    plate_after  = _make_ground_plane(mesh_after,  offset_x=offset)
    arrow_before = _make_down_arrow(mesh_before, offset_x=0)
    arrow_after  = _make_down_arrow(mesh_after,  offset_x=offset)

    # ── Ground-contact reality check on the FINAL orientation ──────────
    # A great many organic/sculpted models (this statue included) don't
    # have a real flat base in ANY orientation - they balance on a point
    # or a thin edge. That is a fact about the geometry, not a detection
    # failure. Support pillar auto-generation has been removed for now;
    # this is reported as an informational note instead.
    gc_after    = analyze_ground_contact(mesh_after)
    export_mesh = mesh_after

    scene_items = [
        colored_before, plate_before, arrow_before,
        colored_after,  plate_after,  arrow_after,
    ]

    print(f"\n  {'─'*55}")
    print(f"  OVERHANG COMPARISON — interactive 3D viewer")
    print(f"  {'─'*55}")
    print(f"\n  WHAT YOU WILL SEE:")
    print(f"    LEFT  model = BEFORE (as-loaded, raw orientation)")
    if optimised:
        print(f"    RIGHT model = AFTER  (auto-optimised — {improvement:.1f}% less overhang)")
    else:
        print(f"    RIGHT model = SAME   (original is already optimal)")
    print(f"\n  ELEMENTS IN THE VIEWER:")
    print(f"    Grey flat surface = build plate (where model sits during printing)")
    print(f"    Red arrow above   = print direction (DOWN toward the plate)")
    print(f"\n  COLOR KEY:")
    print(f"    BLUE  = base — this face is in genuine physical contact with the plate")
    print(f"    RED   = overhang — needs support during printing")
    print(f"    GREEN = safe — self-supporting, no support needed")
    print(f"\n  RESULTS:")
    print(f"    BEFORE : {before['overhang_pct']:5.1f}% of surface overhangs")
    print(f"    AFTER  : {after['overhang_pct']:5.1f}% of surface overhangs")
    if optimised:
        print(f"    IMPROVEMENT : {improvement:.1f}% less overhang after reorientation")
    else:
        print(f"    Already optimal — no reorientation needed.")
    if not gc_after["has_real_base"]:
        n_blobs = len(gc_after["blobs"])
        print(f"\n  ⚠ NO REAL FLAT BASE in the final orientation — this is common")
        print(f"    for organic/sculpted geometry and is not a bug. The model")
        print(f"    rests on {n_blobs} point/edge contact location(s).")
        print(f"    Support pillar auto-generation is currently disabled —")
        print(f"    plan supports for these contact points in your slicer.")
    print(f"\n  Opening viewer … (close the window to continue)")

    scene = trimesh.Scene(scene_items)

    # Explicit near/far camera clipping, scaled to THIS scene's own size.
    # trimesh's default camera far-clip is a fixed 1000 units. For any
    # statue whose bounding box (or the side-by-side before/after scene,
    # which is roughly 2x as wide as the model) approaches or exceeds
    # that in mm -- as commonly happens with larger prints -- the far
    # plane can end up closer than the model itself, silently clipping
    # the whole mesh out of view (a blank/white viewer or screenshot,
    # not a crash). Scaling both planes to the scene's own diagonal
    # avoids this regardless of whether the statue is 50mm or 1000mm.
    scene.set_camera()
    scene_scale = max(float(np.linalg.norm(scene.extents)), 1.0)
    scene.camera.z_near = max(scene_scale * 0.001, 1e-3)
    scene.camera.z_far  = scene_scale * 10.0

    scene.show()

    stl_file = output_path + "_optimized.stl"
    export_mesh.export(stl_file)
    print(f"\n  Optimised STL saved : {os.path.basename(stl_file)}")
    print(f"  → Import into Cura / Materialise Magics / PrusaSlicer")

    return {
        "before_pct":     before["overhang_pct"],
        "after_pct":      after["overhang_pct"],
        "optimised":      optimised,
        "stl_file":       stl_file,
        "best_label":     best_label if optimised else "as-loaded orientation",
        "has_real_base":  gc_after["has_real_base"],
    }


def _prompt_for_model() -> tuple:
    """
    Keeps asking for a file path until load_model() actually succeeds on
    it, instead of silently falling back to a demo box (or crashing on
    a bad path). Ctrl+C / Ctrl+D exits cleanly.
    """
    filepath = sys.argv[1] if len(sys.argv) >= 2 else None

    while True:
        if filepath is None:
            print("  Usage: python surface_analyzer.py <model.stl>")
            try:
                filepath = input("  Enter path to a model file (.stl/.obj/.ply/...): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  No file provided — exiting.")
                sys.exit(0)
            filepath = filepath.strip('"').strip("'")
            if not filepath:
                filepath = None
                continue

        try:
            mesh = load_model(filepath)
            return filepath, mesh
        except Exception as e:
            print(f"\n  ✗ Could not load '{filepath}': {e}")
            print("  Please provide a valid, existing mesh file.\n")
            filepath = None


def main():
    filepath, mesh = _prompt_for_model()

   # print("  [1/5] Labelling flat vs curved faces …")
    labels, adj  = label_faces(mesh, FLATNESS_ANGLE_DEG, CURVE_ANGLE_DEG)
    #flat_count   = int((labels == 'flat').sum())
    #curved_count = int((labels == 'curved').sum())
    #print(f"        Flat faces   : {flat_count:,}")
    #print(f"        Curved faces : {curved_count:,}")

    #print("  [2/5] Grouping curved regions …")
    curved_regions = flood_fill_curved(mesh, labels, adj, MIN_CURVE_FACES)
    #print(f"        Curved regions found : {len(curved_regions)}")

    #print("  [3/5] Clustering flat surfaces …")
    flat_surfaces = cluster_flat_faces(mesh, labels, FLATNESS_ANGLE_DEG, adj=adj)
   # print(f"        Flat surfaces found  : {len(flat_surfaces)}")

    if not flat_surfaces:
        print("\n  No flat surfaces detected on this model.")
        print("  Searching for the best artificial base location instead …\n")
        cut = suggest_artificial_base(mesh)
        if cut is None:
            print("\n  Could not compute a cross-section. The model may not")
            print("  be watertight enough for slicing analysis.\n")
        else:
            print_artificial_base_plan(cut, mesh)
        sys.exit(0)

    all_surfaces = flat_surfaces + curved_regions

   # print("  [4/5] Computing geometry …")
    all_surfaces = compute_surface_properties(mesh, all_surfaces)

    #print("  [5/5] Scoring flat surfaces …")
    all_surfaces = score_for_metal_printing(mesh, all_surfaces)

    print_report(all_surfaces)
    selected = interactive_selection(all_surfaces)

    # ── Sanity check: does the chosen flat surface actually make a
    #    good base, or is it just an incidental small flat patch on an
    #    organic/sculpted mesh? ──────────────────────────────────────
    std_down = np.array([0.0, 0.0, -1.0])
    n = selected["normal"] / np.linalg.norm(selected["normal"])
    R = _rotation_to_align(n, std_down)
    m_check = mesh.copy()
    m_check.apply_transform(R)
    m_check.apply_translation([0, 0, -m_check.bounds[0][2]])
    check_stats = detect_overhangs(m_check, std_down, 45.0)

    footprint_frac = selected["projected_area"] / (
        mesh.bounding_box.extents[0] * mesh.bounding_box.extents[1])

    BAD_OVERHANG_PCT   = 30.0
    TINY_FOOTPRINT_FRAC = 0.05

    if check_stats["overhang_pct"] > BAD_OVERHANG_PCT or footprint_frac < TINY_FOOTPRINT_FRAC:
        print(f"\n the detected flat surface only covers "
              f"{footprint_frac*100:.1f}% of the model's footprint and "
              f"gives {check_stats['overhang_pct']:.1f}% overhang.")
       

    print_final_plan(selected, mesh)

    base_name   = os.path.splitext(os.path.basename(filepath))[0]
    output_path = os.path.join(os.getcwd(), base_name)

    print("\n  Generating overhang analysis …")
    overhang_result = export_overhang_comparison(
        mesh,
        selected_normal    = selected["normal"],
        output_path        = output_path,
        overhang_angle_deg = 45.0,
        n_candidates       = 200,
        flat_surfaces      = [s for s in all_surfaces if s["type"] == "flat"],
    )

    print(f"\n  Overhang summary:")
    print(f"    Before : {overhang_result['before_pct']:.1f}%")
    print(f"    After  : {overhang_result['after_pct']:.1f}%")
    reduction = overhang_result['before_pct'] - overhang_result['after_pct']
    if reduction > 1.0:
        print(f"    Improvement : {reduction:.1f}% less overhang after reorientation")
        print(f"    Won via     : {overhang_result['best_label']}")
    else:
        print(f"    Already optimal — no reorientation needed.")
    if overhang_result["has_real_base"]:
        print(f"    Base   : genuine flat contact — no supports needed")
    else:
        print(f"    Base   : point/edge contact — plan slicer supports for this")
    print(f"\n  Output files:")
    print(f"    STL  : {overhang_result['stl_file']}")
    print(f"\n{'═'*60}\n")


if __name__ == "__main__":
    main()
