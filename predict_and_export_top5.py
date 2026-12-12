"""
predict_and_export_top5.py
────────────────────────────
Same production pipeline as predict_and_export.py (load → cheap geometry
steps → ML-instant candidate search → real raycast verification of the
winner) but instead of committing to a single "best" orientation, this
keeps the top K (default 5) genuinely distinct candidates and lets the
user pick interactively.

WHAT'S NEW vs. predict_and_export.py
-------------------------------------
1. select_top_orientations()
   Builds one shared candidate pool (ML top picks + detected flat
   surface + flat-groups + as-loaded), cheap-scores ALL of them with
   Trial.py's real _fast_score_orientation (shared intersector, no
   raycasting-per-candidate cost), then keeps the K candidates that are
   BOTH good and angularly distinct from each other (so you don't end
   up with 5 near-identical tilts of the same pose).

   Ranking key, per your request, is "flat base first, surface area
   second":
     - candidates WITH a real flat base always outrank ones without,
       exactly like Trial.py's own find_best_orientation() hard rule.
     - within each group, ranked by the REAL contact/base surface area
       (measured after actually rotating the mesh — analyze_ground_contact,
       not the cheap estimate), since a bigger flat contact patch means a
       more physically stable, more printable base.

   Each of the K survivors is then given the SAME real treatment
   Trial.py gives its single winner — real rotation, real raycast
   overhang check, real ground-contact analysis, individually exported
   STL — so nothing about the final K is "just trusted from the ML
   model"; the model only narrows a huge search space down to a
   shortlist worth verifying.

2. export_interactive_html()
   Writes ONE self-contained .html file with a three.js viewer: five
   option cards (rank, label, overhang %, base area, has-base badge) —
   click a card and the 3D view swaps to that orientation, colored
   exactly like Trial.py's own viewer (blue = base, red = overhang,
   green = safe), with orbit/zoom/pan. No server needed — open the
   file directly in a browser. (Needs internet once, to pull three.js
   from a CDN.)

USAGE
-----
    python predict_and_export_top5.py --analyzer-path Trial.py \
        --model orientation_scorer.json --file new_part.stl \
        --out-dir ./oriented_output --top-k 5
"""

import argparse
import base64
import importlib.util
import json
import os
import time

import numpy as np
import trimesh


ANGLE_BIN_EDGES = np.array([0, 15, 30, 45, 60, 80, 100, 120, 135, 150, 165, 180])


# ─────────────────────────────────────────────────────────────────────
#  Unchanged from predict_and_export.py
# ─────────────────────────────────────────────────────────────────────
def golden_spiral_directions(n: int) -> np.ndarray:
    golden = np.pi * (3.0 - np.sqrt(5.0))
    idx = np.arange(n)
    y = 1.0 - (idx / max(n - 1, 1)) * 2.0
    r = np.sqrt(np.maximum(1.0 - y ** 2, 0.0))
    theta = golden * idx
    return np.column_stack([np.cos(theta) * r, np.sin(theta) * r, y])


def extract_features(pc: dict, d: np.ndarray, overhang_angle_deg: float = 45.0) -> np.ndarray:
    V, faces = pc["vertices"], pc["faces"]
    normals = pc["face_normals"]
    areas = pc["face_areas"]
    diag = pc["bbox_diag"]
    com = pc["com"]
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
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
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


# ─────────────────────────────────────────────────────────────────────
#  NEW: shortlist selection
# ─────────────────────────────────────────────────────────────────────
def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def build_candidate_pool(sa, pc, mesh, ml_model, flat_surfaces, selected_flat,
                          n_ml_candidates: int, overhang_angle_deg: float):
    """Same candidate sources predict_and_export.py compares (ML search
    directions + detected flat surface + flat-groups + as-loaded), kept
    as a single labelled pool instead of collapsing straight to one
    winner."""
    std_down = np.array([0.0, 0.0, -1.0])
    dirs = golden_spiral_directions(n_ml_candidates)
    feats = np.array([extract_features(pc, d, overhang_angle_deg) for d in dirs])
    predicted_scores = ml_model.predict(feats)

    pool = []
    # Take every ML candidate, not just the argmax — the diversity/ranking
    # step below decides which ones actually make the top-K, using the
    # REAL fast-scorer rather than the model's own predicted score.
    order = np.argsort(-predicted_scores)
    for rank, i in enumerate(order):
        d = dirs[i] / np.linalg.norm(dirs[i])
        desc = sa.describe_normal(d) if hasattr(sa, "describe_normal") else ""
        label = f"ML-predicted ({desc})" if desc else f"ML candidate #{rank + 1}"
        pool.append((label, d))

    pool.append(("as-loaded orientation", std_down))

    if selected_flat is not None:
        n = selected_flat["normal"] / np.linalg.norm(selected_flat["normal"])
        pool.append(("detected flat surface", n))

    groups = sa._group_flat_surfaces_by_normal(flat_surfaces) if flat_surfaces else []
    seen_normals = []
    for g in sorted(groups, key=lambda x: -x["total_area"]):
        n = g["normal"] / np.linalg.norm(g["normal"])
        if not any(np.allclose(n, s, atol=1e-3) for s in seen_normals):
            desc = sa.describe_normal(n) if hasattr(sa, "describe_normal") else ""
            pool.append((f"flat-group ({g['total_area']:.0f}mm\u00b2, {desc})" if desc
                         else f"flat-group ({g['total_area']:.0f}mm\u00b2)", n))
            seen_normals.append(n)

    return pool


def select_top_orientations(sa, pc, mesh, pool, overhang_angle_deg: float, ref_scale: float,
                             top_k: int = 5, min_angle_sep_deg: float = 20.0):
    """
    Cheap-scores the whole pool with Trial.py's real (shared-intersector)
    _fast_score_orientation, then greedily keeps up to top_k candidates
    that are angularly separated by at least min_angle_sep_deg from every
    candidate already kept — so "5 predictions" means 5 meaningfully
    different build orientations, not 5 near-duplicates of the same tilt.

    Sort key mirrors Trial.py's own hard rule in find_best_orientation():
    has_real_base always beats not-has_real_base; ties broken by the
    composite score (which itself factors in overhang%, stability and
    build height).
    """
    scored = []
    seen_dirs = []
    for label, d in pool:
        # Skip near-duplicate directions inside the pool itself before we
        # even bother scoring them twice (several ML candidates can land
        # within a fraction of a degree of each other near the poles).
        if any(_angle_between(d, s) < 1.0 for s in seen_dirs):
            continue
        seen_dirs.append(d)
        pct, has_base, score = sa._fast_score_orientation(pc, d, overhang_angle_deg, ref_scale)
        scored.append({"label": label, "direction": d, "cheap_pct": pct,
                        "cheap_has_base": has_base, "cheap_score": score})

    scored.sort(key=lambda c: (c["cheap_has_base"], c["cheap_score"]), reverse=True)

    chosen = []
    for c in scored:
        if all(_angle_between(c["direction"], ch["direction"]) >= min_angle_sep_deg for ch in chosen):
            chosen.append(c)
        if len(chosen) == top_k:
            break

    # If the model/geometry didn't offer enough angularly-distinct good
    # options (e.g. a very simple part with one obvious orientation),
    # relax the separation requirement rather than returning fewer than
    # requested.
    if len(chosen) < top_k:
        for c in scored:
            if c in chosen:
                continue
            chosen.append(c)
            if len(chosen) == top_k:
                break

    return chosen


def realize_orientation(sa, mesh, std_down, overhang_angle_deg, candidate, rank):
    """Give one shortlisted candidate the SAME real treatment Trial.py
    gives its single winner: actual rotation, actual raycast overhang
    check, actual ground-contact analysis. Nothing here is predicted."""
    mesh_after, stats = sa._evaluate_orientation(mesh, candidate["direction"], std_down, overhang_angle_deg)
    gc = sa.analyze_ground_contact(mesh_after)
    return {
        "rank": rank,
        "label": candidate["label"],
        "direction": candidate["direction"],
        "mesh": mesh_after,
        "overhang_pct": stats["overhang_pct"],
        "mask": stats["mask"],
        "has_real_base": gc["has_real_base"],
        "contact_area": gc["contact_area"],
        "bbox_xy_area": gc["bbox_xy_area"],
    }


# ─────────────────────────────────────────────────────────────────────
#  NEW: interactive HTML with click-to-preview
# ─────────────────────────────────────────────────────────────────────
def _flat_positions_colors(sa, mesh, mask):
    """Positions + per-vertex colors for one colored, non-indexed
    triangle soup — same coloring convention as Trial.py's _color_mesh
    (blue=base / red=overhang / green=safe)."""
    colored = sa._color_mesh(mesh, mask)
    positions = colored.vertices.astype(np.float32)
    colors = (colored.visual.vertex_colors[:, :3].astype(np.float32)) / 255.0
    return positions, colors


def _flat_positions(mesh) -> np.ndarray:
    return mesh.triangles.reshape(-1, 3).astype(np.float32)


def _find_vendor_file(vendor_dir, filename):
    """Look for a locally-cached three.js asset so the generated HTML can
    be fully offline. Search order: explicit --vendor-dir, a 'vendor'
    folder next to this script, then './vendor'."""
    candidates = []
    if vendor_dir:
        candidates.append(os.path.join(vendor_dir, filename))
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(script_dir, "vendor", filename))
    candidates.append(os.path.join(os.getcwd(), "vendor", filename))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def export_interactive_html(sa, mesh_before, before_stats, results, out_path,
                             overhang_angle_deg: float, vendor_dir: str = None):
    """
    Self-contained HTML file. Left sidebar = up to top_k option cards;
    clicking one swaps the 3D view to that orientation's real, verified
    geometry. Colors match Trial.py's own viewer exactly (blue=base /
    red=overhang / green=safe).

    OFFLINE BY DEFAULT: if vendor/three.min.js and vendor/OrbitControls.js
    are found next to this script (or via --vendor-dir), their source is
    embedded directly into the HTML — the resulting file then needs no
    internet connection at all, ever, to open and use. If those files
    aren't found, falls back to loading three.js from a CDN instead (so
    the tool still works out of the box), and prints a warning explaining
    how to go fully offline.
    """
    three_path = _find_vendor_file(vendor_dir, "three.min.js")
    orbit_path = _find_vendor_file(vendor_dir, "OrbitControls.js")

    if three_path and orbit_path:
        with open(three_path, "r", encoding="utf-8") as f:
            three_js = f.read().replace("</script>", "<\\/script>")
        with open(orbit_path, "r", encoding="utf-8") as f:
            orbit_js = f.read().replace("</script>", "<\\/script>")
        script_tags = f"<script>{three_js}</script>\n<script>{orbit_js}</script>"
        offline = True
    else:
        script_tags = (
            '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>\n'
            '<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>'
        )
        offline = False
        print("\n[!] vendor/three.min.js + vendor/OrbitControls.js not found next to this "
              "script — the HTML will load three.js from a CDN instead, so opening it will "
              "need an internet connection. To make the HTML fully offline: run\n"
              "      npm install three@0.128.0\n"
              "    then copy node_modules/three/build/three.min.js and "
              "node_modules/three/examples/js/controls/OrbitControls.js\n"
              "    into a 'vendor' folder next to this script, and re-run.")

    orientations_js = []
    for r in results:
        positions, colors = _flat_positions_colors(sa, r["mesh"], r["mask"])
        plate = sa._make_ground_plane(r["mesh"], offset_x=0)
        arrow = sa._make_down_arrow(r["mesh"], offset_x=0)
        base_pct = 100.0 * r["contact_area"] / max(r["bbox_xy_area"], 1e-9)
        orientations_js.append({
            "rank": r["rank"],
            "label": r["label"],
            "overhangPct": round(float(r["overhang_pct"]), 2),
            "hasBase": bool(r["has_real_base"]),
            "contactArea": round(float(r["contact_area"]), 1),
            "basePct": round(base_pct, 2),
            "positions": positions.flatten().round(4).tolist(),
            "colors": colors.flatten().round(3).tolist(),
            "platePositions": _flat_positions(plate).flatten().round(4).tolist(),
            "arrowPositions": _flat_positions(arrow).flatten().round(4).tolist(),
        })

    data_json = json.dumps(orientations_js)

    html = HTML_TEMPLATE.replace("__SCRIPT_TAGS__", script_tags) \
                         .replace("__ORIENTATIONS_JSON__", data_json) \
                         .replace("__OVERHANG_ANGLE__", str(overhang_angle_deg))

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    return offline


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Build orientation shortlist</title>
__SCRIPT_TAGS__
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, Segoe UI, Roboto, sans-serif; background: #14151a; color: #e8e8ec; }
  #app { display: flex; height: 100vh; }
  #sidebar { width: 340px; overflow-y: auto; padding: 16px; background: #1b1c22; border-right: 1px solid #2a2b33; }
  #sidebar h1 { font-size: 16px; margin: 0 0 4px; }
  #sidebar p.sub { font-size: 12px; color: #9a9aa5; margin: 0 0 16px; }
  .card { border: 1px solid #2f3038; border-radius: 10px; padding: 12px; margin-bottom: 10px; cursor: pointer; background: #212229; transition: border-color .15s, background .15s; }
  .card:hover { border-color: #5b6cff; }
  .card.active { border-color: #5b6cff; background: #23263a; }
  .card .rank { font-size: 11px; color: #7d7e88; letter-spacing: .04em; text-transform: uppercase; }
  .card .label { font-size: 14px; font-weight: 600; margin: 2px 0 8px; }
  .row { display: flex; justify-content: space-between; font-size: 12px; color: #c3c4cd; margin-bottom: 3px; }
  .row .v { font-weight: 600; color: #fff; }
  .badge { display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 999px; margin-top: 6px; }
  .badge.yes { background: #14351f; color: #6fe08a; }
  .badge.no  { background: #3a1c1c; color: #f08a8a; }
  #legend { margin-top: 18px; font-size: 12px; color: #b7b8c2; line-height: 1.9; }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
  #viewer { flex: 1; position: relative; }
  #hint { position: absolute; bottom: 10px; left: 14px; font-size: 11px; color: #7d7e88; }
</style>
</head>
<body>
<div id="app">
  <div id="sidebar">
    <h1>Build orientation shortlist</h1>
    <p class="sub">Ranked by flat base first, base surface area second. Click a card to preview it.</p>
    <div id="cards"></div>
    <div id="legend">
      <div><span class="swatch" style="background:#3264dc"></span>Base — real plate contact</div>
      <div><span class="swatch" style="background:#dc3232"></span>Overhang — needs support</div>
      <div><span class="swatch" style="background:#32c832"></span>Safe — self-supporting</div>
    </div>
  </div>
  <div id="viewer">
    <div id="hint">drag to orbit · scroll to zoom · right-drag to pan</div>
  </div>
</div>

<script>
const ORIENTATIONS = __ORIENTATIONS_JSON__;
const OVERHANG_ANGLE = __OVERHANG_ANGLE__;

const viewerEl = document.getElementById('viewer');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x14151a);

const camera = new THREE.PerspectiveCamera(45, viewerEl.clientWidth / viewerEl.clientHeight, 0.1, 100000);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(viewerEl.clientWidth, viewerEl.clientHeight);
viewerEl.appendChild(renderer.domElement);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const key = new THREE.DirectionalLight(0xffffff, 0.9);
key.position.set(1, 2, 1.5);
scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.35);
fill.position.set(-1.5, -1, -1);
scene.add(fill);

let currentGroup = null;

function buildMesh(positions, colors) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.6, metalness: 0.05 });
  return new THREE.Mesh(geo, mat);
}

function buildSolid(positions, hex) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({ color: hex, roughness: 0.9, transparent: true, opacity: 0.55, side: THREE.DoubleSide });
  return new THREE.Mesh(geo, mat);
}

function frameCamera(object3d) {
  const box = new THREE.Box3().setFromObject(object3d);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z) || 1;
  const dist = maxDim * 1.8;
  camera.near = maxDim / 100;
  camera.far = maxDim * 50;
  camera.updateProjectionMatrix();
  camera.position.set(center.x + dist * 0.6, center.y - dist * 0.9, center.z + dist * 0.6);
  controls.target.copy(center);
  controls.update();
}

function showOrientation(o) {
  if (currentGroup) scene.remove(currentGroup);
  const group = new THREE.Group();
  group.add(buildMesh(o.positions, o.colors));
  group.add(buildSolid(o.platePositions, 0xa0a0a0));
  group.add(buildSolid(o.arrowPositions, 0xff3c3c));
  scene.add(group);
  currentGroup = group;
  frameCamera(group);

  document.querySelectorAll('.card').forEach(c => c.classList.toggle('active', +c.dataset.rank === o.rank));
}

function renderCards() {
  const wrap = document.getElementById('cards');
  wrap.innerHTML = '';
  ORIENTATIONS.forEach(o => {
    const card = document.createElement('div');
    card.className = 'card';
    card.dataset.rank = o.rank;
    card.innerHTML = `
      <div class="rank">Option ${o.rank}</div>
      <div class="label">${o.label}</div>
      <div class="row"><span>Overhang (&lt;${OVERHANG_ANGLE}&deg;)</span><span class="v">${o.overhangPct}%</span></div>
      <div class="row"><span>Base contact area</span><span class="v">${o.contactArea} mm&sup2;</span></div>
      <div class="row"><span>Base vs. footprint</span><span class="v">${o.basePct}%</span></div>
      <span class="badge ${o.hasBase ? 'yes' : 'no'}">${o.hasBase ? 'Real flat base' : 'No flat base'}</span>
    `;
    card.addEventListener('click', () => showOrientation(o));
    wrap.appendChild(card);
  });
}

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

window.addEventListener('resize', () => {
  camera.aspect = viewerEl.clientWidth / viewerEl.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(viewerEl.clientWidth, viewerEl.clientHeight);
});

renderCards();
if (ORIENTATIONS.length) showOrientation(ORIENTATIONS[0]);
animate();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyzer-path", default="Trial.py")
    ap.add_argument("--model", default="orientation_scorer.json")
    ap.add_argument("--file", required=True)
    ap.add_argument("--out-dir", default="./oriented_output")
    ap.add_argument("--n-candidates", type=int, default=200,
                     help="How many ML search directions to evaluate before shortlisting.")
    ap.add_argument("--top-k", type=int, default=5,
                     help="How many distinct orientations to shortlist.")
    ap.add_argument("--min-angle-sep-deg", type=float, default=20.0,
                     help="Minimum angular separation enforced between shortlisted directions.")
    ap.add_argument("--overhang-angle-deg", type=float, default=45.0)
    ap.add_argument("--html-out", default=None,
                     help="Path for the interactive HTML preview (default: <out-dir>/<file>_top5.html)")
    ap.add_argument("--vendor-dir", default=None,
                     help="Folder containing three.min.js + OrbitControls.js to embed for a fully "
                          "offline HTML (default: looks for a 'vendor' folder next to this script).")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("surface_analyzer", args.analyzer_path)
    sa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sa)

    ml_model = load_ml_model(args.model)

    mesh = sa.load_model(args.file)
    pc = sa._precompute_orientation_data(mesh)
    ref_scale = float(np.linalg.norm(mesh.bounding_box.extents))
    std_down = np.array([0.0, 0.0, -1.0])

    # Cheap, non-raycasting geometry steps — identical to Trial.py's main()
    labels, adj = sa.label_faces(mesh, sa.FLATNESS_ANGLE_DEG, sa.CURVE_ANGLE_DEG)
    flat_surfaces = sa.cluster_flat_faces(mesh, labels, sa.FLATNESS_ANGLE_DEG, adj=adj)
    curved_regions = sa.flood_fill_curved(mesh, labels, adj, sa.MIN_CURVE_FACES)
    all_surfaces = sa.compute_surface_properties(mesh, flat_surfaces + curved_regions)
    all_surfaces = sa.score_for_metal_printing(mesh, all_surfaces)
    flat_ranked = [s for s in all_surfaces if s["type"] == "flat"]
    selected = next((s for s in flat_ranked if s.get("rank") == 1), None)

    t0 = time.perf_counter()
    pool = build_candidate_pool(sa, pc, mesh, ml_model, flat_surfaces, selected,
                                 args.n_candidates, args.overhang_angle_deg)
    shortlist = select_top_orientations(sa, pc, mesh, pool, args.overhang_angle_deg, ref_scale,
                                         top_k=args.top_k, min_angle_sep_deg=args.min_angle_sep_deg)
    search_time = time.perf_counter() - t0

    # Real rotation + real raycast overhang check + real ground-contact
    # analysis for EVERY shortlisted candidate (not just one winner).
    results = [realize_orientation(sa, mesh, std_down, args.overhang_angle_deg, c, i + 1)
               for i, c in enumerate(shortlist)]

    # Final ranking = flat base first, then real base surface area — this
    # can reorder vs. the cheap pre-filter above, since it now uses the
    # REAL (post-rotation) contact area rather than the cheap estimate.
    results.sort(key=lambda r: (r["has_real_base"], r["contact_area"]), reverse=True)
    for i, r in enumerate(results):
        r["rank"] = i + 1

    os.makedirs(args.out_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.file))[0]

    print(f"\nShortlisted {len(results)} orientations in {search_time * 1000:.1f}ms "
          f"(ML search + cheap real scoring; raycast verification only on the shortlist)\n")
    print(f"{'#':>2s}  {'label':32s} {'overhang%':>10s} {'base area':>12s} {'has_base':>9s}  file")
    for r in results:
        out_path = os.path.join(args.out_dir, f"{base_name}_option{r['rank']}.stl")
        r["mesh"].export(out_path)
        print(f"{r['rank']:>2d}  {r['label']:32s} {r['overhang_pct']:10.2f} "
              f"{r['contact_area']:10.1f}mm\u00b2 {str(r['has_real_base']):>9s}  {out_path}")

    html_out = args.html_out or os.path.join(args.out_dir, f"{base_name}_top{args.top_k}.html")
    offline = export_interactive_html(sa, mesh, None, results, html_out, args.overhang_angle_deg,
                                       vendor_dir=args.vendor_dir)
    print(f"\nInteractive preview: {html_out}")
    if offline:
        print("Fully offline — open it in any browser, no internet connection needed.")
    else:
        print("Open it in a browser — click any option to preview that orientation "
              "(needs internet once, to load three.js from a CDN).")


if __name__ == "__main__":
    main()
