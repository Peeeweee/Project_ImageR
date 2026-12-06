"""
Persistent Replicate Storage (Local saved_datasets/ + GitHub `data-sync` branch).

- On local machines: writes `saved_datasets/<RepName>/seed.json` + `images/*` directly to disk.
- On cloud deployments (Render Free Tier with ephemeral disk): if `GITHUB_TOKEN` is configured,
  pushes `saved_datasets/<RepName>/seed.json` and any new images to the `data-sync` branch on GitHub
  (which does NOT trigger a Render redeploy!). On every startup / redeploy, `pull_cloud_datasets_to_local()`
  restores any replicates from `data-sync` so zero work is ever lost across deployments!
- Also provides debounced background auto-sync (`schedule_background_sync`) so labmate edits are
  automatically saved to disk + GitHub without blocking UI interactions.
"""
import base64
import gc
import hashlib
import json
import os
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .config import BASE_DIR

GITHUB_REPO = os.environ.get("GITHUB_REPO", "Peeeweee/Project_ImageR")
GITHUB_DATA_BRANCH = os.environ.get("GITHUB_DATA_BRANCH", "data-sync")
SERVER_BOOT_ID = uuid.uuid4().hex[:12]

_sync_lock = threading.Lock()
_gh_push_lock = threading.Lock()
_sync_timers: Dict[int, threading.Timer] = {}
_gh_session = requests.Session()
_data_branch_verified = False
_known_remote_images: Dict[str, set[str]] = {}
_known_file_sha: Dict[str, str] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_cloud_sync_enabled() -> bool:
    return bool(os.environ.get("GITHUB_TOKEN", "").strip())


def _safe_slug(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("_")
    return cleaned or "replicate"


def _gh_headers(token: Optional[str]) -> Dict[str, str]:
    h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _ensure_data_branch(token: str) -> bool:
    """Ensure `data-sync` branch exists on GitHub (cached after first verified check)."""
    global _data_branch_verified
    if _data_branch_verified:
        return True
    headers = _gh_headers(token)
    ref_url = f"https://api.github.com/repos/{GITHUB_REPO}/git/ref/heads/{GITHUB_DATA_BRANCH}"
    r = _gh_session.get(ref_url, headers=headers, timeout=15)
    if r.status_code == 200:
        _data_branch_verified = True
        return True
    main_r = _gh_session.get(f"https://api.github.com/repos/{GITHUB_REPO}/git/ref/heads/main", headers=headers, timeout=15)
    if main_r.status_code != 200:
        return False
    main_sha = main_r.json()["object"]["sha"]
    create_r = _gh_session.post(
        f"https://api.github.com/repos/{GITHUB_REPO}/git/refs",
        headers=headers,
        json={"ref": f"refs/heads/{GITHUB_DATA_BRANCH}", "sha": main_sha},
        timeout=15,
    )
    ok = create_r.status_code in (200, 201, 422)
    if ok:
        _data_branch_verified = True
    return ok


def _gh_put_file(token: str, repo_path: str, content_bytes: bytes, message: str, skip_if_exists: bool = False) -> bool:
    headers = _gh_headers(token)
    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{repo_path}"
    b64 = base64.b64encode(content_bytes).decode("ascii")
    for attempt in range(3):
        existing_sha = _known_file_sha.get(repo_path) if attempt == 0 else None
        if existing_sha is None:
            get_r = _gh_session.get(url, headers=headers, params={"ref": GITHUB_DATA_BRANCH}, timeout=15)
            if get_r.status_code == 200:
                if skip_if_exists:
                    return True
                existing_sha = get_r.json().get("sha")

        payload: Dict[str, Any] = {
            "message": message,
            "content": b64,
            "branch": GITHUB_DATA_BRANCH,
        }
        if existing_sha:
            payload["sha"] = existing_sha

        put_r = _gh_session.put(url, headers=headers, json=payload, timeout=30)
        if put_r.status_code in (200, 201):
            try:
                new_sha = put_r.json().get("content", {}).get("sha")
                if new_sha:
                    _known_file_sha[repo_path] = new_sha
            except Exception:
                pass
            return True
        if put_r.status_code in (409, 422):
            _known_file_sha.pop(repo_path, None)
            continue
        return False
    return False


def _gh_list_existing_images(token: str, slug: str) -> set[str]:
    """Fetch existing image filenames in saved_datasets/{slug}/images (cached in memory)."""
    cached = _known_remote_images.get(slug)
    if cached is not None:
        return cached
    try:
        r = _gh_session.get(
            f"https://api.github.com/repos/{GITHUB_REPO}/contents/saved_datasets/{slug}/images",
            headers=_gh_headers(token),
            params={"ref": GITHUB_DATA_BRANCH},
            timeout=15,
        )
        if r.status_code == 200 and isinstance(r.json(), list):
            names = {str(e.get("name", "")) for e in r.json() if e.get("type") == "file"}
            _known_remote_images[slug] = names
            return names
        if r.status_code == 404:
            _known_remote_images[slug] = set()
            return set()
    except Exception:
        pass
    return set()


def _gh_atomic_commit_files(token: str, files_to_commit: List[tuple[str, bytes]], message: str) -> bool:
    """
    Commit multiple files (e.g. a newly uploaded folder of 10 images + seed.json) in ONE atomic GitHub commit
    using parallel blob uploads + 1 tree + 1 commit + 1 ref update (~2 seconds total instead of 35 seconds!).
    """
    headers = _gh_headers(token)
    base_api = f"https://api.github.com/repos/{GITHUB_REPO}/git"

    def _create_blob(item: tuple[str, bytes]) -> Optional[tuple[str, str]]:
        repo_path, raw_bytes = item
        r = requests.post(
            f"{base_api}/blobs",
            headers=headers,
            json={"content": base64.b64encode(raw_bytes).decode("ascii"), "encoding": "base64"},
            timeout=30,
        )
        if r.status_code in (200, 201):
            return repo_path, r.json()["sha"]
        return None

    blob_results: List[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_create_blob, files_to_commit):
            if res is None:
                return False
            blob_results.append(res)

    for _attempt in range(2):
        ref_r = requests.get(f"{base_api}/ref/heads/{GITHUB_DATA_BRANCH}", headers=headers, timeout=15)
        if ref_r.status_code != 200:
            return False
        head_sha = ref_r.json()["object"]["sha"]

        commit_r = requests.get(f"{base_api}/commits/{head_sha}", headers=headers, timeout=15)
        if commit_r.status_code != 200:
            return False
        base_tree_sha = commit_r.json()["tree"]["sha"]

        tree_items = [
            {"path": repo_path, "mode": "100644", "type": "blob", "sha": blob_sha}
            for repo_path, blob_sha in blob_results
        ]
        tree_r = requests.post(
            f"{base_api}/trees",
            headers=headers,
            json={"base_tree": base_tree_sha, "tree": tree_items},
            timeout=20,
        )
        if tree_r.status_code not in (200, 201):
            return False
        new_tree_sha = tree_r.json()["sha"]

        new_commit_r = requests.post(
            f"{base_api}/commits",
            headers=headers,
            json={"message": message, "tree": new_tree_sha, "parents": [head_sha]},
            timeout=20,
        )
        if new_commit_r.status_code not in (200, 201):
            return False
        new_commit_sha = new_commit_r.json()["sha"]

        patch_r = requests.patch(
            f"{base_api}/refs/heads/{GITHUB_DATA_BRANCH}",
            headers=headers,
            json={"sha": new_commit_sha, "force": False},
            timeout=15,
        )
        if patch_r.status_code == 200:
            return True
    return False


def _update_deleted_manifest(add_name: Optional[str] = None, remove_name: Optional[str] = None) -> None:
    """Keep `saved_datasets/deleted_seeds.json` in sync locally and on GitHub `data-sync`."""
    saved_root = BASE_DIR / "saved_datasets"
    saved_root.mkdir(parents=True, exist_ok=True)
    manifest_path = saved_root / "deleted_seeds.json"
    items: set[str] = set()
    if manifest_path.exists():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items = {str(x).strip().lower() for x in raw if str(x).strip()}
        except Exception:
            pass
    before = set(items)
    if add_name:
        items.add(add_name.strip().lower())
    if remove_name:
        items.discard(remove_name.strip().lower())
    if items == before and manifest_path.exists():
        return
    manifest_bytes = json.dumps(sorted(items), indent=2).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        try:
            if _ensure_data_branch(token):
                _gh_put_file(
                    token,
                    "saved_datasets/deleted_seeds.json",
                    manifest_bytes,
                    "data: update deleted_seeds manifest",
                    skip_if_exists=False,
                )
        except Exception:
            pass


def delete_replicate_from_cloud(rep_name: str) -> None:
    """Remove local saved_datasets/<slug> and tombstone it on GitHub `data-sync`."""
    slug = _safe_slug(rep_name)
    bundle_dir = BASE_DIR / "saved_datasets" / slug
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir, ignore_errors=True)
    _update_deleted_manifest(add_name=rep_name)


def build_replicate_seed_and_save_local(
    rep: Dict[str, Any],
    fields: List[Dict[str, Any]],
    cells_by_field: Dict[int, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Save replicate to `saved_datasets/<SafeName>/` locally and optionally sync to GitHub `data-sync`."""
    slug = _safe_slug(rep["name"])
    bundle_dir = BASE_DIR / "saved_datasets" / slug
    img_dir = bundle_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    seed_fields = []
    saved_images: List[Path] = []
    total_cells = 0

    for idx, f in enumerate(fields, start=1):
        src_path = Path(f["file_path"])
        ext = src_path.suffix or ".jpg"
        base = _safe_slug(f["name"] or f"Field_{idx}")
        # Include short content hash in bundled filename so renaming fields NEVER collides with old images!
        content_hash = ""
        if src_path.exists():
            try:
                content_hash = "_" + hashlib.sha1(src_path.read_bytes()).hexdigest()[:8]
            except Exception:
                content_hash = ""
        bundled_name = f"{base}{content_hash}{ext}"
        n = 2
        while bundled_name.lower() in used_names:
            bundled_name = f"{base}{content_hash}_{n}{ext}"
            n += 1
        used_names.add(bundled_name.lower())

        dst_img = img_dir / bundled_name
        if src_path.exists() and src_path.resolve() != dst_img.resolve():
            shutil.copy2(src_path, dst_img)
        if dst_img.exists():
            saved_images.append(dst_img)

        cells = cells_by_field.get(f["id"], [])
        total_cells += sum(1 for c in cells if c.get("in_roi", True))
        seed_cells = [
            {
                "cx": c["cx"],
                "cy": c["cy"],
                "bbox": c["bbox"],
                "polygon": c["polygon"],
                "area_px": c["area_px"],
                "equiv_diameter_px": c["equiv_diameter_px"],
                "labels": c["labels"],
                "scores": c.get("scores", {}),
                "metrics": c.get("metrics", {}),
                "is_verified": c.get("is_verified", True),
                "in_roi": c.get("in_roi", True),
            }
            for c in cells
        ]
        seed_fields.append(
            {
                "name": f["name"],
                "filename": f["filename"],
                "bundled_image": bundled_name,
                "width": f["width"],
                "height": f["height"],
                "grid_rows": f["grid_rows"],
                "grid_cols": f["grid_cols"],
                "grid_roi": f["grid_roi"],
                "fov": f["fov"],
                "median_diameter_px": f["median_diameter_px"],
                "analysis_time_ms": f["analysis_time_ms"],
                "model_used": f["model_used"],
                "cells": seed_cells,
            }
        )

    # Clean up stale images from deleted fields in this replicate
    for existing_img in list(img_dir.glob("*")):
        if existing_img.is_file() and existing_img.name.lower() not in used_names:
            existing_img.unlink(missing_ok=True)

    updated_at = rep.get("updated_at") or _now_iso()
    seed_payload = {
        "replicate": {
            "name": rep["name"],
            "grid_rows": rep["grid_rows"],
            "grid_cols": rep["grid_cols"],
            "updated_at": updated_at,
            "total_cells": total_cells,
        },
        "fields": seed_fields,
    }
    seed_bytes = json.dumps(seed_payload, separators=(",", ":")).encode("utf-8")
    (bundle_dir / "seed.json").write_bytes(seed_bytes)
    _update_deleted_manifest(remove_name=rep["name"])

    cloud_synced = False
    cloud_note = "Saved locally to saved_datasets/"
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        with _gh_push_lock:
            try:
                if _ensure_data_branch(token):
                    existing_imgs = _gh_list_existing_images(token, slug)
                    files_to_commit: List[tuple[str, bytes]] = []
                    new_img_names: List[str] = []
                    for img_p in saved_images:
                        if img_p.name not in existing_imgs:
                            files_to_commit.append((f"saved_datasets/{slug}/images/{img_p.name}", img_p.read_bytes()))
                            new_img_names.append(img_p.name)
                    seed_repo_path = f"saved_datasets/{slug}/seed.json"
                    files_to_commit.append((seed_repo_path, seed_bytes))

                    commit_msg = f"data: save {rep['name']} ({len(seed_fields)} fields, {total_cells} RBCs)"
                    if len(files_to_commit) > 1:
                        ok = _gh_atomic_commit_files(token, files_to_commit, commit_msg)
                        if ok:
                            _known_file_sha.pop(seed_repo_path, None)
                            _known_remote_images.setdefault(slug, set()).update(new_img_names)
                        else:
                            # Fallback to sequential Contents API if Git Data API fails
                            for repo_p, raw_b in files_to_commit[:-1]:
                                if _gh_put_file(token, repo_p, raw_b, f"data: save {rep['name']} image", skip_if_exists=True):
                                    _known_remote_images.setdefault(slug, set()).add(Path(repo_p).name)
                            ok = _gh_put_file(token, seed_repo_path, seed_bytes, commit_msg, skip_if_exists=False)
                    else:
                        ok = _gh_put_file(
                            token,
                            seed_repo_path,
                            seed_bytes,
                            commit_msg,
                            skip_if_exists=False,
                        )

                    if ok:
                        cloud_synced = True
                        cloud_note = f"Saved & synced permanently to GitHub ({GITHUB_DATA_BRANCH})!"
                    else:
                        cloud_note = "Saved to server + browser vault (GitHub sync rejected — check GITHUB_TOKEN write permission)"
            except Exception as e:
                cloud_note = f"Saved to server + browser vault (GitHub sync error: {e})"
    else:
        cloud_note = "Saved to server & browser vault (set GITHUB_TOKEN on Render for team-wide cloud sync)"

    gc.collect()
    return {
        "saved": True,
        "replicate": rep["name"],
        "fields_saved": len(seed_fields),
        "cells_saved": total_cells,
        "updated_at": updated_at,
        "cloud_synced": cloud_synced,
        "server_boot_id": SERVER_BOOT_ID,
        "message": cloud_note,
    }


def cancel_background_sync(rep_id: int) -> None:
    with _sync_lock:
        t = _sync_timers.pop(rep_id, None)
        if t:
            t.cancel()


def schedule_background_sync(rep_id: int, delay_sec: float = 3.5) -> None:
    """Debounced background auto-save to saved_datasets/ + GitHub `data-sync`."""
    def _run():
        with _sync_lock:
            _sync_timers.pop(rep_id, None)
        try:
            from . import database as db

            rep = db.get_replicate(rep_id)
            if not rep:
                return
            fields = db.list_fields(rep_id)
            cells_by_field = {f["id"]: db.list_cells(f["id"]) for f in fields}
            build_replicate_seed_and_save_local(rep, fields, cells_by_field)
        except Exception:
            pass

    with _sync_lock:
        prev = _sync_timers.pop(rep_id, None)
        if prev:
            prev.cancel()
        timer = threading.Timer(delay_sec, _run)
        timer.daemon = True
        _sync_timers[rep_id] = timer
        timer.start()


def pull_cloud_datasets_to_local() -> int:
    """
    On startup (e.g., fresh Render deploy or local boot), pull any saved replicates
    and deleted_seeds manifest from GitHub `data-sync` branch into `saved_datasets/`
    so zero labmate progress is ever lost!
    """
    token = os.environ.get("GITHUB_TOKEN", "").strip() or None
    headers = _gh_headers(token)
    pulled = 0
    try:
        # Pull deleted_seeds.json if present
        del_r = requests.get(
            f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_DATA_BRANCH}/saved_datasets/deleted_seeds.json",
            headers=headers,
            timeout=10,
        )
        if del_r.status_code == 200:
            saved_root = BASE_DIR / "saved_datasets"
            saved_root.mkdir(parents=True, exist_ok=True)
            (saved_root / "deleted_seeds.json").write_bytes(del_r.content)

        r = requests.get(
            f"https://api.github.com/repos/{GITHUB_REPO}/contents/saved_datasets",
            headers=headers,
            params={"ref": GITHUB_DATA_BRANCH},
            timeout=10,
        )
        if r.status_code != 200:
            return 0
        entries = r.json()
        if not isinstance(entries, list):
            return 0

        for entry in entries:
            if entry.get("type") != "dir":
                continue
            slug = entry["name"]
            local_dir = BASE_DIR / "saved_datasets" / slug
            local_img_dir = local_dir / "images"

            seed_r = requests.get(
                f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_DATA_BRANCH}/saved_datasets/{slug}/seed.json",
                headers=headers,
                timeout=15,
            )
            if seed_r.status_code != 200:
                continue
            local_dir.mkdir(parents=True, exist_ok=True)
            local_img_dir.mkdir(parents=True, exist_ok=True)
            (local_dir / "seed.json").write_bytes(seed_r.content)

            try:
                seed_data = json.loads(seed_r.content.decode("utf-8"))
                for f in seed_data.get("fields", []):
                    bimg = Path(str(f.get("bundled_image") or "")).name
                    if not bimg:
                        continue
                    dst = local_img_dir / bimg
                    if not dst.exists():
                        ir = requests.get(
                            f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_DATA_BRANCH}/saved_datasets/{slug}/images/{bimg}",
                            headers=headers,
                            timeout=20,
                        )
                        if ir.status_code == 200:
                            dst.write_bytes(ir.content)
            except Exception:
                pass
            pulled += 1
    except Exception:
        return 0
    return pulled
