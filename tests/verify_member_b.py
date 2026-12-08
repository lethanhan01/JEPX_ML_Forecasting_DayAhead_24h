"""
Automated verification & TDD test suite for Member B (P2: MinMaxScaler + M2: k-Nearest Neighbors).

Modes:
  --snapshot-v9  Save SHA-256 hashes of all 31 V9 cells before patching.
  --unit         Test QuantileClipMinMaxScaler (zero-leakage) and fast_knn_k_sweep (exact parity)
                 directly against the definitions inside MemberB_MinMax_KNN_Analysis.ipynb Cell 01.
  --check-nb     Verify MemberB_MinMax_KNN_Analysis.ipynb structure, zero cell errors,
                 8 PNGs + 11 CSVs in outputs/member_b/, and exact V9 Cell 17 MAE parity.
  --check-v9     Verify surgical patch integrity on V9 notebook (Cells 06, 15, 18 updated;
                 all other 28 cells match SHA-256 snapshot byte-for-byte; Cell 17 invariant).
  --check-docs   Verify docs/MemberB_Report_And_Defense.md complies with Global Markdown Standards.
  --all          Run --unit, --check-nb, --check-v9, and --check-docs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_MEMBER_B = REPO_ROOT / "MemberB_MinMax_KNN_Analysis.ipynb"
NB_V9 = REPO_ROOT / "JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb"
OUTPUT_DIR = REPO_ROOT / "outputs" / "member_b"
DOC_PATH = REPO_ROOT / "docs" / "MemberB_Report_And_Defense.md"
SNAPSHOT_PATH = Path(
    r"C:\Users\An\.gemini\antigravity\brain\05aab6e9-5adc-4f63-b173-d9d86c4b687f\scratch\v9_cell_snapshot.json"
)

EXPECTED_PNGS = [
    "fig_B1_minmax_cross_model_and_bounds.png",
    "fig_B2_euclidean_variance_and_distance.png",
    "fig_B3_neighbor_drift_and_ablation.png",
    "fig_B4_knn_algorithm_speed_and_concentration.png",
    "fig_B5_scale_collapse_mitigation.png",
    "fig_B6_ksweep_bias_variance.png",
    "fig_B7_ksweep_heatmap_and_6fold_cv.png",
    "fig_B8_bess_safety_and_diurnal_bias.png",
]

EXPECTED_CSVS = [
    "table_B1_minmax_feature_bounds.csv",
    "table_B2_minmax_cross_model.csv",
    "table_B3_variance_decomp.csv",
    "table_B4_neighbor_audit.csv",
    "table_B5_knn_ablation.csv",
    "table_B6_knn_algorithm_bench.csv",
    "table_B7_mitigation_ablation.csv",
    "table_B8_ksweep_full_grid.csv",
    "table_B9_6fold_knn_cv.csv",
    "table_B10_knn_bess_safety.csv",
    "table_B11_knn_diebold_mariano.csv",
]

V9_CELL17_KNN_MAE = {
    "P1_Standard": 3.457,
    "P2_MinMax": 4.659,
    "P3_Robust": 3.357,
    "P4_YeoJohnson": 3.401,
    "P5_Decimal": 4.060,
}


def cell_hash(cell: dict) -> str:
    payload = json.dumps(
        {
            "cell_type": cell.get("cell_type"),
            "source": cell.get("source"),
            "outputs": cell.get("outputs", []),
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def snapshot_v9() -> None:
    nb = json.loads(NB_V9.read_text(encoding="utf-8"))
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snap = {
        "n_cells": len(nb["cells"]),
        "hashes": {str(i): cell_hash(c) for i, c in enumerate(nb["cells"])},
    }
    SNAPSHOT_PATH.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    print(f"[PASS] Saved V9 snapshot ({snap['n_cells']} cells) -> {SNAPSHOT_PATH}")


def _load_member_b_helpers() -> dict:
    if not NB_MEMBER_B.exists():
        raise AssertionError(f"Notebook not found: {NB_MEMBER_B}")
    nb = json.loads(NB_MEMBER_B.read_text(encoding="utf-8"))
    if len(nb["cells"]) < 2 or nb["cells"][1]["cell_type"] != "code":
        raise AssertionError("Expected Cell 01 of MemberB notebook to be a code cell with helpers.")
    src = "".join(nb["cells"][1]["source"])
    ns: dict = {}
    exec(compile(src, str(NB_MEMBER_B), "exec"), ns)
    for req in ("QuantileClipMinMaxScaler", "fast_knn_k_sweep", "DecimalScaler"):
        if req not in ns:
            raise AssertionError(f"Missing required symbol in Cell 01: {req}")
    return ns


def test_unit() -> None:
    ns = _load_member_b_helpers()
    QuantileClipMinMaxScaler = ns["QuantileClipMinMaxScaler"]
    fast_knn_k_sweep = ns["fast_knn_k_sweep"]

    # 1. Zero-leakage & strict [0, 1] bounding test for QuantileClipMinMaxScaler
    rng = np.random.default_rng(42)
    X_tr = pd.DataFrame(
        {
            "a": np.concatenate([rng.normal(10.0, 2.0, 990), [200.0] * 10]),
            "b": np.concatenate([rng.normal(0.0, 1.0, 995), [-50.0] * 5]),
            "const": np.ones(1000),
        }
    )
    X_te_normal = pd.DataFrame({"a": [8.0, 12.0, 15.0], "b": [-1.0, 0.0, 1.0], "const": [1.0, 1.0, 1.0]})
    X_te_extreme = pd.DataFrame({"a": [-1e6, 12.0, 1e6], "b": [-1e6, 0.0, 1e6], "const": [1.0, 5.0, 1.0]})

    sc = QuantileClipMinMaxScaler(lower_q=0.01, upper_q=0.99)
    tr_out = sc.fit_transform(X_tr)
    q_low_before = sc.q_low_.copy()
    q_high_before = sc.q_high_.copy()

    te_out_norm = sc.transform(X_te_normal)
    te_out_ext = sc.transform(X_te_extreme)

    assert np.allclose(sc.q_low_, q_low_before), "q_low_ mutated during transform!"
    assert np.allclose(sc.q_high_, q_high_before), "q_high_ mutated during transform!"
    assert np.all(np.isfinite(tr_out.to_numpy())), "Non-finite values on train transform"
    assert np.all(np.isfinite(te_out_ext.to_numpy())), "Non-finite values on extreme test transform"
    assert te_out_ext["a"].min() >= 0.0 and te_out_ext["a"].max() <= 1.0, "Clipped test exceeded [0, 1]"
    assert np.isclose(te_out_norm.iloc[1]["a"], te_out_ext.iloc[1]["a"]), "Row 1 affected by other rows' outliers!"
    print("[PASS] Unit 1: QuantileClipMinMaxScaler zero-leakage & [0,1] bounds")

    # 2. Exact parity test for fast_knn_k_sweep vs scikit-learn KNeighborsRegressor (incl. d=0 edge case)
    X_tr_knn = rng.normal(size=(120, 6))
    y_tr_knn = rng.uniform(5.0, 30.0, size=120)
    X_ev_knn = np.vstack([X_tr_knn[:2], rng.normal(size=(18, 6))])  # first 2 rows have exact d=0 match!
    y_ev_knn = rng.uniform(5.0, 30.0, size=20)
    k_grid = [1, 3, 5, 15, 30]

    for metric in ("euclidean", "manhattan"):
        res = fast_knn_k_sweep(X_tr_knn, y_tr_knn, X_ev_knn, y_ev_knn, k_grid=k_grid, metric=metric, return_preds=True)
        for weights in ("uniform", "distance"):
            for k in k_grid:
                sk = KNeighborsRegressor(n_neighbors=k, weights=weights, metric=metric)
                sk.fit(X_tr_knn, y_tr_knn)
                sk_pred = sk.predict(X_ev_knn)
                fast_pred = res["preds"][(weights, k)]
                assert np.all(np.isfinite(fast_pred)), f"Non-finite fast_pred for {metric}/{weights}/k={k}"
                assert np.allclose(fast_pred, sk_pred, atol=1e-10), (
                    f"Mismatch for {metric}/{weights}/k={k}: max diff={np.max(np.abs(fast_pred - sk_pred))}"
                )
    print("[PASS] Unit 2: fast_knn_k_sweep matches KNeighborsRegressor (atol=1e-10, incl. d=0)")


def test_check_nb() -> None:
    assert NB_MEMBER_B.exists(), f"Missing notebook: {NB_MEMBER_B}"
    nb = json.loads(NB_MEMBER_B.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 22, f"Expected 22 cells, found {len(nb['cells'])}"

    code_cells = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            code_cells += 1
            assert cell.get("execution_count") is not None, f"Cell {idx} was not executed"
            for out in cell.get("outputs", []):
                if out.get("output_type") == "error":
                    raise AssertionError(f"Cell {idx} raised error: {out.get('ename')}: {out.get('evalue')}")
    print(f"[PASS] Notebook structure: 22 cells ({code_cells} code cells executed, 0 errors)")

    for fname in EXPECTED_PNGS:
        p = OUTPUT_DIR / fname
        assert p.exists(), f"Missing PNG: {p}"
        assert p.stat().st_size > 20_000, f"PNG suspiciously small ({p.stat().st_size} B): {p}"
    print(f"[PASS] Exported PNGs: all {len(EXPECTED_PNGS)} figures present (> 20 KB)")

    for fname in EXPECTED_CSVS:
        p = OUTPUT_DIR / fname
        assert p.exists(), f"Missing CSV: {p}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Empty CSV: {p}"
    print(f"[PASS] Exported CSVs: all {len(EXPECTED_CSVS)} tables present and non-empty")

    # Parity check with V9 Cell 17
    b10 = pd.read_csv(OUTPUT_DIR / "table_B10_knn_bess_safety.csv")
    for scaler, expected_mae in V9_CELL17_KNN_MAE.items():
        rows = b10[b10["Model"].astype(str).str.contains(scaler, regex=False)]
        assert len(rows) >= 1, f"Scaler {scaler} not found in table_B10_knn_bess_safety.csv"
        actual_mae = float(rows.iloc[0]["MAE"])
        assert abs(actual_mae - expected_mae) <= 0.001, (
            f"V9 parity mismatch for {scaler}: got {actual_mae}, expected {expected_mae}"
        )
    print("[PASS] V9 Cell 17 KNN Test MAE parity verified across all 5 scalers (<= 0.001)")


def test_check_v9() -> None:
    assert NB_V9.exists(), f"Missing V9 notebook: {NB_V9}"
    assert SNAPSHOT_PATH.exists(), f"Missing V9 snapshot: {SNAPSHOT_PATH}. Run --snapshot-v9 first."

    nb = json.loads(NB_V9.read_text(encoding="utf-8"))
    snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 31, f"Expected 31 cells in V9, found {len(nb['cells'])}"

    allowed_modified = {6, 15, 18}
    for i, cell in enumerate(nb["cells"]):
        if i in allowed_modified:
            continue
        assert cell_hash(cell) == snap["hashes"][str(i)], f"Unexpected modification in V9 Cell {i:02d}!"

    c06 = "".join(nb["cells"][6]["source"])
    assert "P2_MinMax" in c06 and "5.4%" in c06 and "4.659" in c06, "Cell 06 missing updated MinMax diagnostic"

    c15 = nb["cells"][15]
    c15_outs = c15.get("outputs", [])
    has_png = any("image/png" in o.get("data", {}) for o in c15_outs)
    has_err = any(o.get("output_type") == "error" for o in c15_outs)
    c15_text = "".join("".join(o.get("text", [])) for o in c15_outs if o.get("output_type") == "stream")
    assert not has_err, "V9 Cell 15 has execution error"
    assert has_png, "V9 Cell 15 missing embedded diagnostic figure (image/png)"
    assert "k = 30" in c15_text and "3.030" in c15_text, "V9 Cell 15 missing expected k=30 / 3.030 output"

    c18 = "".join(nb["cells"][18]["source"])
    assert "4.659" in c18 and "4.060" in c18 and "5.276" not in c18, "V9 Cell 18 KNN bullet not updated cleanly"

    print("[PASS] V9 surgical integrity: 28/31 cells byte-identical (SHA-256), Cells 06/15/18 cleanly updated")


def test_check_docs() -> None:
    assert DOC_PATH.exists(), f"Missing report doc: {DOC_PATH}"
    text = DOC_PATH.read_text(encoding="utf-8")

    # 1. No file:/// or absolute Windows/Unix paths
    assert "file:///" not in text, "Found forbidden file:/// URI in committed Markdown"
    assert not re.search(r"[A-Za-z]:[\\/]", text), "Found forbidden Windows drive path in committed Markdown"

    # 2. No raw Unicode emojis (basic astral & pictograph blocks)
    emoji_pat = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    bad_emojis = emoji_pat.findall(text)
    assert not bad_emojis, f"Found forbidden raw Unicode emojis in Markdown: {set(bad_emojis)}"

    # 3. Every fenced code block opening has a language tag
    lines = text.splitlines()
    in_fence = False
    for ln, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_fence:
                lang = stripped[3:].strip()
                assert lang != "", f"Untagged code fence at line {ln}"
                in_fence = True
            else:
                in_fence = False
    assert not in_fence, "Unclosed code fence in Markdown"

    # 4. Every relative Markdown link/image resolves to an existing file
    link_pat = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for target in link_pat.findall(text):
        if target.startswith(("http://", "https://", "#")):
            continue
        target_clean = target.split("#")[0]
        assert target_clean != "", "Found empty Markdown link ()"
        resolved = (DOC_PATH.parent / target_clean).resolve()
        assert resolved.exists(), f"Dead relative link in Markdown: {target} -> {resolved}"

    print(f"[PASS] Markdown standards verified for {DOC_PATH.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-v9", action="store_true")
    parser.add_argument("--unit", action="store_true")
    parser.add_argument("--check-nb", action="store_true")
    parser.add_argument("--check-v9", action="store_true")
    parser.add_argument("--check-docs", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.snapshot_v9:
        snapshot_v9()
    if args.unit or args.all:
        test_unit()
    if args.check_nb or args.all:
        test_check_nb()
    if args.check_v9 or args.all:
        test_check_v9()
    if args.check_docs or args.all:
        test_check_docs()


if __name__ == "__main__":
    main()
