"""AntiFungal-AI: Mobile-first Streamlit app predicting activity vs Candida albicans."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd
import requests
import shap
import streamlit as st
from rdkit.Chem import Draw

from features import (
    DESCRIPTOR_NAMES,
    MORGAN_N_BITS,
    compute_descriptors,
    compute_morgan_fp,
    extract_substructure_smarts,
    lipinski_profile,
    parse_and_standardize,
)

MODEL_PATH = Path("model.joblib")
METRICS_PATH = Path("metrics.json")

DRUG_LIKENESS_TOOLTIP = (
    "Lipinski's Rule of Five: a rough check of whether a molecule could work as an oral drug "
    "(MW<=500, logP<=5, H-bond donors<=5, acceptors<=10)."
)

EXAMPLE_MOLECULES = {
    "Fluconazole (Active)": ("Fluconazole", "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F"),
    "Ketoconazole (Active)": ("Ketoconazole", "CC(=O)N1CCN(c2ccc(OCC3COC(Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"),
    "Aspirin (Inactive)": ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
}

st.set_page_config(
    page_title="AntiFungal-AI | C. albicans Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_mobile_css() -> None:
    """Apply clean, light-theme, mobile-first CSS with large tap targets."""
    st.markdown(
        """
        <style>
        html, body, [data-testid="stAppViewContainer"], .main {
            background-color: #F8FAFC;
            color: #0F172A;
            overflow-x: hidden !important;
            max-width: 100vw !important;
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            padding-left: clamp(0.75rem, 3vw, 2.5rem);
            padding-right: clamp(0.75rem, 3vw, 2.5rem);
            max-width: 1100px;
        }
        /* Large tap targets for buttons, inputs, and tabs */
        .stButton > button,
        .stDownloadButton > button {
            min-height: 46px !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 0.55rem 1rem !important;
            width: 100%;
            border: 1px solid #CBD5E1;
            background-color: #FFFFFF;
            color: #0F172A;
            transition: all 0.15s ease;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            border-color: #0F766E;
            color: #0F766E;
            background-color: #F0FDFA;
        }
        .stTextInput input {
            min-height: 46px !important;
            border-radius: 10px !important;
            font-size: 1rem !important;
        }
        button[data-baseweb="tab"] {
            min-height: 46px !important;
            padding: 0.6rem 1.1rem !important;
            font-weight: 600 !important;
            font-size: 0.98rem !important;
        }
        .af-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .af-card-title {
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
            margin-bottom: 0.6rem;
        }
        .af-badge {
            display: inline-block;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.02em;
        }
        .af-badge-active {
            background-color: #CCFBF1;
            color: #0F766E;
            border: 1px solid #5EEAD4;
        }
        .af-badge-inactive {
            background-color: #F1F5F9;
            color: #475569;
            border: 1px solid #CBD5E1;
        }
        .af-disclaimer {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            color: #78350F;
            border-radius: 10px;
            padding: 0.8rem 1rem;
            font-size: 0.88rem;
            line-height: 1.45;
            margin-top: 0.75rem;
            margin-bottom: 1rem;
        }
        .af-prop-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
            gap: 0.55rem;
        }
        .af-prop-item {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.55rem 0.7rem;
        }
        .af-prop-label {
            font-size: 0.75rem;
            color: #64748B;
            font-weight: 600;
        }
        .af-prop-val {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
        }
        .af-sub-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.45rem 0;
            border-bottom: 1px solid #F1F5F9;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .af-sub-row:last-child {
            border-bottom: none;
        }
        .af-mono {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.85rem;
            background: #F1F5F9;
            padding: 0.15rem 0.45rem;
            border-radius: 6px;
            word-break: break-all;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model_bundle() -> Optional[dict[str, Any]]:
    """Load trained model bundle from model.joblib."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> Optional[dict[str, Any]]:
    """Load evaluation metrics from metrics.json."""
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_shap_explainer(_model: Any) -> shap.TreeExplainer:
    """Create and cache a SHAP TreeExplainer for the trained tree ensemble."""
    return shap.TreeExplainer(_model)


def _compute_positive_shap(explainer: shap.TreeExplainer, x: np.ndarray) -> np.ndarray:
    """Return 1D per-feature SHAP values for the positive (Active) class."""
    raw = explainer.shap_values(x)
    if isinstance(raw, list):
        arr = np.asarray(raw[1] if len(raw) > 1 else raw[0], dtype=float)
    else:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return arr[0]


def predict_molecule(
    smiles: str,
    bundle: dict[str, Any],
    top_k_substructures: int = 5,
    compute_shap: bool = True,
) -> Optional[dict[str, Any]]:
    """Standardize, featurize, predict, and extract per-molecule SHAP substructures."""
    mol = parse_and_standardize(smiles)
    if mol is None:
        return None

    fp, bit_info = compute_morgan_fp(mol)
    desc = compute_descriptors(mol)
    desc_arr = np.array([desc[k] for k in DESCRIPTOR_NAMES], dtype=np.float32)
    x = np.concatenate([fp, desc_arr]).reshape(1, -1)

    model = bundle["model"]
    threshold = float(bundle.get("threshold", 0.5))
    prob = float(model.predict_proba(x)[0, 1])
    is_active = prob >= threshold

    substructures: list[dict[str, Any]] = []
    highlight_atoms: list[int] = []
    highlight_colors: dict[int, tuple[float, float, float]] = {}

    if compute_shap:
        explainer = load_shap_explainer(model)
        shap_vals = _compute_positive_shap(explainer, x)
        fp_shap = shap_vals[:MORGAN_N_BITS]

        active_bits = np.where(fp > 0)[0]
        ranked_bits = sorted(active_bits, key=lambda b: abs(float(fp_shap[b])), reverse=True)

        seen_fragments: set[str] = set()
        for bit_id in ranked_bits:
            info = extract_substructure_smarts(
                mol,
                bit_info,
                int(bit_id),
                min_radius=2,
                min_heavy_atoms=4,
            )
            if info is None:
                continue
            frag = info["fragment_smiles"]
            if frag in seen_fragments:
                continue
            seen_fragments.add(frag)

            sv = float(fp_shap[bit_id])
            info["shap_value"] = sv
            info["direction"] = "Active" if sv >= 0 else "Inactive"
            substructures.append(info)
            if len(substructures) >= top_k_substructures:
                break

        # Highlight atoms from top contributing substructures (highest |SHAP| color wins)
        active_rgb = (0.06, 0.46, 0.43)
        inactive_rgb = (0.85, 0.47, 0.02)
        for sub in reversed(substructures):
            color = active_rgb if sub["direction"] == "Active" else inactive_rgb
            for atom_idx in sub["highlight_atoms"]:
                highlight_colors[atom_idx] = color
        highlight_atoms = sorted(highlight_colors.keys())

    img = Draw.MolToImage(
        mol,
        size=(420, 300),
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_colors if highlight_colors else None,
    )

    return {
        "mol": mol,
        "prob": prob,
        "is_active": is_active,
        "label": "Active" if is_active else "Inactive",
        "lipinski": lipinski_profile(desc),
        "substructures": substructures,
        "image": img,
    }


def format_drug_likeness(lipinski: dict[str, Any]) -> str:
    """Return user-friendly Drug-likeness status: 'Pass' or 'Fails N of 5 rules'."""
    violations = int(lipinski["violations"])
    return "Pass" if violations == 0 else f"Fails {violations} of 5 rules"


def render_probability_gauge(prob: float, is_active: bool) -> None:
    """Render a responsive, zero-overflow SVG semicircular Antifungal score gauge."""
    pct = max(0.0, min(100.0, prob * 100.0))
    color = "#0F766E" if is_active else "#64748B"
    badge_cls = "af-badge-active" if is_active else "af-badge-inactive"
    badge_text = "ACTIVE (MIC <= 16 ug/mL)" if is_active else "INACTIVE (MIC > 16 ug/mL)"

    # Semicircle arc length = pi * 80 ~= 251.33
    arc_len = 251.33
    dash_offset = arc_len * (1.0 - prob)

    html = f"""
    <div class="af-card" style="text-align:center;">
        <div class="af-card-title">Antifungal score</div>
        <svg viewBox="0 0 220 125" style="width:100%; max-width:260px; height:auto; display:block; margin:0 auto;">
            <path d="M 30 105 A 80 80 0 0 1 190 105"
                  fill="none" stroke="#E2E8F0" stroke-width="16" stroke-linecap="round" />
            <path d="M 30 105 A 80 80 0 0 1 190 105"
                  fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round"
                  stroke-dasharray="{arc_len}" stroke-dashoffset="{dash_offset:.2f}" />
            <text x="110" y="88" text-anchor="middle" font-size="26" font-weight="800" fill="#0F172A">
                {pct:.1f}%
            </text>
            <text x="110" y="108" text-anchor="middle" font-size="11" font-weight="600" fill="#64748B">
                Antifungal score
            </text>
        </svg>
        <div style="margin-top:0.5rem;">
            <span class="af-badge {badge_cls}">{badge_text}</span>
        </div>
        <div style="margin-top:0.55rem; font-size:0.78rem; color:#64748B;">
            Ranking hint only — not a lab result.
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_lipinski_card(lipinski: dict[str, Any]) -> None:
    """Render Drug-likeness physicochemical summary card with tooltip."""
    d = lipinski["descriptors"]
    status_text = format_drug_likeness(lipinski)
    status_color = "#0F766E" if lipinski["violations"] == 0 else "#B45309"

    html = f"""
    <div class="af-card">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.65rem; flex-wrap:wrap; gap:0.4rem;">
            <div class="af-card-title" style="margin-bottom:0; display:flex; align-items:center; gap:0.35rem;">
                <span>Drug-likeness</span>
                <span title="{DRUG_LIKENESS_TOOLTIP}"
                      style="display:inline-flex; align-items:center; justify-content:center; width:17px; height:17px;
                             border-radius:50%; background:#E2E8F0; color:#334155; font-size:0.72rem; font-weight:700; cursor:help;">
                    ?
                </span>
            </div>
            <span style="font-size:0.82rem; font-weight:700; color:{status_color};">{status_text}</span>
        </div>
        <div style="font-size:0.76rem; color:#64748B; margin-bottom:0.6rem;">
            {DRUG_LIKENESS_TOOLTIP}
        </div>
        <div class="af-prop-grid">
            <div class="af-prop-item">
                <div class="af-prop-label">MW (<=500)</div>
                <div class="af-prop-val">{d['MW']:.1f}</div>
            </div>
            <div class="af-prop-item">
                <div class="af-prop-label">logP (<=5)</div>
                <div class="af-prop-val">{d['logP']:.2f}</div>
            </div>
            <div class="af-prop-item">
                <div class="af-prop-label">TPSA (A^2)</div>
                <div class="af-prop-val">{d['TPSA']:.1f}</div>
            </div>
            <div class="af-prop-item">
                <div class="af-prop-label">HBD (<=5)</div>
                <div class="af-prop-val">{int(d['HBD'])}</div>
            </div>
            <div class="af-prop-item">
                <div class="af-prop-label">HBA (<=10)</div>
                <div class="af-prop-val">{int(d['HBA'])}</div>
            </div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_substructures_card(substructures: list[dict[str, Any]]) -> None:
    """Render top per-molecule SHAP contributing Morgan substructures."""
    if not substructures:
        st.info("No Morgan substructures with radius >= 2 or >= 4 heavy atoms were found for this molecule.")
        return

    rows_html = ""
    for idx, sub in enumerate(substructures, start=1):
        sv = sub["shap_value"]
        is_pos = sub["direction"] == "Active"
        dir_bg = "#CCFBF1" if is_pos else "#FEF3C7"
        dir_fg = "#0F766E" if is_pos else "#B45309"
        dir_label = "-> Active" if is_pos else "-> Inactive"
        rows_html += f"""
        <div class="af-sub-row">
            <div style="min-width:0; flex:1 1 180px;">
                <span style="font-weight:700; color:{dir_fg};">#{idx}</span>
                <span class="af-mono">{sub['fragment_smiles']}</span>
                <span style="font-size:0.76rem; color:#64748B;">(r={sub['radius']}, {sub['heavy_atoms']} heavy)</span>
            </div>
            <div style="display:flex; align-items:center; gap:0.4rem; flex-shrink:0;">
                <span style="font-size:0.8rem; font-weight:700; color:#334155;">{sv:+.4f}</span>
                <span style="font-size:0.76rem; font-weight:700; padding:0.15rem 0.55rem; border-radius:999px; background:{dir_bg}; color:{dir_fg};">{dir_label}</span>
            </div>
        </div>
        """

    st.markdown(
        f"""
        <div class="af-card">
            <div class="af-card-title">Top Contributing Substructures (Per-Molecule SHAP)</div>
            <div style="font-size:0.82rem; color:#64748B; margin-bottom:0.5rem;">
                Morgan fragments (radius >= 2 or >= 4 heavy atoms) ranked by |SHAP| for this molecule.
                Highlighted in teal (Active) and amber (Inactive).
            </div>
            {rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_predict_tab(bundle: dict[str, Any]) -> None:
    """Render single-molecule prediction tab with compound name search first."""
    default_name, default_smi = EXAMPLE_MOLECULES["Fluconazole (Active)"]
    if "name_input" not in st.session_state:
        st.session_state["name_input"] = default_name
    if "smiles_input" not in st.session_state:
        st.session_state["smiles_input"] = ""

    st.markdown("**Quick Examples** (tap to load):")
    ex_cols = st.columns(3)
    for col, (label, (drug_name, _smi)) in zip(ex_cols, EXAMPLE_MOLECULES.items()):
        if col.button(label, key=f"ex_{label}"):
            st.session_state["name_input"] = drug_name
            st.session_state["smiles_input"] = ""

    compound_name = st.text_input(
        "Compound name",
        key="name_input",
        placeholder="e.g., Fluconazole, Voriconazole, Amphotericin B",
    )

    with st.expander("Advanced: paste SMILES"):
        advanced_smiles = st.text_input(
            "SMILES string (optional override)",
            key="smiles_input",
            placeholder="e.g., OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F",
        )

    known_by_name = {drug_name.lower(): smi for drug_name, smi in EXAMPLE_MOLECULES.values()}
    smiles_to_predict: Optional[str] = None

    if advanced_smiles.strip():
        smiles_to_predict = advanced_smiles.strip()
    elif compound_name.strip():
        name_clean = compound_name.strip()
        if name_clean.lower() in known_by_name:
            smiles_to_predict = known_by_name[name_clean.lower()]
        else:
            with st.spinner(f"Looking up '{name_clean}' on PubChem..."):
                smiles_to_predict = resolve_pubchem_smiles(name_clean)
            if smiles_to_predict is None:
                st.error(
                    f"Could not find '{name_clean}' on PubChem. Check the spelling or paste a SMILES string under 'Advanced: paste SMILES'."
                )
                return
    else:
        st.info("Enter a compound name or tap an example above to run a prediction.")
        return

    res = predict_molecule(smiles_to_predict, bundle)
    if res is None:
        st.error(
            "Could not parse that SMILES string. Please check the syntax or try searching by compound name."
        )
        return

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        render_probability_gauge(res["prob"], res["is_active"])
        render_lipinski_card(res["lipinski"])
    with col2:
        st.markdown('<div class="af-card"><div class="af-card-title">2D Structure (Top SHAP Substructures Highlighted)</div>', unsafe_allow_html=True)
        buf = io.BytesIO()
        res["image"].save(buf, format="PNG")
        st.image(buf.getvalue(), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        render_substructures_card(res["substructures"])


@st.cache_data(show_spinner=False)
def resolve_pubchem_smiles(name: str) -> Optional[str]:
    """Resolve a compound name to a SMILES string via PubChem PUG REST API (10s timeout)."""
    cleaned = name.strip()
    if not cleaned:
        return None
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{quote(cleaned)}/property/IsomericSMILES,CanonicalSMILES/JSON"
    )
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return None
        props = resp.json().get("PropertyTable", {}).get("Properties", [])
        if not props:
            return None
        entry = props[0]
        for key in ("CanonicalSMILES", "IsomericSMILES", "SMILES", "ConnectivitySMILES"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None
    except Exception:
        return None


def parse_batch_line(line: str) -> tuple[str, Optional[str], Optional[str]]:
    """Parse one batch line as 'name, SMILES', raw SMILES, or a PubChem compound name."""
    raw = line.strip()
    if "," in raw:
        name_part, smi_part = raw.rsplit(",", 1)
        smi_cand = smi_part.strip()
        if parse_and_standardize(smi_cand) is not None:
            return (name_part.strip() or smi_cand), smi_cand, None

    if parse_and_standardize(raw) is not None:
        return raw, raw, None

    resolved = resolve_pubchem_smiles(raw)
    if resolved is not None and parse_and_standardize(resolved) is not None:
        return raw, resolved, None

    return raw, None, "Could not parse as SMILES or resolve via PubChem"


def render_batch_tab(bundle: dict[str, Any]) -> None:
    """Render mobile-friendly batch screening tab with multi-line compound name/SMILES input."""
    st.markdown(
        "Enter one compound per line: a **compound name** (resolved via PubChem), a **SMILES** string, "
        "or **`name, SMILES`**."
    )
    default_batch = (
        "Fluconazole\n"
        "Ketoconazole\n"
        "Voriconazole\n"
        "Aspirin"
    )
    raw_text = st.text_area(
        "Compounds (one per line)",
        value=default_batch,
        height=150,
        placeholder="Fluconazole\nKetoconazole\nVoriconazole\nAspirin",
    )

    if not st.button("Predict Batch", key="run_batch_btn"):
        return

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        st.info("Enter at least one compound name or SMILES string above.")
        return

    results: list[dict[str, Any]] = []
    unresolved: list[str] = []

    with st.spinner(f"Resolving and predicting {len(lines)} compound(s)..."):
        for ln in lines:
            disp_name, smi, err = parse_batch_line(ln)
            if smi is None:
                unresolved.append(f"`{ln}` ({err})")
                results.append(
                    {
                        "Name": disp_name,
                        "Antifungal score": np.nan,
                        "Prediction": "Not found",
                        "Drug-likeness": "-",
                        "SMILES": "",
                    }
                )
                continue

            res = predict_molecule(smi, bundle, top_k_substructures=1, compute_shap=False)
            if res is None:
                unresolved.append(f"`{ln}` (Invalid SMILES)")
                results.append(
                    {
                        "Name": disp_name,
                        "Antifungal score": np.nan,
                        "Prediction": "Invalid SMILES",
                        "Drug-likeness": "-",
                        "SMILES": smi,
                    }
                )
            else:
                results.append(
                    {
                        "Name": disp_name,
                        "Antifungal score": round(res["prob"], 4),
                        "Prediction": res["label"],
                        "Drug-likeness": format_drug_likeness(res["lipinski"]),
                        "SMILES": smi,
                    }
                )

    out_df = (
        pd.DataFrame(results)
        .sort_values(by="Antifungal score", ascending=False, na_position="last")
        .reset_index(drop=True)
    )

    valid_count = int(out_df["Antifungal score"].notna().sum())
    active_count = int((out_df["Prediction"] == "Active").sum())
    failed_count = int(len(out_df) - valid_count)

    m1, m2, m3 = st.columns(3)
    m1.metric("Valid", valid_count)
    m2.metric("Active", active_count)
    m3.metric("Unresolved", failed_count)

    st.caption(
        "Antifungal score is a ranking hint only, not a lab result. "
        f"{DRUG_LIKENESS_TOOLTIP}"
    )

    if unresolved:
        st.info("Could not parse or resolve the following entries: " + ", ".join(unresolved))

    display_df = out_df[["Name", "Antifungal score", "Prediction", "Drug-likeness"]]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Ranked Predictions CSV",
        data=csv_bytes,
        file_name="antifungal_ai_predictions.csv",
        mime="text/csv",
    )


def render_about_tab(metrics: Optional[dict[str, Any]]) -> None:
    """Render dataset statistics, model metrics, and scientific limitations."""
    if metrics is None:
        st.warning("`metrics.json` not found. Run `python train.py` to generate model metrics.")
        return

    ds = metrics["dataset"]
    st.markdown(
        f"""
        <div class="af-card">
            <div class="af-card-title">Dataset & Split Summary</div>
            <div class="af-prop-grid">
                <div class="af-prop-item">
                    <div class="af-prop-label">Total Compounds</div>
                    <div class="af-prop-val">{ds['total_compounds']:,}</div>
                </div>
                <div class="af-prop-item">
                    <div class="af-prop-label">Active (<=16 ug/mL)</div>
                    <div class="af-prop-val">{ds['active_compounds']:,} ({ds['active_rate']*100:.1f}%)</div>
                </div>
                <div class="af-prop-item">
                    <div class="af-prop-label">Inactive</div>
                    <div class="af-prop-val">{ds['inactive_compounds']:,}</div>
                </div>
                <div class="af-prop-item">
                    <div class="af-prop-label">Unique Scaffolds</div>
                    <div class="af-prop-val">{ds['unique_scaffolds']:,}</div>
                </div>
                <div class="af-prop-item">
                    <div class="af-prop-label">Train / Test</div>
                    <div class="af-prop-val">{ds['train_size']:,} / {ds['test_size']:,}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Scaffold-Split Test Metrics")
    rows = []
    for name, m in metrics["models"].items():
        rows.append(
            {
                "Model": f"{name} (Selected)" if name == metrics["best_model"] else name,
                "ROC-AUC": m["roc_auc"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    best_cm = metrics["models"][metrics["best_model"]]["confusion_matrix"]
    cm_df = pd.DataFrame(
        best_cm,
        index=["Actual Inactive", "Actual Active"],
        columns=["Predicted Inactive", "Predicted Active"],
    )
    st.markdown(f"**Confusion Matrix — {metrics['best_model']}**")
    st.dataframe(cm_df, use_container_width=True)

    st.markdown(
        """
        <div class="af-card">
            <div class="af-card-title">Model Limitations</div>
            <ul style="margin:0; padding-left:1.2rem; color:#334155; font-size:0.92rem; line-height:1.55;">
                <li><b>Assay heterogeneity:</b> ChEMBL MIC and IC50 values come from diverse strains, media, and protocols.</li>
                <li><b>2D representation:</b> Morgan fingerprints (r=2, 2048 bits) and 5 RDKit descriptors do not capture 3D conformation, stereochemistry, or target-specific binding kinetics.</li>
                <li><b>Applicability domain:</b> Predictions on scaffolds far outside the ChEMBL <i>C. albicans</i> training distribution carry higher uncertainty.</li>
                <li><b>Not a toxicity/ADME screen:</b> High predicted antifungal probability does not imply mammalian safety or clinical efficacy.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_mobile_css()

    st.title("🧬 AntiFungal-AI")
    st.caption("Predicting antifungal activity against *Candida albicans* (MIC <= 16 ug/mL)")

    st.markdown(
        """
        <div class="af-disclaimer">
            <b>Research Disclaimer:</b> All predictions are computational <b>hypotheses, not proof</b> of biological
            activity, safety, or clinical efficacy. Experimental validation (e.g., CLSI/EUCAST broth microdilution MIC)
            is required.
        </div>
        """,
        unsafe_allow_html=True,
    )

    bundle = load_model_bundle()
    metrics = load_metrics()

    if bundle is None:
        st.error(
            "Model artifact `model.joblib` not found. Run `python fetch_data.py` and `python train.py` first."
        )
        return

    tab_predict, tab_batch, tab_about = st.tabs(["Predict", "Batch", "About"])
    with tab_predict:
        render_predict_tab(bundle)
    with tab_batch:
        render_batch_tab(bundle)
    with tab_about:
        render_about_tab(metrics)


if __name__ == "__main__":
    main()

