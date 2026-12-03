"""Stream 2016 CMS NanoAODv9 ttbar events via uproot and build a jet-level Parquet dataset
with vectorized Awkward Array Jet-Secondary Vertex (SV) Delta-R matching.
"""

from pathlib import Path
import time
import awkward as ak
import numpy as np
import pandas as pd
import uproot
import yaml


JET_BRANCHES = [
    "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass", "Jet_area",
    "Jet_nConstituents", "Jet_nElectrons", "Jet_nMuons", "Jet_jetId",
    "Jet_chEmEF", "Jet_chHEF", "Jet_neEmEF", "Jet_neHEF", "Jet_muEF",
    "Jet_hadronFlavour", "Jet_btagDeepFlavB", "Jet_btagDeepB",
]

SV_BRANCHES = [
    "SV_eta", "SV_phi", "SV_pt", "SV_mass",
    "SV_dlen", "SV_dlenSig", "SV_dxy", "SV_dxySig",
    "SV_pAngle", "SV_ntracks", "SV_chi2", "SV_ndof",
]


def process_chunk(arrays: ak.Array, event_offset: int, cfg: dict) -> pd.DataFrame:
    """Apply CMS jet selection and match secondary vertices within Delta-R < 0.4."""
    jets = ak.zip({b.replace("Jet_", ""): arrays[b] for b in JET_BRANCHES})
    svs = ak.zip({b.replace("SV_", ""): arrays[b] for b in SV_BRANCHES})

    # CMS tracker acceptance & Tight Jet ID
    jet_mask = (
        (jets.pt > cfg["jet_pt_min"])
        & (np.abs(jets.eta) < cfg["jet_abs_eta_max"])
        & (jets.jetId >= cfg["jet_id_min"])
    )
    jets = jets[jet_mask]

    # Event index per jet (for leak-free event-level splitting)
    local_evt = ak.local_index(jets, axis=0) + event_offset
    event_ids = ak.broadcast_arrays(local_evt, jets.pt)[0]

    # Vectorized Jet x SV matching per event
    pairs = ak.cartesian({"jet": jets, "sv": svs}, axis=1, nested=True)
    deta = pairs.jet.eta - pairs.sv.eta
    dphi = (pairs.jet.phi - pairs.sv.phi + np.pi) % (2.0 * np.pi) - np.pi
    dr = np.sqrt(deta**2 + dphi**2)

    dr_mask = dr < cfg["sv_match_dr"]
    matched_svs = pairs.sv[dr_mask]
    matched_dr = dr[dr_mask]

    sv_count = ak.num(matched_svs, axis=2)

    # Pick leading matched SV by 3D flight-distance significance (SV_dlenSig)
    order = ak.argsort(matched_svs.dlenSig, axis=2, ascending=False)
    best_sv = ak.firsts(matched_svs[order], axis=2)
    best_dr = ak.firsts(matched_dr[order], axis=2)

    def flat_np(arr, fill=0.0, dtype=np.float32):
        return ak.to_numpy(ak.flatten(ak.fill_none(arr, fill), axis=1)).astype(dtype)

    jet_pt = flat_np(jets.pt)
    sv_pt = flat_np(best_sv.pt, fill=0.0)
    sv_ndof = np.maximum(flat_np(best_sv.ndof, fill=1.0), 1.0)
    sv_chi2 = flat_np(best_sv.chi2, fill=0.0)
    sv_cnt = flat_np(sv_count, fill=0, dtype=np.int32)
    hadron_flav = flat_np(jets.hadronFlavour, fill=0, dtype=np.int32)

    df = pd.DataFrame({
        "event_id": flat_np(event_ids, fill=0, dtype=np.int64),
        # Kinematics & substructure
        "jet_pt": jet_pt,
        "jet_eta": flat_np(jets.eta),
        "jet_abs_eta": np.abs(flat_np(jets.eta)),
        "jet_mass": flat_np(jets.mass),
        "jet_mass_pt_ratio": flat_np(jets.mass) / np.maximum(jet_pt, 1e-3),
        "jet_area": flat_np(jets.area),
        "jet_nConstituents": flat_np(jets.nConstituents),
        "jet_nElectrons": flat_np(jets.nElectrons),
        "jet_nMuons": flat_np(jets.nMuons),
        "jet_chEmEF": flat_np(jets.chEmEF),
        "jet_chHEF": flat_np(jets.chHEF),
        "jet_neEmEF": flat_np(jets.neEmEF),
        "jet_neHEF": flat_np(jets.neHEF),
        "jet_muEF": flat_np(jets.muEF),
        # Physics-informed Secondary Vertex features
        "has_sv": (sv_cnt > 0).astype(np.float32),
        "sv_count": sv_cnt.astype(np.float32),
        "sv_dlen": flat_np(best_sv.dlen, fill=0.0),
        "sv_dlenSig": flat_np(best_sv.dlenSig, fill=0.0),
        "sv_dxy": flat_np(best_sv.dxy, fill=0.0),
        "sv_dxySig": flat_np(best_sv.dxySig, fill=0.0),
        "sv_mass": flat_np(best_sv.mass, fill=0.0),
        "sv_pt_ratio": sv_pt / np.maximum(jet_pt, 1e-3),
        "sv_ntracks": flat_np(best_sv.ntracks, fill=0.0),
        "sv_pAngle": flat_np(best_sv.pAngle, fill=0.0),
        "sv_chi2_ndof": np.where(sv_cnt > 0, sv_chi2 / sv_ndof, 0.0).astype(np.float32),
        "sv_deltaR": flat_np(best_dr, fill=cfg["sv_match_dr"]),
        # Ground truth & CMS reference taggers (excluded from model inputs!)
        "hadron_flavour": hadron_flav,
        "is_bjet": (hadron_flav == 5).astype(np.int8),
        "cms_deepflav_b": flat_np(jets.btagDeepFlavB, fill=-1.0),
        "cms_deepcsv_b": flat_np(jets.btagDeepB, fill=-1.0),
    })
    return df


def main():
    with open("configs/pipeline.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    t0 = time.time()
    chunks = []
    event_offset = 0
    branches = JET_BRANCHES + SV_BRANCHES

    print(f"Streaming up to {cfg['max_events']:,} events from CMS NanoAODv9...")
    with uproot.open(cfg["url"]) as root_file:
        tree = root_file[cfg["tree_name"]]
        for arrays in tree.iterate(
            branches,
            step_size=cfg["step_size"],
            entry_stop=cfg["max_events"],
            library="ak",
        ):
            n_evt = len(arrays)
            df_chunk = process_chunk(arrays, event_offset, cfg)
            chunks.append(df_chunk)
            event_offset += n_evt
            print(
                f"  Processed {event_offset:,}/{cfg['max_events']:,} events "
                f"-> {len(df_chunk):,} jets ({time.time() - t0:.1f}s)"
            )

    full_df = pd.concat(chunks, ignore_index=True)
    out_path = Path(cfg["output_parquet"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(out_path, index=False)

    n_total = len(full_df)
    n_b = int((full_df["hadron_flavour"] == 5).sum())
    n_c = int((full_df["hadron_flavour"] == 4).sum())
    n_l = int((full_df["hadron_flavour"] == 0).sum())
    sv_b = full_df.loc[full_df["is_bjet"] == 1, "has_sv"].mean() * 100.0
    sv_l = full_df.loc[full_df["hadron_flavour"] == 0, "has_sv"].mean() * 100.0

    print("\n=== Dataset Summary ===")
    print(f"Saved: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Total jets: {n_total:,}  |  b-jets: {n_b:,} ({100*n_b/n_total:.1f}%)  "
          f"|  c-jets: {n_c:,} ({100*n_c/n_total:.1f}%)  |  light: {n_l:,} ({100*n_l/n_total:.1f}%)")
    print(f"SV match rate -> b-jets: {sv_b:.1f}% vs. light jets: {sv_l:.1f}%")
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
