"""Recalculate Figures 10–12 from the supplied 05_Validation tables.

Run: python Recalculate_Figures_10_12.py
Use --validation and --output to select different directories.
Outputs are written to a new directory, never over the input data.
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import griddata


FLOW_CASES = [
    ("a", "1#", 400, 0.01), ("b", "1#", 400, 0.1), ("c", "1#", 400, 1.0),
    ("d", "7#", 450, 0.1), ("e", "8#", 450, 0.01),
]
FLOW_FILES = ("reference", "predicted", "FEM-corrected")
STRAIN_EDGES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.44]
MAP_CASES = [("5#", 0.45), ("5#", 0.50), ("5#", 0.55), ("5#", 0.60),
             ("6#", 0.50), ("8#", 0.50)]
MAP_PANELS = {("5#", 0.45): "a", ("6#", 0.50): "b", ("8#", 0.50): "c"}
SOURCES = ("Literature_reference", "ML_predicted", "FEM-corrected")
COORDS = ["Temperature_C", "Strain_rate_s-1"]
EPSILON = 1e-10


def read_csv(path):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding, float_precision="round_trip")
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unsupported CSV encoding: {path}")


def flow_curve(folder, source, temperature, rate):
    path = folder / f"Flow_stress_{source}.csv"
    data = read_csv(path)
    mask = ((data["温度"] == temperature) & np.isclose(data["应变速率"], rate)
            & data["真应变"].between(STRAIN_EDGES[0], STRAIN_EDGES[-1]))
    curve = data.loc[mask, ["真应变", "应力值"]].sort_values("真应变", kind="stable")
    if len(curve) < 2 or not np.isfinite(curve.to_numpy()).all():
        raise ValueError(f"Invalid curve: {path}, {temperature} C, {rate} s^-1")
    if source != "reference" and curve["真应变"].duplicated().any():
        raise ValueError(f"Duplicate prediction strains: {path}")
    return curve.to_numpy().T


def flow_errors(reference, ml, fem):
    if not len(reference) or np.any(reference == 0):
        raise ValueError("MRE requires nonzero reference stresses in every interval.")
    residual = np.stack([ml, fem]) - reference
    rmse = np.sqrt(np.mean(residual ** 2, axis=1))
    mre = 100 * np.mean(np.abs(residual / reference), axis=1)
    if rmse[0] == 0 or mre[0] == 0:
        raise ValueError("Relative reduction is undefined for zero ML error.")
    return {
        "ML_RMSE_MPa": rmse[0], "FEM_RMSE_MPa": rmse[1],
        "RMSE_reduction_pct": 100 * (1 - rmse[1] / rmse[0]),
        "ML_MRE_pct": mre[0], "FEM_MRE_pct": mre[1],
        "MRE_reduction_pct": 100 * (1 - mre[1] / mre[0]),
    }


def figure_10(validation):
    points, totals, intervals = [], [], []
    for panel, alloy, temperature, rate in FLOW_CASES:
        folder = validation / "Flow_stress" / alloy
        curves = [flow_curve(folder, s, temperature, rate) for s in FLOW_FILES]
        strain, reference = curves[0]
        # The original comparison uses the published strain points as the common grid.
        ml, fem = [np.interp(strain, x, y) for x, y in curves[1:]]
        info = {"Panel": panel, "Alloy": alloy, "Temperature_C": temperature,
                "Strain_rate_s-1": rate}
        points.append(pd.DataFrame(dict(info, True_strain=strain, Reference_MPa=reference,
                                        ML_MPa=ml, FEM_MPa=fem)))
        totals.append(dict(info, N=len(strain), **flow_errors(reference, ml, fem)))
        for left, right in zip(STRAIN_EDGES, STRAIN_EDGES[1:]):
            upper = strain <= right if right == STRAIN_EDGES[-1] else strain < right
            mask = (strain >= left) & upper
            errors = flow_errors(reference[mask], ml[mask], fem[mask])
            intervals.append(dict(info, Strain_min=left, Strain_max=right,
                                  N=int(mask.sum()), **errors))
    return {
        "Figure_10_paired_stresses.csv": pd.concat(points, ignore_index=True),
        "Figure_10f_errors.csv": pd.DataFrame(totals),
        "Figure_10g_intervals.csv": pd.DataFrame(intervals),
    }


def read_maps(validation, alloy, strain):
    path = validation / "Processing_map" / f"{alloy}-{strain:.2f}" / "Processing_map.csv"
    data = read_csv(path)
    if (not data["Alloy"].eq(alloy).all() or not np.allclose(data["True_strain"], strain)
            or set(data["Source"]) != set(SOURCES)):
        raise ValueError(f"Unexpected alloy, strain or source: {path}")
    if (not np.isfinite(data[COORDS + ["eta", "xi"]].to_numpy()).all()
            or (data[COORDS[1]] <= 0).any() or data.duplicated(["Source"] + COORDS).any()):
        raise ValueError(f"Missing, nonfinite or duplicate map data: {path}")
    maps = {s: data[data["Source"] == s] for s in SOURCES}
    ref = maps[SOURCES[0]]
    keys = set(map(tuple, ref[COORDS].to_numpy()))
    if len(keys) != ref[COORDS[0]].nunique() * ref[COORDS[1]].nunique():
        raise ValueError(f"Incomplete temperature/rate grid: {path}")
    for source, table in maps.items():
        if set(map(tuple, table[COORDS].to_numpy())) != keys:
            raise ValueError(f"Grid mismatch for {source}: {path}")
    return maps


def interpolate(table, size, method):
    temperature = table[COORDS[0]].to_numpy()
    log_rate = np.log10(table[COORDS[1]].to_numpy())
    t = np.linspace(temperature.min(), temperature.max(), size)
    r = np.linspace(log_rate.min(), log_rate.max(), size)
    grid = np.meshgrid(t, r)
    coords = np.column_stack((temperature, log_rate))
    fields = []
    for column in ("eta", "xi"):
        values = table[column].to_numpy()
        field = griddata(coords, values, tuple(grid), method=method)
        if np.isnan(field).any():
            nearest = griddata(coords, values, tuple(grid), method="nearest")
            field = np.where(np.isnan(field), nearest, field)
        fields.append(field)
    return t, r, *fields


def map_errors(reference, prediction):
    t, r, eta, xi = reference
    _, _, pred_eta, pred_xi = prediction
    # Central differences inside the grid and first-order differences on its edges.
    def gradient_magnitude(field):
        dr, dt = np.gradient(field, (r[-1] - r[0]) / (len(r) - 1),
                             (t[-1] - t[0]) / (len(t) - 1))
        return np.sqrt(dt ** 2 + dr ** 2)

    grad = gradient_magnitude(eta)
    pred_grad = gradient_magnitude(pred_eta)
    unstable, pred_unstable = xi < 0, pred_xi < 0
    union = np.count_nonzero(unstable | pred_unstable)
    intersection = np.count_nonzero(unstable & pred_unstable)
    return {
        "E_value": np.mean(np.abs(pred_eta - eta) / np.maximum(np.abs(eta), EPSILON)),
        "E_grad": np.mean(np.abs(pred_grad - grad) / np.maximum(grad, EPSILON)),
        "E_overlap": 1 - intersection / union if union else 1.0,
    }


def figures_11_12(validation):
    summaries, errors, panels = [], [], {}
    for alloy, strain in MAP_CASES:
        tables = read_maps(validation, alloy, strain)
        reference = interpolate(tables[SOURCES[0]], 100, "linear")
        for index, (source, table) in enumerate(tables.items(), 1):
            info = {"Alloy": alloy, "True_strain": strain, "Source": source}
            if index > 1:
                prediction = interpolate(table, 100, "linear")
                errors.append(dict(info, **map_errors(reference, prediction)))
            if (alloy, strain) in MAP_PANELS:
                panel = MAP_PANELS[alloy, strain] + str(index)
                fields = interpolate(table, 400, "cubic")
                panels[panel] = fields
                _, _, eta, xi = fields
                summaries.append(dict(info, Panel=panel, Nodes=len(table),
                                      Eta_min=eta.min(), Eta_max=eta.max(),
                                      Unstable_grid_fraction=np.mean(xi < 0)))
    return {
        "Figure_11_map_summary.csv": pd.DataFrame(summaries),
        "Figure_12_errors.csv": pd.DataFrame(errors),
    }, panels


def save_maps(panels, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for panel, (t, r, eta, xi) in panels.items():
        fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
        colors = ax.contourf(t, r, eta, levels=50, cmap="jet")
        if xi.min() < 0 < xi.max():
            ax.contour(t, r, xi, levels=[0], colors="red", linewidths=1.2)
        fig.colorbar(colors, ax=ax, label="Power dissipation efficiency")
        title = f"({panel})"
        ax.set(title=title, xlabel="Temperature / °C", ylabel="log10(strain rate / s⁻¹)")
        fig.savefig(output / f"Figure_11_{panel}.png", dpi=300)
        plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=root / "05_Validation")
    parser.add_argument("--output", type=Path,
                        default=Path(datetime.now().strftime("Figure_10_12_%Y%m%d_%H%M%S")))
    args = parser.parse_args()
    tables = figure_10(args.validation)
    maps, panels = figures_11_12(args.validation)
    tables.update(maps)
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, table in tables.items():
        table.to_csv(args.output / filename, index=False, encoding="utf-8-sig")
    save_maps(panels, args.output)
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
