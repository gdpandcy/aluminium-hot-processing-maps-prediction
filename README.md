# Hot processing maps for aluminium alloys

This project uses four XGBoost models to predict Arrhenius parameters (Q, α, n and ln A) from alloy composition and processing conditions. It reconstructs flow curves, generates hot processing maps and compares direct predictions with finite element (FE) results.

## Installation

Tested on Windows with 64-bit Python 3.11.6. Run the commands from the project root in PowerShell. The desktop interfaces require Tkinter. Times New Roman is used for figures. LS-DYNA is required only to run new FE simulations.

```powershell
python -m venv .venv
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m pip install -r requirements.txt
& $python -m pip check
```

[requirements.txt](requirements.txt) pins the 10 direct dependencies to their tested versions. pip resolves their dependencies during installation.

## Quick start

```powershell
& $python '.\03_Prediction & Error_calculation\Prediction.py'
```

1. Select `02_Machine_learning/Trained_models` as the model directory.
2. Enter alloying elements in wt%, temperatures in °C, strain rates in s⁻¹ and true strains. Use comma-separated lists or a strain range such as `0.05:0.05:0.65`.
3. Run the parameter, stress or map prediction tab. Select **保存当前结果** to export CSV tables, PNG figures and the prediction settings.

For a quick check, keep the default composition and processing conditions, set true strain to `0.50` and leave the reference files empty. The expected predictions are Q = 189.5151 kJ/mol, α = 0.018832 MPa⁻¹, n = 4.3457 and ln A = 25.0267.

## Data and scripts

| File | Input | Output |
| --- | --- | --- |
| `01_Database/Constitutive_parameters.xlsx` | 5,652 records with 16 element fractions, five process descriptors and four targets | Training data |
| `01_Database/Literature_sources.xlsx` | Matching rows from 220 publications | Titles and available DOIs |
| `02_Machine_learning/Training.py` | Training workbook and saved hyperparameters | Models, scalers, evaluation metrics and figures |
| `03_Prediction & Error_calculation/Prediction.py` | Model directory, composition and conditions | Parameters, flow curves and maps |
| `04_Finite_element_simulation/Stress_extraction.py` | Directory containing LS-DYNA `elout` files | Stress curves, map data and a summary CSV |
| `04_Finite_element_simulation/Processing_map.py` | One map CSV and a true strain | One 600 dpi PNG |
| `03_Prediction & Error_calculation/Error_calculation.py` | Reference and candidate CSVs at a common strain | Value, gradient magnitude and instability overlap errors in the GUI |

For Figures 10-12, run the following from the project root:

```powershell
& $python '.\03_Prediction & Error_calculation\Recalculate_Figures_10_12.py'
```

The script reads `05_Validation`, writes five CSV tables and nine map figures to a new timestamped directory, and accepts `--validation` and `--output` paths. Figure 10 uses published strain points within 0.05-0.44 and linear interpolation. Figure 11 uses a 400 x 400 cubic grid; Figure 12 uses a 100 x 100 linear grid.

## Retraining

Keep the original row order and `USE_SAVED_PARAMS = True`. The commands below train in a fresh directory using the supplied hyperparameters.

```powershell
$run = Join-Path (Get-Location).Path 'retraining'
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath '.\01_Database\Constitutive_parameters.xlsx' -Destination $run
Copy-Item -LiteralPath '.\02_Machine_learning\Hyperparameters.json' -Destination (Join-Path $run 'best_xgb_params_single_output_unified.json')
$source = Get-Content -LiteralPath '.\02_Machine_learning\Training.py' -Raw -Encoding UTF8
$source = $source.Replace('数据集文件路径.xlsx', 'Constitutive_parameters.xlsx').Replace('输出文件夹路径', 'figures')
[IO.File]::WriteAllText((Join-Path $run 'Training.py'), $source, [Text.UTF8Encoding]::new($false))
Push-Location -LiteralPath $run
try {
    & $python -c "import runpy, mimetypes; mimetypes.MimeTypes.read_windows_registry = lambda *args: None; runpy.run_path('Training.py', run_name='__main__')"
    if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
} finally {
    Pop-Location
}
```

The launcher skips Windows registry lookups for MIME types to support restricted environments. The script uses seed 42, CPU execution and one thread. After filtering, 5,634 records remain, with 4,788 for development and 846 for testing. The reference test R² values are **0.9763, 0.8929, 0.9540 and 0.9643** for Q, α, n and ln A. All 12 regenerated pickle files matched the supplied files byte for byte in the original environment. A fresh installation may resolve different indirect dependencies.

## FE post-processing and validation

```powershell
& $python '.\04_Finite_element_simulation\Stress_extraction.py'
& $python '.\04_Finite_element_simulation\Processing_map.py'
& $python '.\03_Prediction & Error_calculation\Error_calculation.py'
```

- **Stress extraction.** Select a root directory organised as `1#/350-0.01/elout`, with alloy ID, temperature and nominal strain rate. IDs are defined in `04_Finite_element_simulation/Simulation_conditions.xlsx`. The script uses the axial stress column `sig-zz` and the motion profile in `Example_model.k`. Adjust the contact time and compression rate for other models. Map calculations require four or more valid rates per temperature and strain.
- **Plotting.** Select a map CSV and a true strain. Required columns are `真应变`, `温度`, `功率耗散效率η`, `失稳系数ξ` and either `应变速率` or `lg_应变速率`. Grey shading marks ξ < 0.
- **Comparison.** Use matching temperature and rate grids. The reference CSV must start with `温度,应变速率,真应变,应力值,应变速率敏感指数m,功率耗散效率η,失稳系数ξ`. Remove the leading element columns from a copy of the FE table before comparison. The direct ML map CSV can be used as exported. The default interpolation is linear with nearest-neighbour filling. The overlap error returns 1 when both instability regions are empty.

For optional parameter comparisons, supply one row per strain with `ε,Q,α,n,lnA`. For flow-curve comparisons, select both the literature and FE CSVs with `温度,应变速率,真应变,应力值`.

The package includes one example FE deck. Processed validation data, including the literature reference curves and maps, ML-predicted results and FEM-corrected results, are provided in `05_Validation`.
