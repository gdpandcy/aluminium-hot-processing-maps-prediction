import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

DPI = 600
FIG_SIZE = (6, 6)

AXIS_LABEL_SIZE = 26
TICK_LABEL_SIZE = 14
CBAR_TICK_SIZE = 14

COLOR_MAP = 'jet'
ALPHA_INSTABILITY = 0.5
INSTABILITY_COLOR = 'gray'

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'

def process_file(df, strain_target, output_dir):
    strains = df['真应变'].to_numpy(dtype=float)
    matched = np.unique(strains[np.isclose(strains, strain_target, rtol=1e-4, atol=1e-4)])
    if len(matched) > 1:
        closest = matched[np.argmin(np.abs(matched - strain_target))]
        mask = strains == closest
    else:
        mask = np.isclose(strains, strain_target, rtol=1e-4, atol=1e-4)
    sub = df[mask].copy()

    if sub.empty:
        raise ValueError(f"文件中没有真应变为 {strain_target:g} 的数据。")
    if len(sub) < 4:
        raise ValueError("该应变下的数据点不足 4 个。")

    columns = ['温度', 'lg_应变速率', '功率耗散效率η', '失稳系数ξ']
    if not np.isfinite(sub[columns].to_numpy(dtype=float)).all():
        raise ValueError("该应变下存在缺失或无效数据。")

    T = sub['温度'].values
    lg_strain_rate = sub['lg_应变速率'].values
    eta = sub['功率耗散效率η'].values
    xi = sub['失稳系数ξ'].values

    if len(np.unique(T)) < 2 or len(np.unique(lg_strain_rate)) < 2:
        raise ValueError("插值需要至少两个温度和两个应变速率。")

    T_min, T_max = T.min(), T.max()
    lg_min, lg_max = lg_strain_rate.min(), lg_strain_rate.max()

    T_grid = np.linspace(T_min, T_max, 400)
    lg_grid = np.linspace(lg_min, lg_max, 400)
    T_mesh, lg_mesh = np.meshgrid(T_grid, lg_grid)

    points = np.column_stack((T, lg_strain_rate))

    try:
        eta_grid = griddata(points, eta, (T_mesh, lg_mesh), method='cubic')
        xi_grid = griddata(points, xi, (T_mesh, lg_mesh), method='cubic')
    except Exception:
        eta_grid = None
        xi_grid = None

    if eta_grid is None or np.any(np.isnan(eta_grid)):
        try:
            eta_grid = griddata(points, eta, (T_mesh, lg_mesh), method='linear')
        except Exception as exc:
            raise ValueError("功率耗散效率插值失败。") from exc
    if xi_grid is None or np.any(np.isnan(xi_grid)):
        try:
            xi_grid = griddata(points, xi, (T_mesh, lg_mesh), method='linear')
        except Exception as exc:
            raise ValueError("失稳系数插值失败。") from exc

    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=DPI)

    contour = ax.contourf(T_mesh, lg_mesh, eta_grid, levels=50, cmap=COLOR_MAP)
    cbar = fig.colorbar(contour, ax=ax, orientation='vertical', pad=0.1, shrink=0.65)
    cbar.ax.tick_params(labelsize=CBAR_TICK_SIZE)

    from matplotlib.colors import ListedColormap
    mask_inst = (xi_grid < 0) & (~np.isnan(xi_grid))
    inst_data = np.ma.masked_where(~mask_inst, np.ones_like(xi_grid))
    cmap_inst = ListedColormap([INSTABILITY_COLOR])
    ax.pcolormesh(T_mesh, lg_mesh, inst_data, cmap=cmap_inst,
                  alpha=ALPHA_INSTABILITY, shading='auto')

    ax.set_xlabel('Temperature / ℃', fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel(r'lg( $\dot{\varepsilon}$ / s$^{-1}$ )', fontsize=AXIS_LABEL_SIZE)
    ax.tick_params(axis='both', labelsize=TICK_LABEL_SIZE)

    ax.set_xlim(T_min, T_max)
    ax.set_ylim(lg_min, lg_max)

    ax.set_box_aspect(1)

    os.makedirs(output_dir, exist_ok=True)
    strain_label = f"{strain_target:.2f}"
    if float(strain_label) != strain_target:
        strain_label = str(strain_target)
    filename = f"processing_map_ε_{strain_label}.png"
    save_path = os.path.join(output_dir, filename)
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return save_path

def read_data(file_path):
    try:
        df = pd.read_csv(file_path, encoding='utf-8-sig')
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding='gbk')

    df.columns = df.columns.str.strip()
    required = ['真应变', '温度', '功率耗散效率η', '失稳系数ξ']
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError("缺少数据列：" + "、".join(missing))
    if 'lg_应变速率' not in df.columns:
        if '应变速率' not in df.columns:
            raise ValueError("缺少应变速率或 lg_应变速率列。")
        rates = pd.to_numeric(df['应变速率'])
        if (rates <= 0).any():
            raise ValueError("应变速率必须为正数。")
        df['lg_应变速率'] = np.log10(rates)
    for column in required + ['lg_应变速率']:
        df[column] = pd.to_numeric(df[column])
    return df

def main():
    try:
        file_path = input("请输入数据文件路径（CSV）：").strip().strip('"')
        if not os.path.isfile(file_path):
            raise ValueError("找不到数据文件，请检查路径。")
        df = read_data(file_path)
        strain = float(input("请输入目标真应变：").strip())
        if not np.isfinite(strain):
            raise ValueError("请输入有效的真应变。")
        output_dir = input("请输入输出文件夹路径（留空保存至数据文件所在目录）：").strip().strip('"')
        if not output_dir:
            output_dir = os.path.dirname(os.path.abspath(file_path))
        saved = process_file(df, strain, output_dir)
        print(f"已保存：{saved}")
    except (OSError, ValueError) as exc:
        print(f"绘图失败：{exc}")

if __name__ == "__main__":
    main()
