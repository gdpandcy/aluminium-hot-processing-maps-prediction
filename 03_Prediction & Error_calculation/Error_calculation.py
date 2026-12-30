import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
from scipy.spatial.distance import cdist
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress
import warnings

warnings.filterwarnings('ignore')

KRIGING_AVAILABLE = False

try:
    from pykrige.ok import OrdinaryKriging

    KRIGING_AVAILABLE = True
except ImportError:
    KRIGING_AVAILABLE = False

# ==================== 参数设置 ====================

DEFAULT_WEIGHT_VALUE = 1.0  # 数值误差权重
DEFAULT_WEIGHT_GRAD = 1.0  # 梯度误差权重
DEFAULT_WEIGHT_OVERLAP = 1.0  # 重叠度误差权重
DEFAULT_GRID_SIZE = 100  # n×n网格大小
DEFAULT_EPSILON = 1e-10  # 防止除零的小量
DEFAULT_STRAIN_VALUE = 0.5  # 默认应变值

TRUE_TEMP_COL = 0
TRUE_STRAIN_RATE_COL = 1
TRUE_STRAIN_COL = 2
TRUE_ETA_COL = 5
TRUE_XI_COL = 6

PRED_STRAIN_COL = 0
PRED_TEMP_COL = 1
PRED_STRAIN_RATE_COL = 2
PRED_ETA_COL = 4
PRED_XI_COL = 5

# ==================== 数据处理类 ====================

class ThermalProcessingMapEvaluator:
    def __init__(self):
        self.true_path = ""
        self.pred_path = ""
        self.strain_value = DEFAULT_STRAIN_VALUE
        self.weight_value = DEFAULT_WEIGHT_VALUE
        self.weight_grad = DEFAULT_WEIGHT_GRAD
        self.weight_overlap = DEFAULT_WEIGHT_OVERLAP
        self.grid_size = DEFAULT_GRID_SIZE
        self.epsilon = DEFAULT_EPSILON

        self.results = {}

        self.true_data = None
        self.pred_data = None

    def set_parameters(self, weight_value, weight_grad, weight_overlap, grid_size, epsilon):

        self.weight_value = float(weight_value)
        self.weight_grad = float(weight_grad)
        self.weight_overlap = float(weight_overlap)
        self.grid_size = int(grid_size)
        self.epsilon = float(epsilon)

    def detect_encoding(self, file_path):

        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig', 'latin1', 'cp1252']

        for enc in encodings:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    f.read()
                return enc
            except (UnicodeDecodeError, LookupError):
                continue

        return 'utf-8'

    def read_csv(self, path):
        encoding = self.detect_encoding(path)
        return pd.read_csv(path, encoding=encoding, sep=None, engine="python")

    def load_data(self, true_path, pred_path, strain_value, tolerance=1e-4):
        self.true_data = self.read_csv(true_path)
        self.pred_data = self.read_csv(pred_path)
        if self.true_data.shape[1] < 7 or self.pred_data.shape[1] < 6:
            raise ValueError("请检查真实数据和预测数据的 CSV 列数。")

        # 温度在首列时，预测文件沿用真实数据格式，需转换应变速率。
        first_column = self.pred_data.columns[0].strip().lower()
        if first_column.startswith(("温度", "temperature")):
            if self.pred_data.shape[1] < 7:
                raise ValueError("以温度开头的预测数据须包含七列。")
            self.pred_data = self.pred_data.iloc[:, [2, 0, 1, 4, 5, 6]].copy()
            rates = self.pred_data.iloc[:, PRED_STRAIN_RATE_COL].to_numpy(dtype=float)
            if np.any(rates <= 0):
                raise ValueError("应变速率必须为正数。")
            self.pred_data.isetitem(PRED_STRAIN_RATE_COL, np.log10(rates))

        true_mask = np.abs(self.true_data.iloc[:, TRUE_STRAIN_COL] - strain_value) < tolerance
        pred_mask = np.abs(self.pred_data.iloc[:, PRED_STRAIN_COL] - strain_value) < tolerance

        true_filtered = self.true_data[true_mask].copy()
        pred_filtered = self.pred_data[pred_mask].copy()

        if len(true_filtered) == 0:
            raise ValueError(f"真实数据中没有找到应变值为{strain_value}的数据")
        if len(pred_filtered) == 0:
            raise ValueError(f"预测数据中没有找到应变值为{strain_value}的数据")

        true_T = true_filtered.iloc[:, TRUE_TEMP_COL].values.astype(float)
        true_log_eps = np.log10(true_filtered.iloc[:, TRUE_STRAIN_RATE_COL].values.astype(float))
        true_eta = true_filtered.iloc[:, TRUE_ETA_COL].values.astype(float)
        true_xi = true_filtered.iloc[:, TRUE_XI_COL].values.astype(float)

        pred_T = pred_filtered.iloc[:, PRED_TEMP_COL].values.astype(float)
        pred_log_eps = pred_filtered.iloc[:, PRED_STRAIN_RATE_COL].values.astype(float)
        pred_eta = pred_filtered.iloc[:, PRED_ETA_COL].values.astype(float)
        pred_xi = pred_filtered.iloc[:, PRED_XI_COL].values.astype(float)

        return (true_T, true_log_eps, true_eta, true_xi), (pred_T, pred_log_eps, pred_eta, pred_xi)

    def kriging_interpolation(self, x, y, z, grid_n=100):

        global KRIGING_AVAILABLE

        xi = np.linspace(x.min(), x.max(), grid_n)
        yi = np.linspace(y.min(), y.max(), grid_n)
        xi_grid, yi_grid = np.meshgrid(xi, yi)

        if KRIGING_AVAILABLE:

            try:

                OK = OrdinaryKriging(
                    x, y, z,
                    variogram_model='linear',
                    verbose=False,
                    enable_plotting=False,
                    nlags=10,
                    weight=True
                )

                zi, ss = OK.execute('grid', xi, yi)

                zi = zi.reshape(grid_n, grid_n)

                return xi_grid, yi_grid, zi

            except Exception as e:
                print(f"克里金插值失败，使用备用方法: {e}")
                KRIGING_AVAILABLE = False

        points = np.column_stack((x, y))
        values = z

        zi = griddata(points, values, (xi_grid, yi_grid), method='linear', fill_value=np.nan)

        if np.any(np.isnan(zi)):
            zi_filled = griddata(points, values, (xi_grid, yi_grid), method='nearest')
            nan_mask = np.isnan(zi)
            zi[nan_mask] = zi_filled[nan_mask]

        return xi_grid, yi_grid, zi

    def compute_value_error(self, true_grid, pred_grid):

        denominator = np.maximum(np.abs(true_grid), self.epsilon)
        relative_error = np.abs(pred_grid - true_grid) / denominator

        avg_error = np.nanmean(relative_error)
        return avg_error

    def compute_gradient_error(self, true_grid, pred_grid, T_range, log_eps_range):

        n_rows, n_cols = true_grid.shape

        dT = (T_range[1] - T_range[0]) / (n_cols - 1)
        d_log_eps = (log_eps_range[1] - log_eps_range[0]) / (n_rows - 1)

        # 计算梯度（使用中心差分，边界使用向前/向后差分）
        grad_T_true = np.zeros_like(true_grid)
        grad_log_eps_true = np.zeros_like(true_grid)
        grad_T_pred = np.zeros_like(pred_grid)
        grad_log_eps_pred = np.zeros_like(pred_grid)

        for i in range(n_rows):
            for j in range(n_cols):
                if j == 0:

                    grad_T_true[i, j] = (true_grid[i, j + 1] - true_grid[i, j]) / dT
                    grad_T_pred[i, j] = (pred_grid[i, j + 1] - pred_grid[i, j]) / dT
                elif j == n_cols - 1:

                    grad_T_true[i, j] = (true_grid[i, j] - true_grid[i, j - 1]) / dT
                    grad_T_pred[i, j] = (pred_grid[i, j] - pred_grid[i, j - 1]) / dT
                else:

                    grad_T_true[i, j] = (true_grid[i, j + 1] - true_grid[i, j - 1]) / (2 * dT)
                    grad_T_pred[i, j] = (pred_grid[i, j + 1] - pred_grid[i, j - 1]) / (2 * dT)

        for i in range(n_rows):
            for j in range(n_cols):
                if i == 0:

                    grad_log_eps_true[i, j] = (true_grid[i + 1, j] - true_grid[i, j]) / d_log_eps
                    grad_log_eps_pred[i, j] = (pred_grid[i + 1, j] - pred_grid[i, j]) / d_log_eps
                elif i == n_rows - 1:

                    grad_log_eps_true[i, j] = (true_grid[i, j] - true_grid[i - 1, j]) / d_log_eps
                    grad_log_eps_pred[i, j] = (pred_grid[i, j] - pred_grid[i - 1, j]) / d_log_eps
                else:

                    grad_log_eps_true[i, j] = (true_grid[i + 1, j] - true_grid[i - 1, j]) / (2 * d_log_eps)
                    grad_log_eps_pred[i, j] = (pred_grid[i + 1, j] - pred_grid[i - 1, j]) / (2 * d_log_eps)

        grad_magnitude_true = np.sqrt(grad_T_true ** 2 + grad_log_eps_true ** 2)
        grad_magnitude_pred = np.sqrt(grad_T_pred ** 2 + grad_log_eps_pred ** 2)

        denominator = np.maximum(grad_magnitude_true, self.epsilon)
        grad_error = np.abs(grad_magnitude_pred - grad_magnitude_true) / denominator

        avg_grad_error = np.nanmean(grad_error)
        return avg_grad_error

    def compute_overlap_error(self, true_xi_grid, pred_xi_grid):

        # 判断失稳区（ξ < 0）
        true_instability = true_xi_grid < 0
        pred_instability = pred_xi_grid < 0

        intersection = np.logical_and(true_instability, pred_instability).sum()
        union = np.logical_or(true_instability, pred_instability).sum()

        if union == 0:
            jaccard_similarity = 0.0
        else:
            jaccard_similarity = intersection / union

        jaccard_distance = 1.0 - jaccard_similarity
        return jaccard_distance

    def calculate_errors(self):

        try:

            (true_T, true_log_eps, true_eta, true_xi), (pred_T, pred_log_eps, pred_eta, pred_xi) = self.load_data(
                self.true_path, self.pred_path, self.strain_value
            )

            T_min = min(true_T.min(), pred_T.min())
            T_max = max(true_T.max(), pred_T.max())
            log_eps_min = min(true_log_eps.min(), pred_log_eps.min())
            log_eps_max = max(true_log_eps.max(), pred_log_eps.max())

            true_T_grid, true_log_eps_grid, true_eta_grid = self.kriging_interpolation(
                true_T, true_log_eps, true_eta, grid_n=self.grid_size
            )
            pred_T_grid, pred_log_eps_grid, pred_eta_grid = self.kriging_interpolation(
                pred_T, pred_log_eps, pred_eta, grid_n=self.grid_size
            )

            _, _, true_xi_grid = self.kriging_interpolation(
                true_T, true_log_eps, true_xi, grid_n=self.grid_size
            )
            _, _, pred_xi_grid = self.kriging_interpolation(
                pred_T, pred_log_eps, pred_xi, grid_n=self.grid_size
            )

            value_error = self.compute_value_error(true_eta_grid, pred_eta_grid)

            T_range = (T_min, T_max)
            log_eps_range = (log_eps_min, log_eps_max)
            grad_error = self.compute_gradient_error(true_eta_grid, pred_eta_grid, T_range, log_eps_range)

            overlap_error = self.compute_overlap_error(true_xi_grid, pred_xi_grid)

            weighted_value_error = value_error * self.weight_value
            weighted_grad_error = grad_error * self.weight_grad
            weighted_overlap_error = overlap_error * self.weight_overlap

            total_weight = self.weight_value + self.weight_grad + self.weight_overlap
            total_error = (weighted_value_error + weighted_grad_error + weighted_overlap_error) / total_weight

            self.results = {
                'value_error': value_error,
                'grad_error': grad_error,
                'overlap_error': overlap_error,
                'weighted_value_error': weighted_value_error,
                'weighted_grad_error': weighted_grad_error,
                'weighted_overlap_error': weighted_overlap_error,
                'total_error': total_error,
                'total_weight': total_weight,
                'grid_size': self.grid_size,
                'strain_value': self.strain_value,
                'kriging_available': KRIGING_AVAILABLE,
                'data_points_true': len(true_T),
                'data_points_pred': len(pred_T),
                'temperature_range': (T_min, T_max),
                'log_strain_rate_range': (log_eps_min, log_eps_max)
            }

            return True

        except Exception as e:
            self.results = {'error': str(e)}
            return False

# ==================== GUI界面 ====================

class ThermalProcessingMapGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("铝合金热加工图预测评价系统")
        self.root.geometry("900x700")

        self.evaluator = ThermalProcessingMapEvaluator()

        self.create_widgets()

        self.update_parameter_display()

    def create_widgets(self):

        title_label = tk.Label(self.root, text="铝合金热加工图预测评价系统",
                               font=("Arial", 16, "bold"))
        title_label.pack(pady=10)

        main_frame = tk.Frame(self.root)
        main_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)

        left_frame = tk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        right_frame = tk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))

        param_label = tk.Label(left_frame, text="参数设置", font=("Arial", 12, "bold"))
        param_label.pack(anchor=tk.W, pady=(0, 10))

        self.true_entry = self.create_file_input(left_frame, "真实数据文件路径")
        self.pred_entry = self.create_file_input(left_frame, "预测数据文件路径")

        strain_frame = tk.Frame(left_frame)
        strain_frame.pack(fill=tk.X, pady=5)

        tk.Label(strain_frame, text="真应变值:", width=15, anchor=tk.W).pack(side=tk.LEFT)
        self.strain_entry = tk.Entry(strain_frame, width=15)
        self.strain_entry.pack(side=tk.LEFT, padx=5)
        self.strain_entry.insert(0, str(DEFAULT_STRAIN_VALUE))

        grid_frame = tk.Frame(left_frame)
        grid_frame.pack(fill=tk.X, pady=5)

        tk.Label(grid_frame, text="网格大小(n):", width=15, anchor=tk.W).pack(side=tk.LEFT)
        self.grid_entry = tk.Entry(grid_frame, width=15)
        self.grid_entry.pack(side=tk.LEFT, padx=5)
        self.grid_entry.insert(0, str(DEFAULT_GRID_SIZE))

        weight_label = tk.Label(left_frame, text="误差权重设置", font=("Arial", 11, "bold"))
        weight_label.pack(anchor=tk.W, pady=(15, 5))

        value_weight_frame = tk.Frame(left_frame)
        value_weight_frame.pack(fill=tk.X, pady=2)

        tk.Label(value_weight_frame, text="数值误差权重:", width=15, anchor=tk.W).pack(side=tk.LEFT)
        self.value_weight_entry = tk.Entry(value_weight_frame, width=15)
        self.value_weight_entry.pack(side=tk.LEFT, padx=5)
        self.value_weight_entry.insert(0, str(DEFAULT_WEIGHT_VALUE))

        grad_weight_frame = tk.Frame(left_frame)
        grad_weight_frame.pack(fill=tk.X, pady=2)

        tk.Label(grad_weight_frame, text="梯度误差权重:", width=15, anchor=tk.W).pack(side=tk.LEFT)
        self.grad_weight_entry = tk.Entry(grad_weight_frame, width=15)
        self.grad_weight_entry.pack(side=tk.LEFT, padx=5)
        self.grad_weight_entry.insert(0, str(DEFAULT_WEIGHT_GRAD))

        overlap_weight_frame = tk.Frame(left_frame)
        overlap_weight_frame.pack(fill=tk.X, pady=2)

        tk.Label(overlap_weight_frame, text="重叠度误差权重:", width=15, anchor=tk.W).pack(side=tk.LEFT)
        self.overlap_weight_entry = tk.Entry(overlap_weight_frame, width=15)
        self.overlap_weight_entry.pack(side=tk.LEFT, padx=5)
        self.overlap_weight_entry.insert(0, str(DEFAULT_WEIGHT_OVERLAP))

        epsilon_frame = tk.Frame(left_frame)
        epsilon_frame.pack(fill=tk.X, pady=5)

        tk.Label(epsilon_frame, text="防零常数(ε):", width=15, anchor=tk.W).pack(side=tk.LEFT)
        self.epsilon_entry = tk.Entry(epsilon_frame, width=15)
        self.epsilon_entry.pack(side=tk.LEFT, padx=5)
        self.epsilon_entry.insert(0, str(DEFAULT_EPSILON))

        button_frame = tk.Frame(left_frame)
        button_frame.pack(pady=20)

        tk.Button(button_frame, text="计算误差", command=self.calculate_errors,
                  bg="lightblue", width=15).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="重置参数", command=self.reset_parameters,
                  bg="lightyellow", width=15).pack(side=tk.LEFT, padx=5)

        param_display_label = tk.Label(left_frame, text="当前参数", font=("Arial", 11, "bold"))
        param_display_label.pack(anchor=tk.W, pady=(20, 5))

        self.param_display = tk.Text(left_frame, height=10, width=40)
        self.param_display.pack(fill=tk.BOTH, expand=True)

        result_label = tk.Label(right_frame, text="计算结果", font=("Arial", 12, "bold"))
        result_label.pack(anchor=tk.W, pady=(0, 10))

        self.result_text = tk.Text(right_frame, height=25, width=50, font=("Courier", 10))
        self.result_text.pack(fill=tk.BOTH, expand=True)

        scrollbar = tk.Scrollbar(self.result_text)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.result_text.yview)

        self.status_label = tk.Label(self.root, text="就绪", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def create_file_input(self, parent, label):
        frame = tk.Frame(parent)
        frame.pack(fill=tk.X, pady=5)
        tk.Label(frame, text=label, width=15, anchor=tk.W).pack(side=tk.LEFT)
        entry = tk.Entry(frame, width=30)
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        tk.Button(frame, text="浏览", width=10,
                  command=lambda: self.browse_file(entry, label)).pack(side=tk.LEFT)
        return entry

    def browse_file(self, entry, label):
        path = filedialog.askopenfilename(
            parent=self.root, title=f"选择{label}", filetypes=[("CSV", "*.csv")]
        )
        if path:
            entry.delete(0, tk.END)
            entry.insert(0, path)
            self.update_status(f"已选择 {os.path.basename(path)}")

    def update_parameter_display(self):

        self.param_display.delete(1.0, tk.END)

        strain_value = self.strain_entry.get() or DEFAULT_STRAIN_VALUE
        grid_size = self.grid_entry.get() or DEFAULT_GRID_SIZE
        weight_value = self.value_weight_entry.get() or DEFAULT_WEIGHT_VALUE
        weight_grad = self.grad_weight_entry.get() or DEFAULT_WEIGHT_GRAD
        weight_overlap = self.overlap_weight_entry.get() or DEFAULT_WEIGHT_OVERLAP
        epsilon = self.epsilon_entry.get() or DEFAULT_EPSILON

        param_text = f"""当前参数设置:

文件格式:
  真实数据: 温度、应变速率、真应变、应力、m、η、ξ
  预测数据: 真应变、温度、lg(应变速率)、m、η、ξ
  预测数据也可使用上述真实数据格式。

应变值: {strain_value}
网格大小: {grid_size}×{grid_size}
防零常数(ε): {epsilon}

误差权重:
  数值误差: {weight_value}
  梯度误差: {weight_grad}
  重叠度误差: {weight_overlap}
  总权重: {float(weight_value) + float(weight_grad) + float(weight_overlap):.2f}

插值方法: {'克里金插值' if KRIGING_AVAILABLE else '备用插值'}

"""
        self.param_display.insert(1.0, param_text)

    def reset_parameters(self):

        self.true_entry.delete(0, tk.END)
        self.pred_entry.delete(0, tk.END)
        self.strain_entry.delete(0, tk.END)
        self.strain_entry.insert(0, str(DEFAULT_STRAIN_VALUE))
        self.grid_entry.delete(0, tk.END)
        self.grid_entry.insert(0, str(DEFAULT_GRID_SIZE))
        self.value_weight_entry.delete(0, tk.END)
        self.value_weight_entry.insert(0, str(DEFAULT_WEIGHT_VALUE))
        self.grad_weight_entry.delete(0, tk.END)
        self.grad_weight_entry.insert(0, str(DEFAULT_WEIGHT_GRAD))
        self.overlap_weight_entry.delete(0, tk.END)
        self.overlap_weight_entry.insert(0, str(DEFAULT_WEIGHT_OVERLAP))
        self.epsilon_entry.delete(0, tk.END)
        self.epsilon_entry.insert(0, str(DEFAULT_EPSILON))

        self.update_parameter_display()
        self.update_status("参数已重置为默认值")

    def update_status(self, message):

        self.status_label.config(text=message)
        self.root.update()

    def calculate_errors(self):

        true_path = self.true_entry.get().strip().strip('"')
        pred_path = self.pred_entry.get().strip().strip('"')
        strain_value = self.strain_entry.get()
        grid_size = self.grid_entry.get()
        weight_value = self.value_weight_entry.get()
        weight_grad = self.grad_weight_entry.get()
        weight_overlap = self.overlap_weight_entry.get()
        epsilon = self.epsilon_entry.get()

        for label, path in (("真实数据", true_path), ("预测数据", pred_path)):
            if not os.path.isfile(path):
                self.update_status(f"请选择有效的{label} CSV 文件。")
                return
        if os.path.samefile(true_path, pred_path):
            self.update_status("请分别选择两个不同的 CSV 文件。")
            return

        try:
            strain_value = float(strain_value)
            grid_size = int(grid_size)
            weight_value = float(weight_value)
            weight_grad = float(weight_grad)
            weight_overlap = float(weight_overlap)
            epsilon = float(epsilon)
        except ValueError:
            self.update_status("错误: 参数必须是有效的数字")
            return

        self.evaluator.set_parameters(weight_value, weight_grad, weight_overlap, grid_size, epsilon)
        self.evaluator.true_path = true_path
        self.evaluator.pred_path = pred_path
        self.evaluator.strain_value = strain_value

        self.update_parameter_display()

        self.update_status("正在计算误差，请稍候...")
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(1.0, "正在计算误差，请稍候...")

        success = self.evaluator.calculate_errors()

        if success:
            self.display_results()
            self.update_status("计算完成")
        else:
            error_msg = self.evaluator.results.get('error', '未知错误')
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(1.0, f"计算过程中出现错误:\n\n{error_msg}")
            self.update_status(f"计算失败: {error_msg}")

    def display_results(self):

        results = self.evaluator.results

        result_text = f"""
{'=' * 50}
铝合金热加工图预测评价结果
{'=' * 50}

计算条件:
  应变值: {results['strain_value']}
  网格大小: {results['grid_size']}×{results['grid_size']}
  插值方法: {'克里金插值' if results['kriging_available'] else '备用插值'}

数据信息:
  真实数据点数: {results['data_points_true']}
  预测数据点数: {results['data_points_pred']}
  温度范围: {results['temperature_range'][0]:.1f} ~ {results['temperature_range'][1]:.1f} °C
  对数应变速率范围: {results['log_strain_rate_range'][0]:.3f} ~ {results['log_strain_rate_range'][1]:.3f}

原始误差值（未加权）:
  1. 数值误差: {results['value_error']:.6f}
  2. 梯度误差: {results['grad_error']:.6f}
  3. 重叠度误差: {results['overlap_error']:.6f}

误差权重设置:
  数值误差权重: {self.evaluator.weight_value}
  梯度误差权重: {self.evaluator.weight_grad}
  重叠度误差权重: {self.evaluator.weight_overlap}
  总权重: {results['total_weight']:.2f}

加权后误差值:
  1. 数值误差: {results['weighted_value_error']:.6f}
  2. 梯度误差: {results['weighted_grad_error']:.6f}
  3. 重叠度误差: {results['weighted_overlap_error']:.6f}

总误差（加权平均）:
  E_total = {results['total_error']:.6f}

误差贡献比例:
  数值误差: {results['weighted_value_error'] / results['total_error'] / results['total_weight'] * 100 if results['total_error'] else 0:.1f}%
  梯度误差: {results['weighted_grad_error'] / results['total_error'] / results['total_weight'] * 100 if results['total_error'] else 0:.1f}%
  重叠度误差: {results['weighted_overlap_error'] / results['total_error'] / results['total_weight'] * 100 if results['total_error'] else 0:.1f}%

{'=' * 50}
"""

        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(1.0, result_text)

def main():
    root = tk.Tk()
    app = ThermalProcessingMapGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
