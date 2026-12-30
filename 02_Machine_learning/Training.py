import os
import sys

RANDOM_SEED = 42
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
import traceback
from datetime import datetime

def _report_unhandled_error(exc_type, exc_value, exc_tb):
    traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)
    error_path = os.path.join(SCRIPT_DIR, 'xgb_运行错误日志.txt')
    try:
        with open(error_path, 'a', encoding='utf-8') as error_file:
            error_file.write('\n' + '=' * 72 + '\n')
            error_file.write(f'{datetime.now().isoformat(timespec="seconds")}\n')
            error_file.write(f'Python: {sys.executable}\nScript: {__file__}\n')
            traceback.print_exception(exc_type, exc_value, exc_tb, file=error_file)
        print(f'完整错误信息已保存至：{error_path}', file=sys.stderr, flush=True)
    except OSError as log_error:
        print(f'错误日志无法写入：{log_error}', file=sys.stderr, flush=True)

sys.excepthook = _report_unhandled_error
print(f'正在启动：{os.path.basename(__file__)}', flush=True)
print(f'Python解释器：{sys.executable}', flush=True)

for _thread_env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                    'BLIS_NUM_THREADS'):
    os.environ[_thread_env] = '1'
os.environ['OMP_DYNAMIC'] = 'FALSE'
os.environ['MKL_DYNAMIC'] = 'FALSE'

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
import seaborn as sns
import os
import warnings
import pickle
import json
from scipy import stats
import random
import shap
from matplotlib.ticker import MultipleLocator
from matplotlib.text import Text

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

warnings.filterwarnings('ignore')

# ===================== 全局配置 =====================
plt.switch_backend('Agg')
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 20
plt.rcParams['axes.linewidth'] = 2.0
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['xtick.major.width'] = 2.0
plt.rcParams['ytick.major.width'] = 2.0
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.major.size'] = 8
plt.rcParams['ytick.major.size'] = 8
plt.rcParams['legend.fontsize'] = 20
plt.rcParams['legend.title_fontsize'] = 20

output_dir = r'输出文件夹路径'
os.makedirs(output_dir, exist_ok=True)

# ===================== 参数保存/读取开关 =====================
USE_SAVED_PARAMS = True
SAVED_PARAMS_FILE = os.path.join(SCRIPT_DIR, 'best_xgb_params_single_output_unified.json')

# 四个目标模型共用固定权重，仅用于综合损失评价及超参数选择。
FIXED_LOSS_WEIGHTS = {
    'direct': 0.70,
    'stress': 0.20,
    'range': 0.10,
}

# ===================== 物理约束参数 =====================
PARAM_RANGES = {
    'Q': {'min': 85, 'max': 500},
    'α': {'min': 0.001, 'max': 0.1},
    'n': {'min': 2, 'max': 12},
    'LNA': {'min': 10, 'max': 70}
}

R = 8.314

# ===================== 遗传算法配置 =====================
GA_CONFIG = {
    'population_size': 15,
    'generations': 10,
    'crossover_rate': 0.8,
    'mutation_rate': 0.2,
    'elite_size': 2,
    'tournament_size': 3,
}

# ===================== 1. 数据预处理 =====================
df = pd.read_excel(r"数据集文件路径.xlsx", header=0)

process_feature_columns = [
    'Temperature_range', 'Temperature_mid',
    'Strain_Rate_lg_range', 'Strain_Rate_lg_mid', 'Strain',
]
lnA_source_columns = [name for name in ('Ln(A)', 'ln(A)', 'LNA', 'lnA')
                      if name in df.columns]
if len(lnA_source_columns) != 1:
    raise ValueError('数据集必须且只能包含一个lnA目标列：Ln(A)、ln(A)、LNA或lnA。')
target_source_columns = ['Q', 'α', 'n', lnA_source_columns[0]]
required_columns = ['Deformation_Temperature'] + process_feature_columns + target_source_columns
missing_columns = [name for name in required_columns if name not in df.columns]
if missing_columns:
    raise ValueError(f'数据集缺少必要列：{missing_columns}')

target_columns = ['Q', 'α', 'n', 'LNA']
alpha_idx = target_columns.index('α')
print(f"目标参数列表: {target_columns}, α索引: {alpha_idx}")

T_C = df['Temperature_mid'].values
log_strain_rate = df['Strain_Rate_lg_mid'].values
T_K = T_C + 273.15
strain_rate = 10 ** log_strain_rate

element_cols = df.columns[:df.columns.get_loc('Deformation_Temperature')].tolist()
if not element_cols:
    raise ValueError('Deformation_Temperature之前未找到元素成分列。')
raw_feature_columns = element_cols + process_feature_columns
feature_columns_all = raw_feature_columns.copy()

non_zero_rows = df[element_cols].sum(axis=1) != 0
df = df[non_zero_rows].reset_index(drop=True)
T_K = T_K[non_zero_rows]
strain_rate = strain_rate[non_zero_rows]

feature_columns_selected = feature_columns_all.copy()
X_raw = df[feature_columns_selected].values
X = X_raw
y = df[target_source_columns].values
y = pd.DataFrame(y, columns=['Q', 'α', 'n', 'LNA']).values
print(f"全部元素特征数: {len(element_cols)}，工艺特征数: {len(process_feature_columns)}，训练输入特征总数: {len(feature_columns_selected)}")
print(f"训练输入特征: {feature_columns_selected}")

# ===== 根据物理约束范围过滤数据 =====
print("\n===== 根据物理约束范围过滤数据 =====")
param_names = ['Q', 'α', 'n', 'LNA']
mask = np.ones(len(y), dtype=bool)
for i, pname in enumerate(param_names):
    if pname in PARAM_RANGES:
        min_val = PARAM_RANGES[pname]['min']
        max_val = PARAM_RANGES[pname]['max']
        mask &= (y[:, i] >= min_val) & (y[:, i] <= max_val)
if not np.all(mask):
    print(f"过滤前样本数: {len(y)}")
    X = X[mask]
    y = y[mask]
    T_K = T_K[mask]
    strain_rate = strain_rate[mask]
    print(f"过滤后样本数: {len(y)}")
else:
    print("所有样本均在物理约束范围内，无需过滤")

scaler_X = StandardScaler()
X = scaler_X.fit_transform(X)

indices = np.arange(len(X))
X_dev, X_test, y_dev, y_test, T_K_dev, T_K_test, strain_rate_dev, strain_rate_test, idx_dev, idx_test = train_test_split(
    X, y, T_K, strain_rate, indices, test_size=0.15, random_state=42
)
print(f"开发集样本数: {len(X_dev)}, 测试集样本数: {len(X_test)}")

# ===================== 目标参数专门化处理 =====================
scalers_y = {}
y_transform_info = {}
y_dev_scaled = np.zeros_like(y_dev)

for i, target_name in enumerate(target_columns):
    y_target = y_dev[:, i]

    if target_name == 'Q':
        min_val = np.min(y_target)
        if min_val <= 0:
            offset = abs(min_val) + 1
            y_target = y_target + offset
            y_transform_info['Q_offset'] = offset
        y_target_transformed = np.log1p(y_target)
        scaler = StandardScaler()
        y_dev_scaled[:, i] = scaler.fit_transform(y_target_transformed.reshape(-1, 1)).ravel()
        scalers_y[target_name] = scaler

    elif target_name == 'α':
        min_val = np.min(y_target)
        if min_val <= 0:
            offset = abs(min_val) + 0.01
            y_target = y_target + offset
            y_transform_info['α_offset'] = offset
        y_target_transformed = np.log1p(y_target)
        scaler = RobustScaler(quantile_range=(10, 90))
        y_dev_scaled[:, i] = scaler.fit_transform(y_target_transformed.reshape(-1, 1)).ravel()
        scalers_y[target_name] = scaler

    elif target_name == 'n':
        min_val = np.min(y_target)
        if min_val <= 0:
            offset = abs(min_val) + 0.01
            y_target = y_target + offset
            y_transform_info['n_offset'] = offset
        try:
            y_target_positive = y_target + 1e-10
            y_target_transformed, lambda_val = stats.boxcox(y_target_positive)
            scaler = StandardScaler()
            y_dev_scaled[:, i] = scaler.fit_transform(y_target_transformed.reshape(-1, 1)).ravel()
            scalers_y[target_name] = scaler
            y_transform_info['n_lambda'] = lambda_val
            y_transform_info['n_boxcox'] = True
        except Exception as e:
            print(f"n Box-Cox失败，使用对数变换: {e}")
            y_target_transformed = np.log1p(y_target)
            scaler = StandardScaler()
            y_dev_scaled[:, i] = scaler.fit_transform(y_target_transformed.reshape(-1, 1)).ravel()
            scalers_y[target_name] = scaler
            y_transform_info['n_log'] = True

    elif target_name == 'LNA':
        scaler = StandardScaler()
        y_dev_scaled[:, i] = scaler.fit_transform(y_target.reshape(-1, 1)).ravel()
        scalers_y[target_name] = scaler

# ===================== 2. 热力图绘制 =====================
print("\n===== 绘制特征相关性热力图 =====")
X_dev_df = pd.DataFrame(X_dev, columns=feature_columns_selected)
corr_matrix = X_dev_df.corr()

plt.figure(figsize=(16, 12))
sns.heatmap(
    corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
    vmin=-1, vmax=1, linewidths=0.5, cbar=True, cbar_kws={"shrink": 0.8}
)
plt.title('Feature Correlation Heatmap', fontsize=24, weight='bold', pad=20)
plt.gca().invert_yaxis()
plt.xticks(rotation=45, ha='right', fontsize=18)
plt.yticks(rotation=0, fontsize=18)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Feature_Correlation_Heatmap.png'), dpi=300, bbox_inches='tight')
plt.close()


# ===================== 3. 统一物理约束损失函数计算器 =====================
class UnifiedPhysicsLoss:
    def __init__(self, R=8.314):
        self.R = R

    def calculate_stress(self, params, T, epsilon_dot):
        Q = params[:, 0] * 1000
        alpha_val = params[:, 1]
        n_val = params[:, 2]
        lnA = params[:, 3]
        epsilon_dot = np.maximum(epsilon_dot, 1e-10)
        T = np.maximum(T, 1e-10)
        A = np.exp(lnA)
        exponent_term = Q / (self.R * T)
        inner_term = (epsilon_dot * np.exp(exponent_term)) / A
        inner_term = np.maximum(inner_term, 1e-10)
        stress = (1.0 / alpha_val) * np.arcsinh(inner_term ** (1.0 / n_val))
        return stress

    def calculate_direct_loss(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    def calculate_stress_loss_for_single(self, y_pred_single, y_true_single, y_true_others,
                                         param_index, T, epsilon_dot):
        n_samples = len(y_pred_single)
        y_pred_full = np.zeros((n_samples, 4))
        y_true_full = np.zeros((n_samples, 4))
        y_pred_full[:, param_index] = y_pred_single
        y_true_full[:, param_index] = y_true_single
        other_indices = [i for i in range(4) if i != param_index]
        for i, idx in enumerate(other_indices):
            y_pred_full[:, idx] = y_true_others[:, i]
            y_true_full[:, idx] = y_true_others[:, i]
        stress_pred = self.calculate_stress(y_pred_full, T, epsilon_dot)
        stress_true = self.calculate_stress(y_true_full, T, epsilon_dot)
        stress_loss = np.mean((stress_true - stress_pred) ** 2)
        return stress_loss

    def calculate_range_loss_for_single(self, y_pred_single, param_name):
        if param_name not in PARAM_RANGES:
            return 0.0
        min_val = PARAM_RANGES[param_name]['min']
        max_val = PARAM_RANGES[param_name]['max']
        below_min = np.maximum(min_val - y_pred_single, 0)
        above_max = np.maximum(y_pred_single - max_val, 0)
        range_loss = np.mean(below_min ** 2 + above_max ** 2)
        return range_loss

    def calculate_total_loss_for_single(self, y_pred_single, y_true_single, y_true_others,
                                        param_index, param_name, T, epsilon_dot, loss_weights):
        direct_loss = self.calculate_direct_loss(y_true_single, y_pred_single)
        stress_loss = self.calculate_stress_loss_for_single(
            y_pred_single, y_true_single, y_true_others, param_index, T, epsilon_dot
        )
        range_loss = self.calculate_range_loss_for_single(y_pred_single, param_name)
        total_loss = (loss_weights['direct'] * direct_loss +
                      loss_weights['stress'] * stress_loss +
                      loss_weights['range'] * range_loss)
        return total_loss, direct_loss, stress_loss, range_loss

    def calculate_total_loss_full(self, y_true, y_pred, T, epsilon_dot, param_ranges, loss_weights):
        direct_loss = np.mean((y_true - y_pred) ** 2)
        stress_true = self.calculate_stress(y_true, T, epsilon_dot)
        stress_pred = self.calculate_stress(y_pred, T, epsilon_dot)
        stress_loss = np.mean((stress_true - stress_pred) ** 2)
        range_loss = 0.0
        for i, param_name in enumerate(['Q', 'α', 'n', 'LNA']):
            if param_name in param_ranges:
                min_val = param_ranges[param_name]['min']
                max_val = param_ranges[param_name]['max']
                below_min = np.maximum(min_val - y_pred[:, i], 0)
                above_max = np.maximum(y_pred[:, i] - max_val, 0)
                range_loss += np.mean(below_min ** 2 + above_max ** 2)
        total_loss = (loss_weights['direct'] * direct_loss +
                      loss_weights['stress'] * stress_loss +
                      loss_weights['range'] * range_loss)
        return total_loss, direct_loss, stress_loss, range_loss


# ===================== 4. 自定义XGBoost目标函数 =====================
class PhysicsConstrainedObjective:
    def __init__(self, param_index, param_name, y_true_others, T, epsilon_dot,
                 loss_weights, physics_loss_calculator, scaler_y, transform_info):
        self.param_index = param_index
        self.param_name = param_name
        self.y_true_others = y_true_others
        self.T = T
        self.epsilon_dot = epsilon_dot
        self.loss_weights = loss_weights
        self.physics_loss = physics_loss_calculator
        self.scaler_y = scaler_y
        self.transform_info = transform_info

    def inverse_transform_single(self, y_scaled):
        y_scaled = y_scaled.reshape(-1, 1)
        y_pred_scaled = self.scaler_y.inverse_transform(y_scaled).ravel()
        if self.param_name == 'Q':
            y_pred_transformed = np.expm1(y_pred_scaled)
            if 'Q_offset' in self.transform_info:
                y_pred = y_pred_transformed - self.transform_info['Q_offset']
            else:
                y_pred = y_pred_transformed
        elif self.param_name == 'α':
            y_pred_transformed = np.expm1(y_pred_scaled)
            if 'α_offset' in self.transform_info:
                y_pred = y_pred_transformed - self.transform_info['α_offset']
            else:
                y_pred = y_pred_transformed
        elif self.param_name == 'n':
            if 'n_boxcox' in self.transform_info:
                lambda_val = self.transform_info['n_lambda']
                if lambda_val == 0:
                    y_pred_transformed = np.exp(y_pred_scaled)
                else:
                    y_pred_transformed = (lambda_val * y_pred_scaled + 1) ** (1 / lambda_val)
            elif 'n_log' in self.transform_info:
                y_pred_transformed = np.expm1(y_pred_scaled)
            else:
                y_pred_transformed = y_pred_scaled
            if 'n_offset' in self.transform_info:
                y_pred = y_pred_transformed - self.transform_info['n_offset']
            else:
                y_pred = y_pred_transformed
        elif self.param_name == 'LNA':
            y_pred = y_pred_scaled
        else:
            y_pred = y_pred_scaled
        return y_pred

    def calculate_gradient_and_hessian(self, y_pred_scaled, y_true_scaled):
        n_samples = len(y_pred_scaled)
        y_pred_original = self.inverse_transform_single(y_pred_scaled)
        y_true_original = self.inverse_transform_single(y_true_scaled)
        epsilon = 1e-6
        grad_original = np.zeros(n_samples)
        hess_original = np.zeros(n_samples)
        for i in range(n_samples):
            y_current = y_pred_original[i]
            y_plus = y_current + epsilon
            y_pred_plus = y_pred_original.copy()
            y_pred_plus[i] = y_plus
            loss_current, _, _, _ = self.physics_loss.calculate_total_loss_for_single(
                y_pred_original, y_true_original, self.y_true_others,
                self.param_index, self.param_name, self.T, self.epsilon_dot, self.loss_weights
            )
            loss_plus, _, _, _ = self.physics_loss.calculate_total_loss_for_single(
                y_pred_plus, y_true_original, self.y_true_others,
                self.param_index, self.param_name, self.T, self.epsilon_dot, self.loss_weights
            )
            grad_original[i] = (loss_plus - loss_current) / epsilon
            y_minus = y_current - epsilon
            y_pred_minus = y_pred_original.copy()
            y_pred_minus[i] = y_minus
            loss_minus, _, _, _ = self.physics_loss.calculate_total_loss_for_single(
                y_pred_minus, y_true_original, self.y_true_others,
                self.param_index, self.param_name, self.T, self.epsilon_dot, self.loss_weights
            )
            hess_original[i] = (loss_plus - 2 * loss_current + loss_minus) / (epsilon ** 2)
        grad_scaled = grad_original.copy()
        hess_scaled = hess_original.copy()
        hess_scaled = np.maximum(hess_scaled, 1e-6)
        return grad_scaled, hess_scaled

    def get_objective_function(self):
        def objective(predt, dtrain):
            y_true_scaled = dtrain.get_label()
            y_pred_scaled = predt
            grad, hess = self.calculate_gradient_and_hessian(y_pred_scaled, y_true_scaled)
            return grad, hess
        return objective


# ===================== 5. 遗传算法优化器 =====================
class GeneticAlgorithmOptimizerUnified:
    def __init__(self, param_space, ga_config, cv_folds=10):
        self.rng = random.Random(RANDOM_SEED)
        self.param_space = param_space
        self.ga_config = ga_config
        self.cv_folds = cv_folds
        self.kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        self.physics_loss = UnifiedPhysicsLoss(R=R)

    def create_individual(self):
        individual = {}
        for param, values in self.param_space.items():
            if param == 'n_estimators':
                individual[param] = self.rng.choice(values)
            elif param == 'max_depth':
                individual[param] = self.rng.choice(values)
            elif param == 'learning_rate':
                log_min = np.log10(min(values))
                log_max = np.log10(max(values))
                log_val = self.rng.uniform(log_min, log_max)
                individual[param] = 10 ** log_val
            elif param == 'subsample':
                individual[param] = self.rng.uniform(min(values), max(values))
            elif param == 'colsample_bytree':
                individual[param] = self.rng.uniform(min(values), max(values))
            elif param == 'gamma':
                log_min = np.log10(min(values))
                log_max = np.log10(max(values))
                log_val = self.rng.uniform(log_min, log_max)
                individual[param] = 10 ** log_val
            elif param == 'min_child_weight':
                individual[param] = self.rng.choice(values)
            elif param == 'reg_alpha':
                log_min = np.log10(min(values))
                log_max = np.log10(max(values))
                log_val = self.rng.uniform(log_min, log_max)
                individual[param] = 10 ** log_val
            elif param == 'reg_lambda':
                log_min = np.log10(min(values))
                log_max = np.log10(max(values))
                log_val = self.rng.uniform(log_min, log_max)
                individual[param] = 10 ** log_val
            else:
                individual[param] = self.rng.choice(values)
        return individual

    def create_population(self):
        population = []
        for _ in range(self.ga_config['population_size']):
            population.append(self.create_individual())
        return population

    def evaluate_individual(self, individual, X, y_scaled, scaler_y, transform_info,
                            y_true_others, T_K, strain_rate, param_index, param_name):
        loss_weights = FIXED_LOSS_WEIGHTS.copy()
        xgb_params = {k: v for k, v in individual.items() if not k.startswith('loss_weight_')}
        xgb_params.update({
            'objective': 'reg:squarederror',
            'random_state': RANDOM_SEED,
            'n_jobs': 1,
            'verbosity': 0,
            'tree_method': 'hist',
            'booster': 'gbtree',
            'device': 'cpu',
            'grow_policy': 'lossguide',
            'enable_categorical': False,
            'importance_type': 'gain',
            'eval_metric': 'rmse'
        })
        cv_losses = []
        for train_idx, val_idx in self.kf.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train_scaled, y_val_scaled = y_scaled[train_idx], y_scaled[val_idx]
            y_true_others_train = y_true_others[train_idx]
            y_true_others_val = y_true_others[val_idx]
            T_train, T_val = T_K[train_idx], T_K[val_idx]
            strain_rate_train, strain_rate_val = strain_rate[train_idx], strain_rate[val_idx]
            model = xgb.XGBRegressor(**xgb_params)
            model.fit(X_train, y_train_scaled)
            y_val_scaled_pred = model.predict(X_val)
            y_val_pred_original = self.inverse_transform_single(y_val_scaled_pred, scaler_y, param_name, transform_info)
            y_val_true_original = self.inverse_transform_single(y_val_scaled, scaler_y, param_name, transform_info)
            total_loss, _, _, _ = self.physics_loss.calculate_total_loss_for_single(
                y_val_pred_original, y_val_true_original, y_true_others_val,
                param_index, param_name, T_val, strain_rate_val, loss_weights
            )
            cv_losses.append(total_loss)
        avg_loss = np.mean(cv_losses)
        fitness = 1.0 / (1.0 + avg_loss)
        return fitness, avg_loss

    def inverse_transform_single(self, y_scaled, scaler_y, target_name, transform_info):
        y_pred_scaled = y_scaled.reshape(-1, 1)
        y_pred_scaled = scaler_y.inverse_transform(y_pred_scaled).ravel()
        if target_name == 'Q':
            y_pred_transformed = np.expm1(y_pred_scaled)
            if 'Q_offset' in transform_info:
                y_pred = y_pred_transformed - transform_info['Q_offset']
            else:
                y_pred = y_pred_transformed
        elif target_name == 'α':
            y_pred_transformed = np.expm1(y_pred_scaled)
            if 'α_offset' in transform_info:
                y_pred = y_pred_transformed - transform_info['α_offset']
            else:
                y_pred = y_pred_transformed
        elif target_name == 'n':
            if 'n_boxcox' in transform_info:
                lambda_val = transform_info['n_lambda']
                if lambda_val == 0:
                    y_pred_transformed = np.exp(y_pred_scaled)
                else:
                    y_pred_transformed = (lambda_val * y_pred_scaled + 1) ** (1 / lambda_val)
            elif 'n_log' in transform_info:
                y_pred_transformed = np.expm1(y_pred_scaled)
            else:
                y_pred_transformed = y_pred_scaled
            if 'n_offset' in transform_info:
                y_pred = y_pred_transformed - transform_info['n_offset']
            else:
                y_pred = y_pred_transformed
        elif target_name == 'LNA':
            y_pred = y_pred_scaled
        else:
            y_pred = y_pred_scaled
        return y_pred

    def select_parents(self, population, fitness_scores):
        parents = []
        for _ in range(len(population) - self.ga_config['elite_size']):
            tournament = self.rng.sample(range(len(population)), self.ga_config['tournament_size'])
            tournament_fitness = [fitness_scores[i] for i in tournament]
            winner_idx = tournament[tournament_fitness.index(max(tournament_fitness))]
            parents.append(population[winner_idx])
        return parents

    def crossover(self, parent1, parent2):
        child = {}
        for param in parent1.keys():
            if self.rng.random() < self.ga_config['crossover_rate']:
                if self.rng.random() < 0.5:
                    child[param] = parent1[param]
                else:
                    child[param] = parent2[param]
            else:
                child[param] = parent1[param]
        return child

    def mutate(self, individual):
        mutated = individual.copy()
        for param in mutated.keys():
            if self.rng.random() < self.ga_config['mutation_rate']:
                if param == 'n_estimators':
                    mutated[param] = self.rng.choice(self.param_space[param])
                elif param == 'max_depth':
                    mutated[param] = self.rng.choice(self.param_space[param])
                elif param == 'learning_rate':
                    log_min = np.log10(min(self.param_space[param]))
                    log_max = np.log10(max(self.param_space[param]))
                    log_val = self.rng.uniform(log_min, log_max)
                    mutated[param] = 10 ** log_val
                elif param == 'subsample':
                    mutated[param] = self.rng.uniform(min(self.param_space[param]), max(self.param_space[param]))
                elif param == 'colsample_bytree':
                    mutated[param] = self.rng.uniform(min(self.param_space[param]), max(self.param_space[param]))
                elif param == 'gamma':
                    log_min = np.log10(min(self.param_space[param]))
                    log_max = np.log10(max(self.param_space[param]))
                    log_val = self.rng.uniform(log_min, log_max)
                    mutated[param] = 10 ** log_val
                elif param == 'min_child_weight':
                    mutated[param] = self.rng.choice(self.param_space[param])
                elif param == 'reg_alpha':
                    log_min = np.log10(min(self.param_space[param]))
                    log_max = np.log10(max(self.param_space[param]))
                    log_val = self.rng.uniform(log_min, log_max)
                    mutated[param] = 10 ** log_val
                elif param == 'reg_lambda':
                    log_min = np.log10(min(self.param_space[param]))
                    log_max = np.log10(max(self.param_space[param]))
                    log_val = self.rng.uniform(log_min, log_max)
                    mutated[param] = 10 ** log_val
        return mutated

    def optimize(self, X, y_scaled, scaler_y, transform_info, y_true_others,
                 T_K, strain_rate, param_index, param_name):
        print(f"\n开始遗传算法优化 {param_name} 参数...")
        self.rng.seed(RANDOM_SEED + param_index)
        population = self.create_population()
        best_fitness_history = []
        avg_fitness_history = []
        best_loss_history = []
        for generation in range(self.ga_config['generations']):
            fitness_scores = []
            loss_scores = []
            for i, individual in enumerate(population):
                fitness, loss = self.evaluate_individual(
                    individual, X, y_scaled, scaler_y, transform_info,
                    y_true_others, T_K, strain_rate, param_index, param_name
                )
                fitness_scores.append(fitness)
                loss_scores.append(loss)
            best_fitness = max(fitness_scores)
            avg_fitness = np.mean(fitness_scores)
            best_loss = loss_scores[fitness_scores.index(best_fitness)]
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(avg_fitness)
            best_loss_history.append(best_loss)
            print(f"代 {generation + 1}/{self.ga_config['generations']} ({param_name}): "
                  f"最佳适应度={best_fitness:.4f}, 最佳损失={best_loss:.6f}, 平均适应度={avg_fitness:.4f}")
            elite_indices = np.argsort(fitness_scores)[-self.ga_config['elite_size']:]
            elites = [population[i] for i in elite_indices]
            parents = self.select_parents(population, fitness_scores)
            new_population = elites.copy()
            while len(new_population) < self.ga_config['population_size']:
                parent1, parent2 = self.rng.sample(parents, 2)
                child = self.crossover(parent1, parent2)
                child = self.mutate(child)
                new_population.append(child)
            population = new_population
        final_fitness_scores = []
        final_loss_scores = []
        for individual in population:
            fitness, loss = self.evaluate_individual(
                individual, X, y_scaled, scaler_y, transform_info,
                y_true_others, T_K, strain_rate, param_index, param_name
            )
            final_fitness_scores.append(fitness)
            final_loss_scores.append(loss)
        best_idx = np.argmax(final_fitness_scores)
        best_individual = population[best_idx]
        best_fitness = final_fitness_scores[best_idx]
        best_loss = final_loss_scores[best_idx]
        print(f"{param_name} 参数优化完成，最佳适应度: {best_fitness:.4f}, 最佳损失: {best_loss:.6f}")
        optimal_loss_weights = FIXED_LOSS_WEIGHTS.copy()
        print(f"{param_name} 参数固定损失函数权重: 直接={optimal_loss_weights['direct']:.3f}, "
              f"应力={optimal_loss_weights['stress']:.3f}, 范围={optimal_loss_weights['range']:.3f}")
        self.plot_fitness_curve(best_fitness_history, avg_fitness_history, best_loss_history, param_name)
        return best_individual, best_fitness, optimal_loss_weights

    def plot_fitness_curve(self, best_fitness_history, avg_fitness_history, best_loss_history, target_name):
        return


# ===================== 6. 模型训练 =====================
param_space_xgb = {
    'n_estimators': [300, 400, 500],
    'max_depth': [4, 5, 6],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.7, 1.0],
    'colsample_bytree': [0.7, 1.0],
    'gamma': [0.001, 0.1],
    'min_child_weight': [1, 5],
    'reg_alpha': [0.001, 0.1],
    'reg_lambda': [0.5, 1.0],
}

print("\n===== 使用统一损失函数的模型训练 =====")
print(f"使用保存的参数: {USE_SAVED_PARAMS}")

saved_params_exist = os.path.exists(SAVED_PARAMS_FILE)
if USE_SAVED_PARAMS and not saved_params_exist:
    raise FileNotFoundError(
        f'参数文件不存在：{SAVED_PARAMS_FILE}。为避免意外切换到遗传算法搜索，已停止。'
        '如需重新搜索，请明确设置 USE_SAVED_PARAMS = False。'
    )

best_models = {}
best_params_dict = {}
best_loss_weights_dict = {}

if USE_SAVED_PARAMS and saved_params_exist:
    print(f"从文件 {SAVED_PARAMS_FILE} 读取最优参数...")
    with open(SAVED_PARAMS_FILE, 'r') as f:
        saved_params = json.load(f)
    missing_targets = [name for name in target_columns if name not in saved_params]
    if missing_targets:
        raise ValueError(f'参数文件缺少模型配置：{missing_targets}，已停止，未切换到遗传算法。')
    for i, target_name in enumerate(target_columns):
        print(f"\n训练 {target_name} 模型...")
        if target_name in saved_params:
            params = saved_params[target_name].copy()
            xgb_params = {k: v for k, v in params.items() if not k.startswith('loss_weight_')}
            xgb_params.update({
                'objective': 'reg:squarederror',
                'random_state': RANDOM_SEED,
                'n_jobs': 1,
                'verbosity': 0,
                'tree_method': 'hist',
            'booster': 'gbtree',
            'device': 'cpu',
                'grow_policy': 'lossguide',
                'enable_categorical': False,
                'importance_type': 'gain',
                'eval_metric': 'rmse'
            })
            model = xgb.XGBRegressor(**xgb_params)
            model.fit(X_dev, y_dev_scaled[:, i])
            best_models[target_name] = model
            best_params_dict[target_name] = xgb_params
            best_loss_weights_dict[target_name] = FIXED_LOSS_WEIGHTS.copy()
            print(f"{target_name} 模型使用保存的参数训练完成")
        else:
            print(f"警告: {target_name} 的参数未在保存文件中找到")
            USE_SAVED_PARAMS = False
            break

if not USE_SAVED_PARAMS or not saved_params_exist or len(best_models) < 4:
    print("进行遗传算法优化（使用统一损失函数）...")
    for i, target_name in enumerate(target_columns):
        print(f"\n优化 {target_name} 参数...")
        other_indices = [j for j in range(4) if j != i]
        y_true_others = y_dev[:, other_indices]
        ga_optimizer = GeneticAlgorithmOptimizerUnified(
            param_space=param_space_xgb,
            ga_config=GA_CONFIG,
            cv_folds=10
        )
        best_params_individual, best_fitness, optimal_loss_weights = ga_optimizer.optimize(
            X_dev, y_dev_scaled[:, i], scalers_y[target_name], y_transform_info,
            y_true_others, T_K_dev, strain_rate_dev, i, target_name
        )
        xgb_params = {k: v for k, v in best_params_individual.items() if not k.startswith('loss_weight_')}
        xgb_params.update({
            'objective': 'reg:squarederror',
            'random_state': RANDOM_SEED,
            'n_jobs': 1,
            'verbosity': 0,
            'tree_method': 'hist',
            'booster': 'gbtree',
            'device': 'cpu',
            'grow_policy': 'lossguide',
            'enable_categorical': False,
            'importance_type': 'gain',
            'eval_metric': 'rmse'
        })
        model = xgb.XGBRegressor(**xgb_params)
        model.fit(X_dev, y_dev_scaled[:, i])
        best_models[target_name] = model
        best_params_dict[target_name] = xgb_params
        best_loss_weights_dict[target_name] = optimal_loss_weights
        print(f"{target_name} 参数最优CV适应度: {best_fitness:.4f}")

    print(f"\n保存最优参数到 {SAVED_PARAMS_FILE}...")
    params_to_save = {}
    loss_weights_to_save = {}
    for target_name in target_columns:
        params_copy = best_params_dict[target_name].copy()
        for key, value in best_loss_weights_dict[target_name].items():
            params_copy[f'loss_weight_{key}'] = value
        params_to_save[target_name] = params_copy
        loss_weights_to_save[target_name] = best_loss_weights_dict[target_name]
    params_to_save['loss_weights'] = loss_weights_to_save
    with open(SAVED_PARAMS_FILE, 'w') as f:
        json.dump(params_to_save, f, indent=4)
    print(f"最优参数已保存到 {SAVED_PARAMS_FILE}")


# ===================== 7. 预测与评估 =====================
def inverse_transform_y_single(y_scaled, scaler_y, target_name, transform_info):
    y_pred_scaled = y_scaled.reshape(-1, 1)
    y_pred_scaled = scaler_y.inverse_transform(y_pred_scaled).ravel()
    if target_name == 'Q':
        y_pred_transformed = np.expm1(y_pred_scaled)
        if 'Q_offset' in transform_info:
            y_pred = y_pred_transformed - transform_info['Q_offset']
        else:
            y_pred = y_pred_transformed
    elif target_name == 'α':
        y_pred_transformed = np.expm1(y_pred_scaled)
        if 'α_offset' in transform_info:
            y_pred = y_pred_transformed - transform_info['α_offset']
        else:
            y_pred = y_pred_transformed
    elif target_name == 'n':
        if 'n_boxcox' in transform_info:
            lambda_val = transform_info['n_lambda']
            if lambda_val == 0:
                y_pred_transformed = np.exp(y_pred_scaled)
            else:
                y_pred_transformed = (lambda_val * y_pred_scaled + 1) ** (1 / lambda_val)
        elif 'n_log' in transform_info:
            y_pred_transformed = np.expm1(y_pred_scaled)
        else:
            y_pred_transformed = y_pred_scaled
        if 'n_offset' in transform_info:
            y_pred = y_pred_transformed - transform_info['n_offset']
        else:
            y_pred = y_pred_transformed
    elif target_name == 'LNA':
        y_pred = y_pred_scaled
    return y_pred

def apply_physical_constraints_single(predictions, param_name):
    predictions_constrained = predictions.copy()
    if param_name not in PARAM_RANGES:
        return predictions_constrained
    min_val = PARAM_RANGES[param_name]['min']
    max_val = PARAM_RANGES[param_name]['max']
    predictions_constrained = np.maximum(predictions_constrained, 1e-6)
    predictions_constrained = np.clip(predictions_constrained, min_val, max_val)
    return predictions_constrained

print("\n===== 测试集评估 =====")
y_test_pred = np.zeros_like(y_test)
y_test_scaled_pred = np.zeros_like(y_test)
test_metrics = []
y_test_predictions = {}

for i, target_name in enumerate(target_columns):
    model = best_models[target_name]
    scaler_y = scalers_y[target_name]
    y_test_scaled_pred_i = model.predict(X_test)
    y_test_scaled_pred[:, i] = y_test_scaled_pred_i
    y_test_pred_i = inverse_transform_y_single(y_test_scaled_pred_i, scaler_y, target_name, y_transform_info)
    y_test_pred_i = apply_physical_constraints_single(y_test_pred_i, target_name)
    y_test_pred[:, i] = y_test_pred_i
    y_test_predictions[target_name] = y_test_pred_i
    r2 = round(r2_score(y_test[:, i], y_test_pred[:, i]), 4)
    rmse = round(np.sqrt(mean_squared_error(y_test[:, i], y_test_pred[:, i])), 4)
    mre = round(np.mean(np.abs(y_test[:, i] - y_test_pred[:, i]) / np.abs(y_test[:, i])) * 100.0, 4)
    violations = 0
    violation_rate = 0
    if target_name in PARAM_RANGES:
        min_val = PARAM_RANGES[target_name]['min']
        max_val = PARAM_RANGES[target_name]['max']
        violations = np.sum((y_test_pred[:, i] < min_val) | (y_test_pred[:, i] > max_val))
        violation_rate = violations / len(y_test_pred[:, i]) * 100
    test_metrics.append({
        '参数名称': target_name,
        '测试集R²': r2,
        '测试集RMSE': rmse,
        '测试集MRE(%)': mre,
        '约束违反数': int(violations),
        '约束违反率(%)': round(violation_rate, 2) if target_name in PARAM_RANGES else 0
    })
    print(f"{target_name} -> R²: {r2}, RMSE: {rmse}, MRE: {mre:.4f}%")

print("\n===== 计算测试集统一物理损失函数值 =====")
physics_loss_calculator = UnifiedPhysicsLoss(R=R)
test_total_loss, test_direct_loss, test_stress_loss, test_range_loss = physics_loss_calculator.calculate_total_loss_full(
    y_test, y_test_pred, T_K_test, strain_rate_test, PARAM_RANGES, FIXED_LOSS_WEIGHTS
)
print(f"测试集统一物理损失函数值:")
print(f"  总损失: {test_total_loss:.6f}")
print(f"  直接预测损失: {test_direct_loss:.6f}")
print(f"  应力重构损失: {test_stress_loss:.6f}")
print(f"  范围约束损失: {test_range_loss:.6f}")

print("\n===== 测试集各参数统一损失函数值 =====")
for i, target_name in enumerate(target_columns):
    other_indices = [j for j in range(4) if j != i]
    y_true_others_test = y_test[:, other_indices]
    total_loss_i, direct_loss_i, stress_loss_i, range_loss_i = physics_loss_calculator.calculate_total_loss_for_single(
        y_test_pred[:, i], y_test[:, i], y_true_others_test,
        i, target_name, T_K_test, strain_rate_test, best_loss_weights_dict[target_name]
    )
    print(f"{target_name}:")
    print(f"  总损失: {total_loss_i:.6f}")
    print(f"  直接损失: {direct_loss_i:.6f}")
    print(f"  应力损失: {stress_loss_i:.6f}")
    print(f"  范围损失: {range_loss_i:.6f}")

# ===================== 8. 获取验证集预测（交叉验证） =====================
print("\n===== 获取验证集预测（10折交叉验证） =====")
val_predictions = {}
val_true_values = {}
val_metrics = {}
val_pred_all = np.zeros_like(y_dev)
val_true_all = np.zeros_like(y_dev)

for i, target_name in enumerate(target_columns):
    print(f"  处理 {target_name} 参数...")
    y_val_pred_i = np.zeros(len(y_dev))
    fold_idx = 0
    for train_idx, val_idx in KFold(n_splits=10, shuffle=True, random_state=42).split(X_dev):
        fold_idx += 1
        print(f"    第 {fold_idx}/10 折...")
        X_train_fold = X_dev[train_idx]
        y_train_fold_scaled = y_dev_scaled[train_idx, i]
        X_val_fold = X_dev[val_idx]
        y_val_fold_scaled = y_dev_scaled[val_idx, i]
        model = xgb.XGBRegressor(**best_params_dict[target_name])
        model.fit(X_train_fold, y_train_fold_scaled)
        y_val_scaled_pred = model.predict(X_val_fold)
        y_val_pred = inverse_transform_y_single(y_val_scaled_pred, scalers_y[target_name], target_name, y_transform_info)
        y_val_pred = apply_physical_constraints_single(y_val_pred, target_name)
        y_val_true = inverse_transform_y_single(y_val_fold_scaled, scalers_y[target_name], target_name, y_transform_info)
        y_val_pred_i[val_idx] = y_val_pred
        val_true_all[val_idx, i] = y_val_true
    val_pred_all[:, i] = y_val_pred_i
    val_predictions[target_name] = y_val_pred_i
    val_true_values[target_name] = val_true_all[:, i]
    val_r2 = r2_score(val_true_all[:, i], y_val_pred_i)
    val_rmse = np.sqrt(mean_squared_error(val_true_all[:, i], y_val_pred_i))
    val_mre = np.mean(np.abs(val_true_all[:, i] - y_val_pred_i) / np.abs(val_true_all[:, i])) * 100.0
    val_metrics[target_name] = {
        'R²': val_r2,
        'RMSE': val_rmse,
        'MRE(%)': val_mre
    }
    print(f"  {target_name} 验证集R²: {val_r2:.4f}")

# ===================== 9. 散点图 =====================
print("\n===== 绘制预测散点图（验证集和测试集） =====")
fig_size = (8, 8)

for i, target_name in enumerate(target_columns):
    y_val_true = val_true_values[target_name]
    y_val_pred = val_predictions[target_name]
    y_test_true = y_test[:, i]
    y_test_pred = y_test_predictions[target_name]

    val_r2 = val_metrics[target_name]['R²']
    test_r2 = test_metrics[i]['测试集R²']
    test_rmse = test_metrics[i]['测试集RMSE']
    test_mre = test_metrics[i]['测试集MRE(%)']

    plt.figure(figsize=fig_size)

    all_true = np.concatenate([y_val_true, y_test_true])
    all_pred = np.concatenate([y_val_pred, y_test_pred])
    min_val = min(all_true.min(), all_pred.min())
    max_val = max(all_true.max(), all_pred.max())
    range_val = max_val - min_val
    padding = 0.05 * range_val
    min_plot = min_val - padding
    max_plot = max_val + padding

    plt.scatter(y_val_true, y_val_pred, alpha=0.6, color='#1F77B4', s=40, edgecolors='black', linewidth=0.5,
                label='Cross-Validation')
    plt.scatter(y_test_true, y_test_pred, alpha=0.6, color='#FF6B6B', s=40, edgecolors='black', linewidth=0.5,
                label='Test Set')
    plt.plot([min_plot, max_plot], [min_plot, max_plot], 'k--', lw=2, alpha=0.7, label='Ideal Line')

    slope, intercept = np.polyfit(y_test_true, y_test_pred, 1)
    fit_x = np.linspace(min(y_test_true), max(y_test_true), 100)
    fit_y = slope * fit_x + intercept
    plt.plot(fit_x, fit_y, color='#FF6B6B', linestyle='--', linewidth=2, alpha=0.9,
             label=f'Test Fitted: y={slope:.2f}x+{intercept:.1f}')

    plt.xlim(min_plot, max_plot)
    plt.ylim(min_plot, max_plot)

    if target_name == 'Q':
        plt.title('Q Predicted vs Experimental Values', fontsize=24, weight='bold', pad=20)
        plt.xlabel('Experimental kJ/mol', fontsize=22, weight='bold')
        plt.ylabel('Predicted kJ/mol', fontsize=22, weight='bold')
        unit = 'kJ/mol'
        filename = 'Q_Predicted_vs_Experimental_Val_Test_XGB_Unified.png'
    elif target_name == 'α':
        plt.title('α Predicted vs Experimental Values', fontsize=24, weight='bold', pad=20)
        plt.xlabel('Experimental MPa$^{-1}$', fontsize=22, weight='bold')
        plt.ylabel('Predicted MPa$^{-1}$', fontsize=22, weight='bold')
        unit = 'MPa$^{-1}$'
        filename = 'alpha_Predicted_vs_Experimental_Val_Test_XGB_Unified.png'
    elif target_name == 'n':
        plt.title('n Predicted vs Experimental Values', fontsize=24, weight='bold', pad=20)
        plt.xlabel('Experimental', fontsize=22, weight='bold')
        plt.ylabel('Predicted', fontsize=22, weight='bold')
        unit = ''
        filename = 'n_Predicted_vs_Experimental_Val_Test_XGB_Unified.png'
    else:
        plt.title('LNA Predicted vs Experimental Values', fontsize=24, weight='bold', pad=20)
        plt.xlabel('Experimental', fontsize=22, weight='bold')
        plt.ylabel('Predicted', fontsize=22, weight='bold')
        unit = ''
        filename = 'LNA_Predicted_vs_Experimental_Val_Test_XGB_Unified.png'

    plt.legend(fontsize=16, loc='lower right', framealpha=0.9)

    # RMSE保留参数单位；MRE为百分数，不附加参数单位。
    text_str = (f'Cross-Validation $R^2$ = {val_r2:.4f}\n'
                f'Test $R^2$ = {test_r2:.4f}\n'
                f'Test RMSE = {test_rmse:.4f} {unit}\n'
                f'Test MRE = {test_mre:.2f}%')
    plt.text(0.05, 0.95, text_str,
             transform=plt.gca().transAxes,
             bbox=dict(facecolor='white', edgecolor='black', pad=2.0, boxstyle='square,pad=0.3'),
             fontsize=14, weight='bold', ha='left', va='top')

    for spine in plt.gca().spines.values():
        spine.set_linewidth(1.5)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存 {target_name} 验证集和测试集预测散点图")


# ===================== 误差分布分析 =====================
print("\n===== 进行误差分布分析 =====")
for i, target_name in enumerate(target_columns):
    print(f"分析 {target_name} 的误差分布...")
    y_true = y_test[:, i]
    y_pred = y_test_predictions[target_name]
    abs_errors = np.abs(y_true - y_pred)
    rel_errors = np.abs((y_true - y_pred) / (y_true + 1e-10)) * 100

    mean_abs = np.mean(abs_errors)
    median_abs = np.median(abs_errors)
    std_abs = np.std(abs_errors)
    mean_rel = np.mean(rel_errors)
    median_rel = np.median(rel_errors)
    std_rel = np.std(rel_errors)

    for metric in test_metrics:
        if metric['参数名称'] == target_name:
            metric['绝对误差均值'] = round(mean_abs, 4)
            metric['绝对误差中位数'] = round(median_abs, 4)
            metric['绝对误差标准差'] = round(std_abs, 4)
            metric['相对误差均值(%)'] = round(mean_rel, 2)
            metric['相对误差中位数(%)'] = round(median_rel, 2)
            metric['相对误差标准差(%)'] = round(std_rel, 2)
            break


# ===================== 10. SHAP分析 =====================
DO_SHAP_ANALYSIS = True
SHAP_SAMPLE_SIZE = 200
SHAP_BACKGROUND_SIZE = 100

if DO_SHAP_ANALYSIS:
    print("\n===== 进行SHAP特征重要性分析 =====")
    print("开始SHAP分析...")

    all_shap_values = {}

    for target_idx, target_name in enumerate(target_columns):
        print(f"\n分析 {target_name} 的SHAP值...")

        model = best_models[target_name]
        shap_sample_rng = np.random.RandomState(RANDOM_SEED + 1000 + target_idx)
        shap_background_rng = np.random.RandomState(RANDOM_SEED + 2000 + target_idx)

        if len(X_test) > SHAP_SAMPLE_SIZE:
            sample_indices = shap_sample_rng.choice(len(X_test), SHAP_SAMPLE_SIZE, replace=False)
            X_shap = X_test[sample_indices]
            X_shap_original = scaler_X.inverse_transform(X_shap)
        else:
            X_shap = X_test
            X_shap_original = scaler_X.inverse_transform(X_shap)

        if len(X_dev) > SHAP_BACKGROUND_SIZE:
            background_indices = shap_background_rng.choice(len(X_dev), SHAP_BACKGROUND_SIZE, replace=False)
            background_data = X_dev[background_indices]
        else:
            background_data = X_dev

        print(f"  创建SHAP TreeExplainer...")
        explainer = shap.TreeExplainer(model)

        print(f"  计算SHAP值...")
        shap_values = explainer.shap_values(X_shap)

        if isinstance(shap_values, list):
            shap_values = np.array(shap_values)

        all_shap_values[target_name] = {
            'shap_values': shap_values,
            'X_shap': X_shap,
            'X_shap_original': X_shap_original,
            'feature_names': feature_columns_selected
        }

        print(f"  SHAP值计算完成，形状: {shap_values.shape}")

        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        mean_abs_shap_normalized = 100 * mean_abs_shap / mean_abs_shap.sum()
        sorted_idx = np.argsort(mean_abs_shap_normalized)[::-1]
        print(f"  绘制 {target_name} 的SHAP蜂群+条形叠加图...")

        mean_abs_shap_std = np.abs(shap_values).mean(axis=0)
        sorted_idx_comb = np.argsort(mean_abs_shap_std)[::-1]
        top_n_comb = min(15, len(feature_columns_selected))
        top_idx_comb = sorted_idx_comb[:top_n_comb]

        top_features_comb = [feature_columns_selected[i] for i in top_idx_comb]
        top_mean_abs_comb = mean_abs_shap_std[top_idx_comb]

        fig_width = 16 * 2 / 3
        fig_height = 10

        plt.figure(figsize=(fig_width, fig_height))
        shap_plot_np_state = np.random.get_state()
        shap_plot_py_state = random.getstate()
        np.random.seed(RANDOM_SEED + 3000 + target_idx)
        random.seed(RANDOM_SEED + 3000 + target_idx)
        shap.summary_plot(
            shap_values, X_shap_original,
            feature_names=feature_columns_selected,
            max_display=15,
            show=False,
            plot_size=(fig_width, fig_height)
        )

        fig_comb = plt.gcf()
        ax_bee = None
        for ax in fig_comb.axes:
            xl = (ax.get_xlabel() or '').upper()
            if 'SHAP' in xl or 'IMPACT' in xl:
                ax_bee = ax
                break
        if ax_bee is None:
            ax_bee = fig_comb.axes[0]

        y_tick_positions = list(ax_bee.get_yticks())
        y_tick_labels = [t.get_text() for t in ax_bee.get_yticklabels()]
        feature_to_y = dict(zip(y_tick_labels, y_tick_positions))

        ax_top = ax_bee.twiny()
        ax_top.set_zorder(0)
        ax_bee.set_zorder(1)
        ax_bee.patch.set_visible(False)

        max_mean_val = float(top_mean_abs_comb.max())
        ax_top.set_xlim(0, max_mean_val * 1.15)

        if max_mean_val <= 0.15:
            tick_step = 0.025
        elif max_mean_val <= 0.3:
            tick_step = 0.05
        elif max_mean_val <= 0.6:
            tick_step = 0.1
        elif max_mean_val <= 1.2:
            tick_step = 0.2
        else:
            tick_step = 0.5
        ax_top.xaxis.set_major_locator(MultipleLocator(tick_step))
        ax_top.xaxis.set_ticks_position('top')
        ax_top.xaxis.set_label_position('top')

        bar_color = '#B9A7DA'
        edge_color = '#7B5EA7'
        for feat, mean_val in zip(top_features_comb, top_mean_abs_comb):
            if feat in feature_to_y:
                ax_top.barh(feature_to_y[feat], float(mean_val),
                            height=0.72, color=bar_color, alpha=0.75,
                            edgecolor=edge_color, linewidth=1.0, zorder=1)

        for coll in ax_bee.collections:
            coll.set_zorder(3)

        ax_bee.spines['top'].set_visible(False)
        ax_bee.spines['right'].set_visible(False)
        ax_bee.spines['left'].set_visible(True)
        ax_bee.spines['bottom'].set_visible(True)
        ax_bee.spines['left'].set_linewidth(2.0)
        ax_bee.spines['bottom'].set_linewidth(2.0)

        for sp in ['top', 'bottom', 'left', 'right']:
            ax_top.spines[sp].set_visible(False)

        ax_top.set_xlabel('Mean(|SHAP value|)', fontsize=23, weight='bold', labelpad=16)
        for lbl in ax_top.get_xticklabels():
            lbl.set_fontsize(16)
            lbl.set_fontweight('bold')
        ax_top.tick_params(axis='x', width=2.0, length=7, labelsize=16)

        ax_bee.set_xlabel(f'SHAP value (impact on {target_name} output)', fontsize=23, weight='bold', labelpad=14)
        for lbl in ax_bee.get_xticklabels():
            lbl.set_fontsize(16)
            lbl.set_fontweight('bold')
        ax_bee.tick_params(axis='x', width=2.0, length=7, labelsize=16)

        for lbl in ax_bee.get_yticklabels():
            lbl.set_fontsize(19)
            lbl.set_fontweight('bold')
        ax_bee.tick_params(axis='y', width=2.0, length=7, labelsize=19)

        cbar_axes = [a for a in fig_comb.axes if a is not ax_bee and a is not ax_top]
        for cax in cbar_axes:
            for lbl in cax.get_yticklabels():
                lbl.set_fontsize(17)
                lbl.set_fontweight('bold')
            for lbl in cax.get_xticklabels():
                lbl.set_fontsize(17)
                lbl.set_fontweight('bold')
            cax.tick_params(axis='y', width=2.0, length=7, labelsize=17)
            try:
                if cax.get_ylabel():
                    cax.set_ylabel(cax.get_ylabel(), fontsize=25, weight='bold')
            except Exception:
                pass
            try:
                if cax.yaxis.get_label():
                    cax.yaxis.label.set_fontsize(25)
                    cax.yaxis.label.set_fontweight('bold')
            except Exception:
                pass

        for t in fig_comb.findobj(Text):
            try:
                s = t.get_fontsize()
                if s is None or s <= 0:
                    continue
                if s < 20:
                    t.set_fontsize(s + 3)
                t.set_fontweight('bold')
            except Exception:
                pass

        fig_comb.savefig(
            os.path.join(output_dir, f'SHAP_Combined_{target_name}_XGB_Unified.png'),
            dpi=300, bbox_inches='tight'
        )
        plt.close(fig_comb)
        np.random.set_state(shap_plot_np_state)
        random.setstate(shap_plot_py_state)
        print(f"  已保存 {target_name} 的SHAP蜂群+条形叠加图")

    print("\n所有SHAP分析完成！")


# ===================== 11. 保存模型 =====================
print("\n===== 保存训练好的模型 =====")
current_dir = os.path.dirname(os.path.abspath(__file__))

for target_name in target_columns:
    model = best_models[target_name]
    if target_name == 'Q':
        filename = 'xgb_model_Q_unified.pkl'
    elif target_name == 'α':
        filename = 'xgb_model_α_unified.pkl'
    elif target_name == 'n':
        filename = 'xgb_model_n_unified.pkl'
    elif target_name == 'LNA':
        filename = 'xgb_model_Ln(A)_unified.pkl'
    else:
        filename = f'xgb_model_{target_name}_unified.pkl'
    file_path = os.path.join(current_dir, filename)
    with open(file_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"已保存 {target_name} 模型到: {file_path}")

scaler_X_path = os.path.join(current_dir, 'scaler_X_unified.pkl')
with open(scaler_X_path, 'wb') as f:
    pickle.dump(scaler_X, f)
print(f"已保存特征标准化器到: {scaler_X_path}")

for target_name in target_columns:
    scaler = scalers_y[target_name]
    if target_name == 'Q':
        scaler_filename = 'scaler_y_Q_unified.pkl'
    elif target_name == 'α':
        scaler_filename = 'scaler_y_α_unified.pkl'
    elif target_name == 'n':
        scaler_filename = 'scaler_y_n_unified.pkl'
    elif target_name == 'LNA':
        scaler_filename = 'scaler_y_Ln(A)_unified.pkl'
    else:
        scaler_filename = f'scaler_y_{target_name}_unified.pkl'
    scaler_path = os.path.join(current_dir, scaler_filename)
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"已保存 {target_name} 目标参数标准化器到: {scaler_path}")

feature_columns_path = os.path.join(current_dir, 'feature_columns_unified.pkl')
with open(feature_columns_path, 'wb') as f:
    pickle.dump(feature_columns_selected, f)
print(f"已保存特征名称到: {feature_columns_path}")

transform_info_path = os.path.join(current_dir, 'transform_info_unified.pkl')
with open(transform_info_path, 'wb') as f:
    pickle.dump(y_transform_info, f)
print(f"已保存变换信息到: {transform_info_path}")

loss_weights_path = os.path.join(current_dir, 'loss_weights_unified.pkl')
loss_weights_to_save = {}
for target_name in target_columns:
    loss_weights_to_save[target_name] = best_loss_weights_dict.get(target_name, FIXED_LOSS_WEIGHTS.copy())
with open(loss_weights_path, 'wb') as f:
    pickle.dump(loss_weights_to_save, f)
print(f"已保存损失函数权重到: {loss_weights_path}")

print("\n所有模型和相关预处理器已保存完成！")


# ===================== 12. 结果输出 =====================
print("\n===== 测试集指标汇总 =====")
test_metrics_df = pd.DataFrame(test_metrics)
print(test_metrics_df.to_string(index=False))

print("\n===== 验证集指标汇总 =====")
val_metrics_list = []
for target_name in target_columns:
    val_metrics_list.append({
        '参数名称': target_name,
        '验证集R²': round(val_metrics[target_name]['R²'], 4),
        '验证集RMSE': round(val_metrics[target_name]['RMSE'], 4),
        '验证集MRE(%)': round(val_metrics[target_name]['MRE(%)'], 4)
    })
val_metrics_df = pd.DataFrame(val_metrics_list)
print(val_metrics_df.to_string(index=False))

print(f"\n所有图像已保存至：{output_dir}")
print(f"所有模型已保存至：{current_dir}")
print(f"\n使用参数模式：{'使用保存的参数' if USE_SAVED_PARAMS else '遗传算法优化模式'}")
print(f"参数配置文件：{SAVED_PARAMS_FILE} {'(已存在)' if os.path.exists(SAVED_PARAMS_FILE) else '(不存在)'}")

print("\n===== 物理约束信息 =====")
print(f"参数范围约束：")
for param, ranges in PARAM_RANGES.items():
    print(f"  {param}: {ranges['min']} - {ranges['max']}")
print(f"Arrhenius关系参考: R = {R} J/(mol·K)")

print("\n===== 损失函数权重信息 =====")
for target_name in target_columns:
    weights = best_loss_weights_dict.get(target_name, FIXED_LOSS_WEIGHTS.copy())
    print(f"{target_name}: 直接={weights['direct']:.3f}, 应力={weights['stress']:.3f}, 范围={weights['range']:.3f}")
