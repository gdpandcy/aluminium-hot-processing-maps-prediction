import tkinter as tk
from tkinter import filedialog
import csv
import math
import numpy as np
from collections import defaultdict
import re
from pathlib import Path

# 按“合金文件夹/温度-应变速率/elout”命名，例如 1#/350-0.01/elout。
# 温度用 °C，应变速率用 s⁻¹，工况名称中间使用半角连字符，不加单位。
# 合金编号须与脚本同目录下的 Simulation_conditions.xlsx 一致。
# 也可用 Al-5.05Zn-1.74Mg-0.90Cu 等名称，数字在元素符号前，含量为 wt%。
# 同一合金的每个工况只放一个 elout。可选择总目录或单个合金目录。
# Example_model.k 的初始高度为 15 mm，间隙合计 1.5 mm，压头初速为 7500 mm/s。
# 接触后按 500 s⁻¹ 压缩。若模型的压头运动曲线不同，请相应修改下列参数。
SIMULATION_RATE = 500.0
CONTACT_TIME = 0.0002


def select_folder():
    root = tk.Tk()
    root.withdraw()
    try:
        return filedialog.askdirectory(parent=root, title="选择包含 elout 的总目录或合金目录")
    finally:
        root.destroy()


def calculate_true_strain(time):
    return SIMULATION_RATE * (time - CONTACT_TIME)


def parse_element_composition(folder_name):
    elements_order = ["Zn", "Mg", "Cu", "Fe", "Si", "Zr", "Cr", "Ti", "V", "Mn", "Ni", "Sc", "Na", "Ca", "Li", "Ag",
                      "Er"]

    composition = {element: 0.0 for element in elements_order}

    if re.search(r'\d[A-Z]', folder_name):
        pattern = r'(\d+(?:\.\d+)?)([A-Z][a-z]?)'
    else:
        pattern = r'([A-Z][a-z]?)(\d+\.?\d*)'
    matches = re.findall(pattern, folder_name)

    for first, second in matches:
        element, value = (second, first) if first[0].isdigit() else (first, second)
        if element in composition:
            composition[element] = float(value)

    return composition


def process_elout_file(elout_path):
    delimiter = "e l e m e n t   s t r e s s   c a l c u l a t i o n s   f o r   t i m e  s t e p"
    results = []
    epsilon = None
    axial_stresses = []
    column = None
    with open(elout_path, 'r', encoding='utf-8', errors='ignore') as file:
        for line in file:
            if delimiter in line:
                if axial_stresses:
                    results.append((epsilon, abs(sum(axial_stresses) / len(axial_stresses))))
                axial_stresses = []
                column = None
                match = re.search(r'at time\s+([+\-0-9.Ee]+)', line)
                epsilon = calculate_true_strain(float(match.group(1))) if match else None
                continue
            if epsilon is None or epsilon <= 0:
                continue
            if 'sig-zz' in line:
                column = line.split().index('sig-zz') - 1
            elif column is not None and line.strip():
                fields = line.split()
                if len(fields) > column and fields[0].isdigit():
                    axial_stresses.append(float(fields[column]))
    if axial_stresses:
        results.append((epsilon, abs(sum(axial_stresses) / len(axial_stresses))))
    return results


def interpolate_stress(epsilon_stress_pairs, epsilon_range_start, epsilon_range_end, step=0.01):
    sorted_pairs = sorted(epsilon_stress_pairs, key=lambda x: x[0])

    epsilon_dict = defaultdict(list)
    for epsilon, stress in sorted_pairs:
        epsilon_dict[round(epsilon, 5)].append(stress)

    unique_pairs = []
    for epsilon, stresses in epsilon_dict.items():
        avg_stress = sum(stresses) / len(stresses)
        unique_pairs.append((epsilon, avg_stress))

    unique_pairs.sort(key=lambda x: x[0])

    epsilons = [pair[0] for pair in unique_pairs]
    stresses = [pair[1] for pair in unique_pairs]

    result_pairs = []
    epsilon_current = round(epsilon_range_start, 2)

    while epsilon_current <= epsilon_range_end + 0.0001:
        if len(epsilons) >= 2:
            if epsilon_current < epsilons[0]:
                stress = stresses[0] + (stresses[1] - stresses[0]) * (epsilon_current - epsilons[0]) / (
                            epsilons[1] - epsilons[0])
            elif epsilon_current > epsilons[-1]:
                stress = stresses[-2] + (stresses[-1] - stresses[-2]) * (epsilon_current - epsilons[-2]) / (
                            epsilons[-1] - epsilons[-2])
            else:
                for i in range(len(epsilons) - 1):
                    if epsilons[i] <= epsilon_current <= epsilons[i + 1]:
                        t = (epsilon_current - epsilons[i]) / (epsilons[i + 1] - epsilons[i])
                        stress = stresses[i] * (1 - t) + stresses[i + 1] * t
                        break
                else:
                    stress = 0
        else:
            stress = stresses[0] if stresses else 0

        result_pairs.append((round(epsilon_current, 2), round(stress, 2)))
        epsilon_current += step
        epsilon_current = round(epsilon_current, 2)

    return result_pairs


def interpolate_m_values(lg_rates, m_values):
    positive_indices = [i for i, m in enumerate(m_values) if m >= 0]

    if not positive_indices:
        return m_values

    interpolated_m = m_values.copy()

    for i, m in enumerate(m_values):
        if m < 0:
            left_idx = None
            right_idx = None

            for j in range(i - 1, -1, -1):
                if m_values[j] >= 0:
                    left_idx = j
                    break

            for j in range(i + 1, len(m_values)):
                if m_values[j] >= 0:
                    right_idx = j
                    break

            if left_idx is not None and right_idx is not None:
                x0, y0 = lg_rates[left_idx], m_values[left_idx]
                x1, y1 = lg_rates[right_idx], m_values[right_idx]
                x = lg_rates[i]
                interpolated_m[i] = y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 != x0 else y0
            elif left_idx is not None:
                interpolated_m[i] = m_values[left_idx]
            elif right_idx is not None:
                interpolated_m[i] = m_values[right_idx]
            else:
                pass

    return interpolated_m


def calculate_m_eta_xi_for_composition(composition_data):
    temp_groups = defaultdict(list)
    for data in composition_data:
        key = data['temperature']
        temp_groups[key].append(data)

    results = []

    for temp, temp_data in temp_groups.items():
        strain_groups = defaultdict(list)
        for data in temp_data:
            key = data['epsilon']
            strain_groups[key].append(data)

        for epsilon, strain_data in strain_groups.items():
            x_values = [d['strain_rate'] for d in strain_data]
            y_values = [d['stress'] for d in strain_data]

            filtered_x = []
            filtered_y = []
            for x, y in zip(x_values, y_values):
                if y > 0 and x > 0:
                    filtered_x.append(x)
                    filtered_y.append(y)

            if len(filtered_x) >= 4:
                ln_x = [math.log(x) for x in filtered_x]
                ln_y = [math.log(y) for y in filtered_y]

                try:
                    coefficients = np.polyfit(ln_x, ln_y, 3)
                    a, b, c, d = coefficients[3], coefficients[2], coefficients[1], coefficients[0]

                    m_values = []
                    lg_rates = []
                    for i, strain_rate in enumerate(filtered_x):
                        ln_x_i = ln_x[i]
                        m = b + 2 * c * ln_x_i + 3 * d * ln_x_i ** 2
                        m_values.append(m)
                        lg_rates.append(math.log10(strain_rate))

                    negative_count = sum(1 for m in m_values if m < 0)

                    if negative_count > 0:
                        m_values = interpolate_m_values(lg_rates, m_values)

                    for i, strain_rate in enumerate(filtered_x):
                        m = m_values[i]
                        ln_x_i = ln_x[i]

                        if m + 1 != 0:
                            eta = 2 * m / (m + 1)
                        else:
                            eta = 0

                        if m * (m + 1) != 0:
                            xi = (2 * c + 6 * d * ln_x_i) / (m * (m + 1)) + m
                        else:
                            xi = 0

                        for data in strain_data:
                            if data['strain_rate'] == strain_rate and data['stress'] == filtered_y[i]:
                                result = data.copy()
                                result['m'] = m
                                result['eta'] = eta
                                result['xi'] = xi
                                results.append(result)
                                break
                except (np.linalg.LinAlgError, ValueError):
                    continue

    return results


def save_results_to_csv(results, file_path, sort_by_strain_first=False, grouped=False):
    elements_order = ["Zn", "Mg", "Cu", "Fe", "Si", "Zr", "Cr", "Ti", "V", "Mn", "Ni", "Sc", "Na", "Ca", "Li", "Ag",
                      "Er"]

    if sort_by_strain_first:
        results.sort(key=lambda x: (x['epsilon'], x['temperature'], x['strain_rate']))
    elif not grouped:
        results.sort(key=lambda x: (x['temperature'], x['strain_rate'], x['epsilon']))

    with open(file_path, 'w', encoding='utf-8-sig', newline='') as csvfile:
        writer = csv.writer(csvfile)

        header = elements_order + ['温度', '应变速率', '真应变', '应力值', '应变速率敏感指数m', '功率耗散效率η',
                                   '失稳系数ξ']
        writer.writerow(header)

        for result in results:
            row = []

            for element in elements_order:
                value = result['composition'].get(element)
                row.append(f"{value:g}" if value is not None else "")

            row.append(f"{result['temperature']}")
            row.append(f"{result['strain_rate']}")
            row.append(f"{result['epsilon']:.2f}")

            row.append(f"{result['stress']:.2f}")
            row.append(f"{result['m']:.4f}" if 'm' in result else "")
            row.append(f"{result['eta']:.4f}" if 'eta' in result else "")
            row.append(f"{result['xi']:.4f}" if 'xi' in result else "")

            writer.writerow(row)


def read_compositions():
    table = Path(__file__).resolve().with_name('Simulation_conditions.xlsx')
    if not table.is_file():
        return {}
    try:
        from openpyxl import load_workbook
    except ImportError:
        print("读取合金编号对应的成分需要安装 openpyxl。")
        return {}
    book = load_workbook(table, read_only=True, data_only=True)
    try:
        return {str(row[0]).strip(): row[1] for row in book.active.iter_rows(min_row=2, values_only=True)
                if row[0] and row[1]}
    finally:
        book.close()


def process_all_data(folder_path):
    root = Path(folder_path).resolve()
    files = sorted(path for path in root.rglob('elout') if path.is_file())
    print(f"找到 {len(files)} 个 elout 文件。")
    groups = defaultdict(dict)
    for path in files:
        condition = next((p for p in path.parents
                          if re.fullmatch(r'\d+(?:\.\d+)?-\d+(?:\.\d+)?', p.name)), None)
        if condition is None or (root not in condition.parents and condition != root):
            print(f"无法识别工况，请检查目录命名：{path}")
            continue
        temperature, rate = map(float, condition.name.split('-'))
        if rate <= 0:
            print(f"应变速率须为正数：{path}")
            continue
        alloy_dir = condition.parent if condition != root else root
        groups[alloy_dir].setdefault((temperature, rate), []).append(path)

    compositions = read_compositions() if any(p.name.endswith('#') or p.parent.name.endswith('#') for p in groups) else {}
    all_results = []
    for alloy_dir, conditions in groups.items():
        folder_name = alloy_dir.parent.name if re.fullmatch(r"\d+(?:\.\d+)?-\d+(?:\.\d+)?", alloy_dir.name) else alloy_dir.name
        name = compositions.get(folder_name, folder_name)
        composition = parse_element_composition(name)
        if not any(composition.values()):
            print(f"未识别合金成分，成分列留空：{alloy_dir}")
            composition = {}
        data = []
        for (temperature, rate), paths in sorted(conditions.items()):
            if len(paths) > 1:
                print(f"工况重复，请保留一个 elout：{', '.join(map(str, paths))}")
                continue
            path = paths[0]
            print(f"读取 {path}")
            try:
                pairs = process_elout_file(path)
            except (OSError, ValueError) as error:
                print(f"读取失败：{error}")
                continue
            if len(pairs) < 2:
                print(f"有效应力数据不足：{path}")
                continue
            strains = [e for e, _ in pairs]
            for epsilon, stress in interpolate_stress(pairs, min(strains), max(strains)):
                data.append({'composition': composition, 'temperature': temperature,
                             'strain_rate': rate, 'epsilon': epsilon, 'stress': stress})
        if not data:
            continue
        maps = calculate_m_eta_xi_for_composition(data)
        calculated = {(r['temperature'], r['strain_rate'], r['epsilon']): r for r in maps}
        for row in data:
            key = row['temperature'], row['strain_rate'], row['epsilon']
            if key in calculated:
                row.update(calculated[key])
        save_results_to_csv(data, alloy_dir / "results-应力曲线.csv")
        if maps:
            save_results_to_csv(maps, alloy_dir / "results-热加工图数据.csv", sort_by_strain_first=True)
        else:
            print(f"{alloy_dir.name} 缺少同温度、同应变下的四种有效应变速率，只输出应力曲线。")
        all_results.extend(data)
    if all_results:
        output = root / '汇总.csv'
        save_results_to_csv(all_results, output, grouped=True)
        print(f"已保存：{output}")
    else:
        print("没有可用数据。")


def main():
    folder = select_folder()
    if folder:
        process_all_data(folder)

if __name__ == "__main__":
    main()
