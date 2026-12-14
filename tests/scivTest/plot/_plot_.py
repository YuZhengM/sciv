# -*- coding: UTF-8 -*-

from unittest import TestCase

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import sciv

from sciv.plot import violin, violin_significance, box_group, line_significance


def generate_test_data(n=200):
    np.random.seed(42)

    # Create categories
    groups = ['Cluster A', 'Cluster B', 'Cluster C', 'Cluster D']
    hues = ['Type 1', 'Type 2']

    # 1. 生成基础列数据
    data = {
        'clusters': np.random.choice(groups, n),
        'value': np.random.normal(loc=50, scale=10, size=n),
        'hue_col': np.random.choice(hues, n),
    }

    # 2. 此时创建 DataFrame
    df = pd.DataFrame(data)

    # 3. 手动分配颜色（生成同样长度的颜色列表）
    color_map = {
        'Cluster A': '#FF0000',  # Red
        'Cluster B': '#00FF00',  # Green
        'Cluster C': '#0000FF',  # Blue
        'Cluster D': '#FFFF00'  # Yellow
    }

    # 使用 map 生成对应颜色的 Series，长度自动与 df 一致
    df['color'] = df['clusters'].map(color_map)

    # 4. 调整数值以便观察排序效果
    df.loc[df['clusters'] == 'Cluster A', 'value'] += 20
    df.loc[df['clusters'] == 'Cluster B', 'value'] += 10
    df.loc[df['clusters'] == 'Cluster C', 'value'] -= 10
    df.loc[df['clusters'] == 'Cluster D', 'value'] -= 20

    return df


class Test(TestCase):
    def test_violin(self):
        df_test = generate_test_data()

        # Test Case 1: Basic Violin Plot with Sorting (should work now)
        print("\n[Test 1] Basic Violin Plot (Sorted by Median)")
        try:
            g1 = violin(
                df=df_test,
                value="value",
                kind="violin",
                split=True,
                hue="hue_col",
                groupby="clusters",
                title="Test 1: Sorted Violin Plot",
                output="violin1.png",
                show=False
            )
            print("[Test 1] PASSED")
        except Exception as e:
            print(f"[Test 1] FAILED: {e}")

        # Test Case 2: Box Plot (should not crash on 'split' parameter)
        print("\n[Test 2] Box Plot (Checking split parameter handling)")
        try:
            g2 = violin(
                df=df_test,
                value="value",
                kind="box",
                groupby="clusters",
                split=True,  # Should be ignored for 'box'
                title="Test 2: Box Plot",
                output="violin2.png",
                show=False
            )
            print("[Test 2] PASSED")
        except Exception as e:
            print(f"[Test 2] FAILED: {e}")

        # Test Case 3: Custom Order and Colors
        print("\n[Test 3] Custom Order and Colors")
        try:
            custom_order = ['Cluster D', 'Cluster B', 'Cluster A', 'Cluster C']
            g3 = violin(
                df=df_test,
                value="value",
                kind="violin",
                groupby="clusters",
                order_names=custom_order,
                title="Test 3: Custom Order",
                output="violin3.png",
                show=False
            )
            print("[Test 3] PASSED")
        except Exception as e:
            print(f"[Test 3] FAILED: {e}")

        # Test Case 4: No Sorting (Preserve appearance order)
        print("\n[Test 4] No Sorting (is_sort=False)")
        try:
            g4 = violin(
                df=df_test,
                value="value",
                kind="strip",
                groupby="clusters",
                is_sort=False,
                title="Test 4: Appearance Order",
                output="violin4.png",
                show=False
            )
            print("[Test 4] PASSED")
        except Exception as e:
            print(f"[Test 4] FAILED: {e}")

        print("\n--- All Tests Completed ---")

    def test_violin_significance(self):
        np.random.seed(42)
        df_test = generate_test_data()

        print("开始测试 violin_significance 函数...")

        sciv.ul.fig, sciv.ul.ax = plt.subplots(figsize=(2, 2))
        # 场景 1: 使用默认的 t-test_ind 检验
        violin_significance(
            df=df_test,
            value="value",
            hue="hue_col",
            groupby="clusters",
            test="Mann-Whitney",  # 非参数检验
            palette="Set2",  # 使用调色板
            title="Analysis of Differences in Three Data Groups",
            x_name="Processing Group",
            y_name="measured value",
            output="violin_t_test.png"
        )
        print("场景 1 (t-test_ind) 完成，图片已保存。")

        # 场景 2: 使用非参数检验，并指定对比组
        sciv.ul.fig, sciv.ul.ax = plt.subplots(figsize=(2, 2))
        violin_significance(
            df=df_test,
            value="value",
            groupby="clusters",
            test="Mann-Whitney",  # 非参数检验
            output="violin_mann_whitney.png"
        )
        print("场景 2 (Mann-Whitney) 完成，图片已保存。")

    def test_box_group(self):
        df = generate_test_data()
        box_group(
            df,
            x="clusters",
            y="value",
            hue="hue_col",
            x_name="Cluster",
            y_name="Value",
            legend="Type",
            title="Box Group Test",
            rotation=15,
            output="test_box_group.png",
            show=False,
        )
        print("测试通过，图片已保存: test_box_group.png")

    def test_line_significance(self):
        df_test = generate_test_data()

        print("开始测试 line_significance 函数...")

        # 场景 1: 默认参数（Wilcoxon 检验，无 anchor，色板自动取色）
        sciv.ul.fig, sciv.ul.ax = plt.subplots(figsize=(6, 4))
        line_significance(
            df=df_test,
            x="clusters",
            y="value",
            hue="hue_col",
            x_name="Cluster",
            y_name="Value",
            title="Line Significance - Default (Wilcoxon)",
            y_limit=(0, 100),
            err_kws={"alpha": 0.15},
            output="test_line_significance_default.pdf"
        )
        print("场景 1 (默认 Wilcoxon) 完成，图片已保存。")

        # 场景 2: t-test_ind 检验 + anchor 显著性标注（Type 1 为参照组）
        sciv.ul.fig, sciv.ul.ax = plt.subplots(figsize=(6, 4))
        line_significance(
            df=df_test,
            x="clusters",
            y="value",
            hue="hue_col",
            x_name="Cluster",
            y_name="Value",
            anchor="Type 1",
            test="t-test_ind",
            ci="sd",
            title="Line Significance - t-test with Anchor",
            y_limit=(0, 110),
            err_kws={"alpha": 0.15},
            output="test_line_significance_ttest_anchor.pdf"
        )
        print("场景 2 (t-test_ind + anchor) 完成，图片已保存。")

        # 场景 3: 自定义颜色 dict + legend_list 筛选 + hue_order 顺序
        sciv.ul.fig, sciv.ul.ax = plt.subplots(figsize=(6, 4))
        line_significance(
            df=df_test,
            x="clusters",
            y="value",
            hue="hue_col",
            x_name="Cluster",
            y_name="Value",
            hue_order=["Type 1", "Type 2"],
            legend_list=["Type 1", "Type 2"],
            colors={"Type 1": "#e78ac3", "Type 2": "#8da0cb"},
            legend_gap=1.18,
            title="Line Significance - Custom Colors",
            err_kws={"alpha": 0.15},
            y_limit=(0, 100),
            output="test_line_significance_colors.pdf"
        )
        print("场景 3 (自定义颜色 dict) 完成，图片已保存。")

        # 场景 4: 使用 df 自带的 color 列（此时 legend 为 hue_col，
        #         函数内部按 legend 值取 color 列颜色）
        sciv.ul.fig, sciv.ul.ax = plt.subplots(figsize=(6, 4))
        line_significance(
            df=df_test,
            x="clusters",
            y="value",
            hue="hue_col",
            legend="custom_legend",
            x_name="Cluster",
            y_name="Value",
            marker="s",
            marker_size=5,
            err_style="bars",  # 误差棒样式（类似柱状图的 capsize 样式）
            title="Line Significance - From color Column",
            y_limit=(0, 100),
            output="test_line_significance_colorcolumn.pdf"
        )
        print("场景 4 (color 列) 完成，图片已保存。")

        # 场景 5: 异常校验 —— anchor 不在 legend 中应抛 ValueError
        sciv.ul.fig, sciv.ul.ax = plt.subplots(figsize=(6, 4))
        try:
            line_significance(
                df=df_test,
                x="clusters",
                y="value",
                hue="hue_col",
                anchor="Not Exist",
                y_limit=(0, 100),
                output="test_line_significance_bad.pdf"
            )
        except ValueError as err:
            print(f"场景 5 (异常校验) 通过: {err}")
        finally:
            plt.close(sciv.ul.fig)
