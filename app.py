"""沥青材料性能工作台，支持数据浏览、模型训练与单样本预测。"""

import hashlib
import io
import os
from html import escape
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt


APP_DIR = Path(__file__).resolve().parent
FEATURE_COUNT = 92
TEMPERATURE_TARGETS = [
    "42-G*/sin", "46-G*/sin", "52-G*/sin", "58-G*/sin",
    "64-G*/sin", "70-G*/sin", "76-G*/sin",
]
ADDITIONAL_TARGETS = [
    "C1", "C2", "τmax", "α.1", "|G*|initial", "Df", "k", "Damage level",
    "shear viscosity", "creep recovery（0.1）", "creep recovery（3.2）",
    "Irrecoverable compliance（0.1）", "Irrecoverable compliance（3.2）",
    "E1", "E2", "η1", "η2",
]
TARGET_OPTIONS = TEMPERATURE_TARGETS + ADDITIONAL_TARGETS
PERCENT_TARGETS = {"creep recovery（0.1）", "creep recovery（3.2）"}
PAGES = ["数据总览", "模型训练", "性能预测"]
BASE_FEATURES = {"asphaltenes", "saturates", "resins", "aromatics"}

st.set_page_config(
    page_title="沥青性能实验室 · Asphalt Lab",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv(APP_DIR / "train.csv")


def target_label(target):
    if target in TEMPERATURE_TARGETS:
        return f"{target.split('-')[0]} ℃ · G*/sinδ"
    if target == "α.1":
        return "α"
    return str(target) if target else "未记录预测目标"


def target_unit(target):
    return "%" if target in PERCENT_TARGETS else ""


def prepare_training_data(frame, target):
    """按当前目标准备样本，百分比保留百分数值尺度，原始数据不变。"""
    features = list(frame.columns[:FEATURE_COUNT])
    if len(features) != FEATURE_COUNT:
        raise ValueError("数据集的输入特征列不足 92 列。")
    if target not in TARGET_OPTIONS:
        raise ValueError("请选择支持的预测目标。")
    if target not in frame.columns:
        raise ValueError("数据集中没有所选预测目标。")
    if target in features:
        raise ValueError("预测目标不能同时作为输入特征，请检查数据列的顺序。")

    values = frame[target]
    if target in PERCENT_TARGETS:
        values = values.astype("string").str.strip().str.replace(r"[%％]\s*$", "", regex=True).str.strip()
    values = pd.to_numeric(values, errors="coerce").astype(float)
    valid = np.isfinite(values.to_numpy())
    X = frame.loc[valid, features].copy()
    y = values.loc[valid].copy()
    if len(y) < 3:
        raise ValueError("当前目标的有效样本不足 3 条，无法进行训练与评估。")
    try:
        X = X.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as error:
        raise ValueError("有效样本的输入特征包含非数值内容，请检查数据。") from error
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("有效样本的输入特征包含缺失值或无穷值，请检查数据。")
    summary = {
        "total_rows": len(frame), "valid_rows": len(y), "dropped_rows": len(frame) - len(y),
        "unit": target_unit(target),
    }
    return X, y, summary


def render_header(eyebrow, title, description):
    st.markdown(
        f'<div class="page-header"><div>'
        f'<div class="page-eyebrow">{escape(eyebrow)}</div>'
        f'<h1 class="page-title">{escape(title)}</h1>'
        f'<p class="page-description">{escape(description)}</p>'
        f'</div><span class="status-badge">本地工作空间</span></div>',
        unsafe_allow_html=True,
    )


def render_empty(title, description):
    st.markdown(
        '<div class="empty-state"><div class="empty-icon">◈</div>'
        f'<h3 class="empty-title">{escape(title)}</h3>'
        f'<p class="empty-description">{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def navigate_to(page):
    st.session_state.workspace_page = page


def use_trained_model():
    st.session_state.prediction_source = "本次训练模型"
    st.session_state.saved_prediction_source = "本次训练模型"
    navigate_to("性能预测")


def reset_data_page():
    st.session_state.data_page = 1


def reset_data_filters():
    st.session_state.data_search = ""
    st.session_state.visible_columns = []
    st.session_state.data_page_size = 10
    reset_data_page()


def change_data_page(offset):
    st.session_state.data_page = st.session_state.get("data_page", 1) + offset


def render_sidebar(frame):
    with st.sidebar:
        st.markdown(
            '<div class="app-brand"><div class="brand-mark">A</div>'
            '<div><div class="brand-name">沥青性能实验室</div>'
            '<div class="brand-caption">ASPHALT LAB</div></div></div>',
            unsafe_allow_html=True,
        )
        st.caption("工作空间")
        page = st.radio("页面导航", PAGES, key="workspace_page", label_visibility="collapsed")
        st.divider()
        st.markdown(
            '<div class="sidebar-note"><div class="section-kicker">当前数据集</div>'
            f'<strong>train.csv</strong><p>{len(frame):,} 条样本 · {len(frame.columns)} 个字段</p>'
            '<p>沿用前 92 列作为模型输入</p></div>',
            unsafe_allow_html=True,
        )
        if st.session_state.get("training_result") is not None:
            st.success("本次训练模型已就绪")
        else:
            st.caption("训练完成后，可直接进入性能预测。")
        st.markdown(
            '<div class="app-footer">MATERIALS & DATA<br>探索材料数据中的性能规律</div>',
            unsafe_allow_html=True,
        )
    return page


def render_overview(frame):
    # Original image supplied by the user from clxy.cqjtu.edu.cn.
    with st.container(border=True, key="card_homepage_identity"):
        st.image(str(APP_DIR / "assets" / "cqjtu-logo.png"), width=669)
    render_header("DATA OVERVIEW", "材料数据，一目了然", "浏览材料组分与性能指标，为模型训练做好准备。")
    with st.container(key="overview_metrics"):
        for column, label, value in zip(
            st.columns(4),
            ["数据样本", "输入特征", "预测目标", "模型算法"],
            [f"{len(frame):,}", FEATURE_COUNT, len(TARGET_OPTIONS), 2],
        ):
            column.metric(label, value)

    with st.container(border=True, key="card_data"):
        heading, action = st.columns([4, 1])
        with heading:
            st.subheader("材料数据")
            st.caption("按内容检索或选择展示字段，快速定位需要的数据。")
        with action:
            st.button("重置筛选", key="reset_filters", on_click=reset_data_filters, use_container_width=True)

        search_column, fields_column, size_column = st.columns([2, 2, 1])
        with search_column:
            keyword = st.text_input(
                "内容检索", placeholder="输入数值或关键词", key="data_search", on_change=reset_data_page,
            )
        with fields_column:
            selected_columns = st.multiselect(
                "展示字段", list(frame.columns), placeholder="全部字段", key="visible_columns",
                on_change=reset_data_page, help="留空时展示全部字段。",
            )
        with size_column:
            page_size = st.selectbox("每页条数", [10, 20, 50], key="data_page_size", on_change=reset_data_page)

        visible = frame[selected_columns] if selected_columns else frame
        if keyword.strip():
            matches = visible.astype(str).apply(
                lambda column: column.str.contains(keyword.strip(), case=False, regex=False, na=False)
            ).any(axis=1)
            visible = visible.loc[matches]
        total_rows = len(visible)
        total_pages = max(1, (total_rows + page_size - 1) // page_size)
        current_page = min(max(1, st.session_state.get("data_page", 1)), total_pages)
        st.session_state.data_page = current_page
        start = (current_page - 1) * page_size

        st.caption(f"找到 {total_rows:,} 条记录 · 展示 {len(visible.columns)} 个字段 · 关键词匹配当前展示字段的内容")
        st.dataframe(visible.iloc[start:start + page_size], use_container_width=True, hide_index=True, height=410)
        if total_rows == 0:
            st.info("没有找到匹配的数据，可以更换关键词或重置筛选。")

        previous, page_info, following, download = st.columns([1, 2, 1, 2])
        with previous:
            st.button("上一页", key="previous_page", on_click=change_data_page, args=(-1,), disabled=current_page <= 1, use_container_width=True)
        with page_info:
            st.caption(f"第 {current_page} / {total_pages} 页")
        with following:
            st.button("下一页", key="next_page", on_click=change_data_page, args=(1,), disabled=current_page >= total_pages, use_container_width=True)
        with download:
            st.download_button(
                "导出筛选结果", visible.to_csv(index=False).encode("utf-8-sig"), "asphalt_data.csv", "text/csv",
                key="download_data", use_container_width=True,
            )

    with st.expander("了解数据字段"):
        st.caption(f"当前模型使用前 {FEATURE_COUNT} 列作为输入，支持 {len(TARGET_OPTIONS)} 个预测目标。目标 α 对应性能指标列 α.1，与输入特征 α 分开处理。")
        input_names = set(frame.columns[:FEATURE_COUNT])
        field_info = pd.DataFrame({
            "字段": frame.columns,
            "用途": ["输入特征" if name in input_names else "预测目标" if name in TARGET_OPTIONS else "其他指标" for name in frame.columns],
            "数据类型": [str(dtype) for dtype in frame.dtypes],
            "缺失数量": frame.isna().sum().to_numpy(),
        })
        st.dataframe(field_info, use_container_width=True, hide_index=True, height=280)


def train_model(frame, target, model_type, test_size, n_estimators, max_depth, learning_rate=None):
    X, y, data_summary = prepare_training_data(frame, target)
    features = list(X.columns)
    if not 0 < test_size < 1:
        raise ValueError("测试集比例应在 0 和 1 之间。")
    test_rows = int(np.ceil(len(y) * test_size))
    if test_rows < 2 or len(y) - test_rows < 2:
        raise ValueError("划分后的训练集和测试集各需至少 2 条有效样本，请补充数据或调整测试集比例。")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    if model_type == "XGBoost":
        model = XGBRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate)
    elif model_type == "Random Forest":
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    else:
        raise ValueError("不支持的模型类型。")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    settings = dict(
        target=target, model_type=model_type, test_size=test_size, n_estimators=n_estimators,
        max_depth=max_depth, learning_rate=learning_rate,
    )
    buffer = io.BytesIO()
    joblib.dump({
        "model": model, "features": features, "target": target, "model_type": model_type,
        "settings": settings, "target_unit": data_summary["unit"], "data_summary": data_summary,
    }, buffer)
    model_bytes = buffer.getvalue()
    return {
        "model": model, "features": features, "target": target, "model_type": model_type,
        "settings": settings, "r2": float(r2_score(y_test, y_pred)),
        "target_unit": data_summary["unit"], "data_summary": data_summary,
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "y_true": y_test.to_numpy(), "y_pred": np.asarray(y_pred),
        "train_rows": len(X_train), "test_rows": len(X_test), "model_bytes": model_bytes,
        "token": hashlib.sha256(model_bytes).hexdigest()[:12],
    }


def render_evaluation(result):
    observed, predicted = result["y_true"], result["y_pred"]
    percent_values = (result.get("target_unit") or target_unit(result.get("target"))) == "%"
    plot_style = {
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#dce4eb",
        "axes.labelcolor": "#62748b", "xtick.color": "#62748b", "ytick.color": "#62748b",
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "grid.color": "#edf1f5", "grid.linewidth": 0.8,
    }
    with plt.rc_context(plot_style):
        left, right = st.columns(2)
        with left:
            st.markdown("**真实值与预测值**")
            figure, axis = plt.subplots(figsize=(5.3, 3.7), layout="constrained")
            axis.scatter(observed, predicted, color="#087f8c", alpha=0.55, s=20, edgecolors="none")
            bounds = [float(min(observed.min(), predicted.min())), float(max(observed.max(), predicted.max()))]
            axis.plot(bounds, bounds, color="#94a3b8", linestyle="--", linewidth=1.3)
            axis.set(xlabel="Observed (%)" if percent_values else "Observed", ylabel="Predicted (%)" if percent_values else "Predicted")
            axis.grid(alpha=0.7)
            axis.set_axisbelow(True)
            st.pyplot(figure, use_container_width=True)
            plt.close(figure)
        with right:
            st.markdown("**预测残差分布**")
            figure, axis = plt.subplots(figsize=(5.3, 3.7), layout="constrained")
            axis.hist(predicted - observed, bins=28, color="#64b6ac", edgecolor="white", alpha=0.9)
            axis.axvline(0, color="#63758c", linestyle="--", linewidth=1.3)
            axis.set(xlabel="Error (percentage points)" if percent_values else "Predicted - observed", ylabel="Samples")
            axis.grid(axis="y", alpha=0.7)
            axis.set_axisbelow(True)
            st.pyplot(figure, use_container_width=True)
            plt.close(figure)


def render_training(frame):
    render_header("MODEL TRAINING", "从材料数据，到性能预测", "选择预测目标与模型，训练并评估你的材料性能预测模型。")
    draft = st.session_state.get("training_draft", {})
    defaults = {
        "train_target": TARGET_OPTIONS[0], "train_model_type": "XGBoost",
        "train_test_size": 0.2, "train_n_estimators": 200,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = draft.get(key, value)
    config_column, result_column = st.columns([1, 2.05], gap="large")
    with config_column:
        with st.container(border=True, key="card_training_settings"):
            st.subheader("训练配置")
            st.caption("01 / 选择目标与算法")
            target = st.selectbox("预测目标", TARGET_OPTIONS, format_func=target_label, key="train_target")
            st.caption(f"共 {len(TARGET_OPTIONS)} 个目标，可输入名称快速查找。")
            if target == "α.1":
                st.caption("目标 α 使用性能指标列 α.1，与输入特征 α 分开处理。")
            model_options = ["XGBoost", "Random Forest"]
            model_type = st.selectbox("模型算法", model_options, key="train_model_type")
            test_size = st.slider("测试集比例", 0.1, 0.4, step=0.05, key="train_test_size")
            st.caption(f"训练集 {1 - test_size:.0%} · 测试集 {test_size:.0%} · 固定随机划分")
            st.divider()
            with st.expander("调整模型参数"):
                n_estimators = st.slider("树的数量", 50, 500, step=50, key="train_n_estimators", help="对应 n_estimators 参数。")
                if model_type == "Random Forest":
                    if "train_depth_rf" not in st.session_state:
                        st.session_state.train_depth_rf = draft.get("train_depth_rf", 10)
                    max_depth = st.slider("最大树深度", 3, 30, key="train_depth_rf")
                    learning_rate = None
                    active_parameter_keys = ("train_depth_rf",)
                else:
                    for key, value in {"train_depth_xgb": 5, "train_learning_rate": 0.1}.items():
                        if key not in st.session_state:
                            st.session_state[key] = draft.get(key, value)
                    max_depth = st.slider("最大树深度", 3, 10, key="train_depth_xgb")
                    learning_rate = st.slider("学习率", 0.01, 0.3, step=0.01, key="train_learning_rate")
                    active_parameter_keys = ("train_depth_xgb", "train_learning_rate")
            try:
                _, _, sample_summary = prepare_training_data(frame, target)
            except ValueError as error:
                sample_summary = None
                st.error(str(error))
            if sample_summary is not None:
                st.caption(f"输入采用前 {FEATURE_COUNT} 列，当前目标可用 {sample_summary['valid_rows']:,} 条样本。")
                if sample_summary["dropped_rows"]:
                    st.info(f"该目标有 {sample_summary['dropped_rows']:,} 条缺失或无效记录，训练时自动忽略。其他目标的数据保留。")
                if sample_summary["unit"] == "%":
                    st.caption("按百分数值训练，例如 15.57% 对应 15.57，预测结果以 % 显示。")
            start_training = st.button("开始训练", type="primary", use_container_width=True, key="start_training", disabled=sample_summary is None)

    st.session_state.training_draft = {
        **draft, **{key: st.session_state[key] for key in (*defaults, *active_parameter_keys)},
    }
    settings = dict(target=target, model_type=model_type, test_size=test_size, n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate)
    with result_column:
        if start_training:
            try:
                with st.spinner("模型训练中，正在计算测试集表现…"):
                    st.session_state.training_result = train_model(frame, **settings)
            except Exception as error:
                st.error("本次训练未完成，之前成功的训练结果仍会保留。")
                with st.expander("查看原因", expanded=True):
                    st.write(str(error))

        result = st.session_state.get("training_result")
        with st.container(border=True, key="card_training_results"):
            st.subheader("训练评估")
            if result is None:
                render_empty("准备好，开始一次训练", "在左侧选择目标与参数，训练完成后将在这里展示评估指标和图表。")
                st.caption("R² 用于衡量拟合表现，RMSE 用于衡量预测误差。")
                return
            st.caption(f"{result['model_type']} · {target_label(result['target'])} · {result['train_rows']:,} 条训练样本")
            if settings != result["settings"]:
                st.info("当前配置已调整，下面仍显示上一次训练结果。点击开始训练可更新。")
            else:
                st.success("训练完成，结果已保留在当前会话。")
            r2_column, rmse_column, samples_column = st.columns(3)
            r2_column.metric("决定系数 R²", f"{result['r2']:.4f}")
            result_unit = result.get("target_unit") or target_unit(result.get("target"))
            rmse_column.metric("RMSE（百分点）" if result_unit == "%" else "均方根误差 RMSE", f"{result['rmse']:.4f}")
            samples_column.metric("测试集样本", f"{result['test_rows']:,}")
            data_summary = result.get("data_summary", {})
            if data_summary.get("dropped_rows", 0):
                st.caption(f"本次训练使用 {data_summary['valid_rows']:,} 条有效样本，忽略该目标的 {data_summary['dropped_rows']:,} 条缺失或无效记录。")
            charts, details = st.tabs(["评估图表", "预测明细"])
            with charts:
                render_evaluation(result)
            with details:
                predictions = pd.DataFrame({
                    "真实值（%）" if result_unit == "%" else "真实值": result["y_true"],
                    "预测值（%）" if result_unit == "%" else "预测值": result["y_pred"],
                    "残差（百分点）" if result_unit == "%" else "残差（预测值－真实值）": result["y_pred"] - result["y_true"],
                })
                st.dataframe(predictions, use_container_width=True, hide_index=True, height=310)
                st.download_button("导出预测明细", predictions.to_csv(index=False).encode("utf-8-sig"), "training_predictions.csv", "text/csv", key="download_predictions")
            st.divider()
            download, predict = st.columns(2)
            with download:
                st.download_button("下载模型 .pkl", result["model_bytes"], "asphalt_model.pkl", "application/octet-stream", key="download_model", use_container_width=True)
            with predict:
                st.button("使用此模型预测", key="use_trained_model", type="primary", on_click=use_trained_model, use_container_width=True)
            st.caption("模型与结果保留在当前会话中，关闭服务前请下载需要保存的文件。")


def load_model_package(payload, frame):
    package = joblib.load(io.BytesIO(payload))
    if not isinstance(package, dict) or "model" not in package or "features" not in package:
        raise ValueError("模型文件应包含 model 和 features，请上传本平台导出的模型。")
    features = package["features"]
    if not isinstance(features, (list, tuple)) or not features or not all(isinstance(name, str) for name in features):
        raise ValueError("模型中的特征列表无效。")
    if len(set(features)) != len(features):
        raise ValueError("模型中的特征名称存在重复。")
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise ValueError(f"当前数据集缺少模型需要的字段 {'、'.join(missing[:5])}。")
    if not callable(getattr(package["model"], "predict", None)):
        raise ValueError("文件中没有可用于预测的模型。")
    feature_count = getattr(package["model"], "n_features_in_", len(features))
    if feature_count != len(features):
        raise ValueError("模型的输入数量与保存的特征列表不一致。")
    if not all(pd.api.types.is_numeric_dtype(frame[name]) for name in features):
        raise ValueError("模型所需字段包含非数值数据，无法生成输入。")
    package = dict(package)
    package["features"] = list(features)
    package["target_unit"] = package.get("target_unit") or target_unit(package.get("target"))
    return package


def clear_removed_upload():
    if st.session_state.get("model_upload") is None:
        st.session_state.pop("uploaded_model_cache", None)


def model_upload_enabled():
    """Only trusted deployments may opt in to loading uploaded pickle files."""
    return os.getenv("ASPHALT_ALLOW_MODEL_UPLOAD", "false").strip().lower() == "true"


def get_prediction_model(frame):
    result = st.session_state.get("training_result")
    allow_upload = model_upload_enabled()
    if allow_upload:
        sources = ["本次训练模型", "上传模型文件"]
        default_source = st.session_state.get("saved_prediction_source", "本次训练模型" if result is not None else "上传模型文件")
        if "prediction_source" not in st.session_state:
            st.session_state.prediction_source = default_source
        source = st.radio("模型来源", sources, key="prediction_source", horizontal=True)
        st.session_state.saved_prediction_source = source
    else:
        source = "本次训练模型"
        st.caption("使用当前会话训练的模型进行预测。")
    if source == "本次训练模型":
        if result is None:
            message = "当前还没有训练模型，请先完成训练。"
            if allow_upload:
                message += "也可以选择上传模型文件。"
            st.info(message)
            st.button("前往模型训练", on_click=navigate_to, args=("模型训练",), key="go_to_training")
            return None, None
        return result, f"trained_{result['token']}"

    uploaded = st.file_uploader("选择模型文件", type=["pkl"], key="model_upload", on_change=clear_removed_upload, help="支持本平台导出的模型，也兼容旧版包含 model 和 features 的模型。")
    st.caption("请选择你自己训练或来源可信的模型文件。")
    cache = st.session_state.get("uploaded_model_cache")
    if uploaded is None:
        if cache is not None:
            st.success("已保留上次加载的模型，可以继续预测或上传新文件替换。")
            return cache["package"], f"uploaded_{cache['digest'][:12]}"
        return None, None
    payload = uploaded.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    if cache is None or cache["digest"] != digest:
        try:
            package = load_model_package(payload, frame)
        except Exception as error:
            st.error(f"无法加载模型。{error}")
            return None, None
        cache = {"digest": digest, "package": package}
        st.session_state.uploaded_model_cache = cache
    st.success("模型已加载，可以填写特征进行预测。")
    return cache["package"], f"uploaded_{digest[:12]}"


def render_prediction(frame):
    render_header("PERFORMANCE PREDICTION", "让模型，给出下一步答案", "使用训练好的模型，输入材料参数，获得单条样本的性能预测。")
    with st.container(border=True, key="card_prediction_model"):
        st.subheader("选择预测模型")
        package, token = get_prediction_model(frame)
    if package is None:
        description = "先在模型训练页选择目标并完成训练，再回到此页进行预测。"
        if model_upload_enabled():
            description = "可以使用当前会话训练的模型，也可以上传已保存的模型文件。"
        render_empty("选择一个模型，开始预测", description)
        return

    features = package["features"]
    input_column, result_column = st.columns([2.05, 1], gap="large")
    with input_column:
        with st.container(border=True, key="card_prediction_inputs"):
            st.subheader("材料特征")
            st.caption(f"共 {len(features)} 个输入，已按数据均值预填。修改后点击计算预测结果。")
            groups = {"基础组分": [], "光谱特征": [], "其他参数": []}
            for index, feature in enumerate(features):
                group = "基础组分" if feature in BASE_FEATURES else "光谱特征" if feature.startswith(("A", "I")) else "其他参数"
                groups[group].append((index, feature))
            active_groups = [(name, fields) for name, fields in groups.items() if fields]
            with st.form("prediction_form"):
                tabs = st.tabs([f"{name} · {len(fields)}" for name, fields in active_groups])
                input_data = {}
                for tab, (_, fields) in zip(tabs, active_groups):
                    with tab:
                        columns = st.columns(3)
                        for position, (index, feature) in enumerate(fields):
                            mean = float(frame[feature].mean())
                            with columns[position % 3]:
                                input_data[feature] = st.number_input(
                                    feature, value=mean if np.isfinite(mean) else 0.0,
                                    format="%.4f", key=f"feature_{token}_{index}",
                                )
                submitted = st.form_submit_button("计算预测结果", type="primary", use_container_width=True)
            if submitted:
                try:
                    input_frame = pd.DataFrame([input_data], columns=features)
                    if not np.isfinite(input_frame.to_numpy(dtype=float)).all():
                        raise ValueError("输入参数必须为有限数值。")
                    prediction = float(package["model"].predict(input_frame)[0])
                    if not np.isfinite(prediction):
                        raise ValueError("模型未返回有效数值，请检查输入参数。")
                    st.session_state.prediction_result = {
                        "value": prediction, "token": token, "target": package.get("target"), "inputs": input_data,
                        "unit": package.get("target_unit") or target_unit(package.get("target")),
                    }
                except Exception as error:
                    st.session_state.prediction_result = None
                    st.error(f"预测未完成。{error}")

    with result_column:
        with st.container(border=True, key="card_prediction_summary"):
            st.subheader("预测结果")
            st.caption("最近一次提交的样本")
            prediction = st.session_state.get("prediction_result")
            if prediction is not None and prediction["token"] == token:
                prediction_unit = prediction.get("unit") or target_unit(prediction.get("target"))
                suffix = " %" if prediction_unit == "%" else ""
                st.metric("预测值", f"{prediction['value']:.4f}{suffix}")
                st.success("预测已完成")
                st.caption(target_label(prediction["target"]))
                export = pd.DataFrame([prediction["inputs"]])
                export["predicted_value"] = prediction["value"]
                if prediction["target"]:
                    export["prediction_target"] = prediction["target"]
                if prediction_unit:
                    export["prediction_unit"] = prediction_unit
                st.download_button("导出本次预测", export.to_csv(index=False).encode("utf-8-sig"), "asphalt_prediction.csv", "text/csv", key="download_prediction", use_container_width=True)
            else:
                render_empty("等待预测", "填写材料参数后，点击计算预测结果。")
            st.divider()
            st.markdown("**当前模型**")
            st.write(package.get("model_type", type(package["model"]).__name__))
            st.caption(f"{len(features)} 个输入特征 · {target_label(package.get('target'))}")
            st.caption("预测值的单位沿用训练目标的数据单位。")


def main():
    stylesheet = APP_DIR / "assets" / "styles.css"
    if stylesheet.exists():
        st.markdown(f"<style>{stylesheet.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    try:
        frame = load_data()
    except Exception as error:
        st.error("无法读取训练数据，请确认项目目录中存在有效的 train.csv 文件。")
        with st.expander("查看原因"):
            st.write(str(error))
        st.stop()
    st.session_state.setdefault("training_result", None)
    page = render_sidebar(frame)
    if page == "数据总览":
        render_overview(frame)
    elif page == "模型训练":
        render_training(frame)
    else:
        render_prediction(frame)


if __name__ == "__main__":
    main()
