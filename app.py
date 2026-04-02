import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

# 页面设置
st.set_page_config(page_title="沥青性能预测平台", layout="wide")

# 页面选择
page = st.sidebar.selectbox("选择页面", ["数据与模型训练", "模型预测"])

# 读取数据
@st.cache_data
def load_data():
    return pd.read_csv("train.csv")

df = load_data()

# ======================= 页面1：数据与模型训练 =======================
if page == "数据与模型训练":
    st.title("📊 沥青材料流变性能预测平台")

    st.subheader("🔎 材料基本信息检索")

    # ===== 顶部筛选 =====
    col1, col2, col3, col4 = st.columns([2,2,3,2])

    with col1:
        st.selectbox("数据类型", ["全部", "文本型数据"])
    with col2:
        st.selectbox("材料类型", ["全部", "沥青"])
    with col3:
        selected_param = st.selectbox("材料参数", ["全部"] + list(df.columns))
    with col4:
        st.button("🔍 搜索")
        st.button("🔄 重置")

    # ===== 数据过滤 =====
    filtered_df = df.copy()
    if selected_param != "全部":
        filtered_df = filtered_df[[selected_param]]

    # ===== 分页展示 =====
    st.subheader("📋 检索结果")

    page_size = st.selectbox("每页条数", [10, 20, 50], index=0)
    total_rows = len(filtered_df)
    total_pages = (total_rows - 1) // page_size + 1 if total_rows > 0 else 1

    if "page" not in st.session_state:
        st.session_state.page = 1

    col_left, _, col_right = st.columns([1,2,1])

    with col_left:
        if st.button("⬅ 上一页") and st.session_state.page > 1:
            st.session_state.page -= 1

    with col_right:
        if st.button("下一页 ➡") and st.session_state.page < total_pages:
            st.session_state.page += 1

    start = (st.session_state.page - 1) * page_size
    end = start + page_size

    st.dataframe(filtered_df.iloc[start:end], use_container_width=True)

    st.markdown(f"""
    <div style='text-align: right; color: gray;'>
    共 {total_rows} 条 | {page_size}条/页 | 第 {st.session_state.page} / {total_pages} 页
    </div>
    """, unsafe_allow_html=True)

    # ================= 模型训练 =================
    st.subheader("🤖 模型训练")

    # 特征
    features = list(df.columns[:92])


    # 目标
    target_options = [
        "42-G*/sin","46-G*/sin","52-G*/sin",
        "58-G*/sin","64-G*/sin","70-G*/sin","76-G*/sin"
    ]
    target = st.selectbox("选择预测目标(G*/sinδ)", target_options)

    model_type = st.selectbox("选择模型", ["XGBoost", "Random Forest"])
    test_size = st.slider("测试集比例", 0.1, 0.4, 0.2)

    # ===== 参数调节 =====
    st.subheader("🔧 参数调节")

    if model_type == "Random Forest":
        n_estimators = st.slider("n_estimators", 50, 500, 200, step=50)
        max_depth = st.slider("max_depth", 3, 30, 10)
    else:
        n_estimators = st.slider("n_estimators", 50, 500, 200, step=50)
        max_depth = st.slider("max_depth", 3, 10, 5)
        learning_rate = st.slider("learning_rate", 0.01, 0.3, 0.1)

    # ===== 开始训练 =====
    if st.button("开始训练"):

        X = df[features]
        y = df[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        if model_type == "XGBoost":
            model = XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate
            )
        else:
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42
            )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # ===== 指标 =====
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        st.success("模型训练完成！")

        col_m1, col_m2 = st.columns(2)
        col_m1.metric("R²", f"{r2:.4f}")
        col_m2.metric("RMSE", f"{rmse:.4f}")

        # ===== 下载模型 =====
        st.subheader("💾 下载模型")

        buffer = io.BytesIO()
        joblib.dump({"model": model, "features": features}, buffer)
        buffer.seek(0)

        st.download_button(
            label="📥 下载模型 (.pkl)",
            data=buffer,
            file_name="asphalt_model.pkl",
            mime="application/octet-stream"
        )

        # ===== 可视化 =====
        col1, col2 = st.columns(2)

        # 图1
        with col1:
            fig1 = plt.figure()
            plt.scatter(y_test, y_pred, alpha=0.7)
            plt.plot([min(y_test), max(y_test)],
                     [min(y_test), max(y_test)], '--')
            plt.title(f"True vs Predicted (R²={r2:.3f})")
            plt.xlabel("True")
            plt.ylabel("Predicted")
            plt.grid(True)
            st.pyplot(fig1)

        # 图2
        with col2:
            fig2 = plt.figure()
            plt.plot(y_test.values, label="True")
            plt.plot(y_pred, '--', label="Pred")
            plt.legend()
            plt.title("Prediction Comparison")
            plt.grid(True)
            st.pyplot(fig2)

# ======================= 页面2：模型预测 =======================
elif page == "模型预测":

    st.title("🔮 模型预测界面")

    st.subheader("📂 上传模型")

    uploaded_file = st.file_uploader("上传模型 (.pkl)", type=["pkl"])

    if uploaded_file is not None:

        data = joblib.load(uploaded_file)
        model = data["model"]
        features = data["features"]

        st.success("模型加载成功！")

        st.subheader("输入特征")

        input_data = {}
        for feature in features:
            input_data[feature] = st.number_input(
                feature,
                value=float(df[feature].mean())
            )

        input_df = pd.DataFrame([input_data])

        if st.button("预测"):
            pred = model.predict(input_df)[0]
            st.success(f"预测结果: {pred:.3f}")