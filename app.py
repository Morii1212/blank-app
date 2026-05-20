import streamlit as st
import joblib
import pandas as pd
import numpy as np
import json
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="股骨粗隆间骨折输血风险预测", layout="centered")
st.title("🩸 股骨粗隆间骨折围术期输血风险预测")
st.markdown("请输入患者临床指标，模型将输出输血概率")


# ================== 加载资源 ==================
@st.cache_resource
def load_model_and_preprocessor():
    model = joblib.load('rf_model.pkl')
    preprocessor = joblib.load('preprocessor.pkl')
    return model, preprocessor


@st.cache_data
def load_fill_values():
    with open('fill_values.json', 'r', encoding='utf-8') as f:
        fill_dict = json.load(f)
    # 尝试转换数值类型
    for k, v in fill_dict.items():
        try:
            if isinstance(v, str) and '.' in v:
                fill_dict[k] = float(v)
            elif isinstance(v, str) and v.lstrip('-').isdigit():
                fill_dict[k] = int(v)
        except:
            pass
    return fill_dict


try:
    model, preprocessor = load_model_and_preprocessor()
    fill_values = load_fill_values()
    all_features = list(fill_values.keys())  # 所有特征名称（与训练时一致）
except Exception as e:
    st.error(f"加载模型文件失败：{e}\n请确保 rf_model.pkl, preprocessor.pkl, fill_values.json 存在")
    st.stop()

st.write(f"模型已加载，共需 {len(all_features)} 个临床特征")

# ================== 用户输入界面 ==================
st.subheader("📋 输入以下关键指标（其余将自动使用典型值）")

# 获取 SHAP 最重要的 5 个特征的实际列名（需要根据你的数据调整）
# 这里使用映射：显示名称 -> 实际列名
key_feature_map = {
    "术中出血量 (mL)": "术中出血量",
    "术后引流量 (mL)": "术后引流量",
    "住院天数": "住院时长",
    "中性粒细胞百分率 (%)": "中性粒细胞百分率",
    "D-二聚体 (mg/L)": "D-二聚体"
}
# 根据实际 fill_values 中的列名调整映射
actual_key_features = []
for display, actual in key_feature_map.items():
    if actual in fill_values:
        actual_key_features.append(actual)
    else:
        st.warning(f"特征 '{actual}' 不在模型中，请检查填充文件")

if len(actual_key_features) != 5:
    st.error("关键特征与模型不匹配，请检查 fill_values.json 中的列名。")
    st.stop()

col1, col2 = st.columns(2)
user_inputs = {}
with col1:
    user_inputs["术中出血量"] = st.number_input("术中出血量 (mL)", min_value=0, value=200, step=10)
    user_inputs["住院时长"] = st.number_input("住院天数", min_value=0, value=10, step=1)
    user_inputs["中性粒细胞百分率"] = st.number_input("中性粒细胞百分率 (%)", min_value=0.0, max_value=100.0,
                                                      value=75.0, step=1.0)
with col2:
    user_inputs["术后引流量"] = st.number_input("术后引流量 (mL)", min_value=0, value=300, step=10)
    user_inputs["D-二聚体"] = st.number_input("D-二聚体 (mg/L)", min_value=0.0, value=8.5, step=0.5)

# 可选：让用户修改其他重要特征（展开）
with st.expander("🔧 修改更多临床特征（可选）"):
    # 只显示数值型特征，避免分类特征选项过多
    numeric_features = [col for col in all_features if
                        col in fill_values and isinstance(fill_values[col], (int, float))]
    # 限制显示数量，只显示前20个常见的
    display_features = ["年龄", "BMI", "血红蛋白(HB)", "白蛋白(ALB)", "红细胞压积", "ASA分级"]
    for feat in display_features:
        if feat in fill_values:
            default_val = fill_values[feat]
            if isinstance(default_val, (int, float)):
                new_val = st.number_input(f"{feat}", value=float(default_val), step=1.0 if feat != "BMI" else 0.1)
                user_inputs[feat] = new_val
            else:
                # 分类变量，使用下拉框（这里简化，只列出可能的值）
                options = list(set([fill_values[feat]]))  # 仅示例，实际应该从训练数据中获取唯一值
                new_val = st.selectbox(f"{feat}", options, index=0)
                user_inputs[feat] = new_val

# ================== 构建完整输入 ==================
if st.button("🔍 预测输血风险", type="primary"):
    # 从填充值复制完整特征字典
    input_dict = fill_values.copy()
    # 覆盖用户输入的数值（注意键名必须完全一致）
    for key, value in user_inputs.items():
        if key in input_dict:
            input_dict[key] = value
        else:
            st.warning(f"用户输入的特征 '{key}' 不在模型中，将被忽略")

    # 转换为 DataFrame（一行）
    input_df = pd.DataFrame([input_dict])

    # 确保列顺序与训练时一致（预处理器会根据列名自动对齐，但必须保证所有列都存在）
    # 缺失的列用 fill_values 中的默认值已经补全，因此没有问题

    try:
        # 预处理
        X_input = preprocessor.transform(input_df)
        st.write("预处理后的特征维度:", X_input.shape)  # 调试信息
        # 预测概率
        prob = model.predict_proba(X_input)[0, 1]
        st.success(f"### 输血风险概率：**{prob:.2%}**")

        # 风险分层
        if prob > 0.75:
            st.error("🔴 高风险：建议提前备血、加强监护")
        elif prob > 0.3:
            st.warning("🟡 中风险：结合临床综合判断")
        else:
            st.info("🟢 低风险：可适当放宽输血指征")

        # 显示进度条
        st.progress(prob)
    except Exception as e:
        st.error(f"预测失败：{e}")
        st.stop()