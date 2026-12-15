# 沥青性能实验室

基于 Streamlit 的沥青材料性能工作台，支持数据浏览、24 项预测目标、XGBoost 与随机森林训练、模型下载及单样本预测。

## 本地运行

建议使用 Python 3.12 和独立虚拟环境，依赖版本见 `requirements.txt`。

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

应用从项目目录读取 `train.csv` 与 `assets/`，请保留文件及目录结构。主题配置位于 `.streamlit/config.toml`。

## Streamlit Community Cloud 部署

在 Community Cloud 选择本仓库、`main` 分支及入口 `app.py`，Python 环境选择 3.12。公开访问时保持默认配置即可使用训练与预测功能。

训练数据可在数据总览中查看和下载。请根据数据的分享范围设置应用的公开或受限访问权限。

训练模型和预测结果保存在当前会话内，重启应用或结束会话后不保证保留。需要长期保存时，请下载模型或结果文件。

## 模型文件上传

公开部署默认关闭 `.pkl` 模型上传，预测使用当前会话内训练的模型。下载模型功能仍然可用。

仅在可信的本地环境或受控管理员环境中，可以通过环境变量 `ASPHALT_ALLOW_MODEL_UPLOAD=true` 启用旧版模型上传。上传文件使用 `joblib.load()` 读取，请只加载自己生成或完全可信的模型文件。

PowerShell 中启用可信本地模式的示例。

```powershell
$env:ASPHALT_ALLOW_MODEL_UPLOAD = 'true'
python -m streamlit run app.py
```

## 测试

```sh
python -m unittest discover -s tests -v
```
