### 安装依赖
pip install uv
uv pip install fastapi uvicorn pillow python-multipart

### 启动服务器
 uvicorn main:app --host 0.0.0.0 --port 8000 --reload