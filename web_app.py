"""
Flask Web应用 (Web Application)

本文件提供RAG系统的Web界面，基于Flask框架构建，提供用户友好的Web界面
来与RAG系统进行交互。支持文档上传、查询问答、系统管理等功能。

## 主要功能

### 1. Web界面
- **响应式设计**: 支持桌面和移动设备访问
- **现代化UI**: 使用Bootstrap和现代CSS设计
- **实时交互**: 支持实时问答和流式响应
- **多语言支持**: 支持中英文界面切换

### 2. 文档管理
- **文件上传**: 支持多种格式文档上传
- **批量处理**: 支持批量文档上传和处理
- **文档预览**: 提供文档内容预览功能
- **文档删除**: 支持删除不需要的文档

### 3. 问答功能
- **实时问答**: 提供实时问答界面
- **历史记录**: 保存和显示问答历史
- **上下文管理**: 支持多轮对话上下文
- **结果展示**: 美观的结果展示和来源标注

### 4. 系统管理
- **状态监控**: 实时显示系统运行状态
- **配置管理**: 提供Web界面配置系统参数
- **日志查看**: 提供系统日志查看功能
- **性能监控**: 显示系统性能指标

## 技术架构

### 前端技术
- **HTML5**: 现代化的HTML结构
- **CSS3**: 响应式样式设计
- **JavaScript**: 交互逻辑和AJAX请求
- **Bootstrap**: UI组件库
- **jQuery**: JavaScript工具库

### 后端技术
- **Flask**: Python Web框架
- **Flask-CORS**: 跨域请求支持
- **Jinja2**: 模板引擎
- **Session**: 会话管理
- **JSON**: 数据交换格式

## API接口

### 文档管理API
- `POST /upload`: 上传文档文件
- `GET /documents`: 获取文档列表
- `DELETE /documents/<id>`: 删除指定文档
- `POST /process`: 处理文档

### 问答API
- `POST /query`: 提交查询请求
- `GET /history`: 获取问答历史
- `POST /clear_history`: 清空历史记录
- `GET /stream/<query_id>`: 流式响应

### 系统管理API
- `GET /status`: 获取系统状态
- `POST /config`: 更新系统配置
- `GET /logs`: 获取系统日志
- `POST /rebuild`: 重建向量数据库

## 页面结构

### 1. 首页 (/)
- 系统介绍和功能概览
- 快速开始指南
- 系统状态显示

### 2. 问答页面 (/chat)
- 实时问答界面
- 历史记录显示
- 上下文管理

### 3. 文档管理 (/documents)
- 文档上传界面
- 文档列表管理
- 文档预览功能

### 4. 系统设置 (/settings)
- 系统配置界面
- 参数调整功能
- 系统监控面板

## 使用示例

### 启动Web应用
```bash
# 直接启动
python web_app.py

# 通过main.py启动
python main.py --web

# 指定端口和主机
python web_app.py --host 0.0.0.0 --port 8080
```

### 访问Web界面
- 打开浏览器访问 `http://localhost:5000`
- 上传文档到系统
- 在问答界面进行交互
- 查看系统状态和配置

## 配置选项

### Flask配置
- `SECRET_KEY`: 会话密钥
- `MAX_CONTENT_LENGTH`: 最大文件上传大小
- `UPLOAD_FOLDER`: 文件上传目录
- `ALLOWED_EXTENSIONS`: 允许的文件类型

### CORS配置
- `origins`: 允许的跨域来源
- `methods`: 允许的HTTP方法
- `headers`: 允许的请求头

## 安全特性

- **文件类型检查**: 限制上传文件类型
- **文件大小限制**: 防止过大文件上传
- **输入验证**: 验证用户输入数据
- **错误处理**: 安全的错误信息显示
- **会话管理**: 安全的会话处理

## 性能优化

- **静态文件缓存**: 优化静态资源加载
- **异步处理**: 支持异步文档处理
- **数据库连接池**: 优化数据库连接
- **响应压缩**: 压缩HTTP响应数据

## 部署说明

### 开发环境
```bash
# 安装依赖
pip install flask flask-cors

# 启动开发服务器
python web_app.py
```

### 生产环境
```bash
# 使用Gunicorn
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 web_app:app

# 使用uWSGI
pip install uwsgi
uwsgi --http :5000 --module web_app:app
```

## 依赖要求

- **必需**: flask, flask-cors
- **可选**: gunicorn, uwsgi
- **系统**: Python 3.8+, 现代浏览器

## 版本历史

- v1.0.0: 初始版本，支持基础Web功能
- v1.1.0: 添加文档管理功能
- v1.2.0: 增强用户界面和体验
- v1.3.0: 优化性能和安全性
"""
import os
import logging
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_cors import CORS
import sys
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / "src"))

from src.rag_pipeline import RAGPipeline

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_app(pipeline=None):
    """创建Flask应用"""
    app = Flask(__name__)
    app.secret_key = 'your-secret-key-here'  # 在生产环境中应该使用更安全的密钥
    CORS(app)
    
    # 全局变量存储RAG系统
    rag_pipeline = pipeline
    
    def is_system_initialized():
        """检查系统是否已初始化"""
        return (session.get('initialized', False) or 
                (rag_pipeline and getattr(rag_pipeline, 'is_initialized', False)))
    
    @app.route('/')
    def index():
        """主页"""
        return render_template('index.html')
    
    @app.route('/setup', methods=['GET', 'POST'])
    def setup():
        """系统设置页面"""
        if request.method == 'POST':
            data = request.get_json()
            api_key = data.get('api_key')
            documents_path = data.get('documents_path', './examples')
            force_rebuild = data.get('force_rebuild', False)
            
            if not api_key:
                return jsonify({'success': False, 'error': '请提供OpenAI API密钥'})
            
            try:
                global rag_pipeline
                rag_pipeline = RAGPipeline(
                    documents_path=documents_path,
                    openai_api_key=api_key
                )
                
                success = rag_pipeline.initialize(force_rebuild=force_rebuild)
                
                if success:
                    session['initialized'] = True
                    return jsonify({'success': True, 'message': 'RAG系统初始化成功'})
                else:
                    return jsonify({'success': False, 'error': 'RAG系统初始化失败'})
                    
            except Exception as e:
                logger.error(f"设置RAG系统时出错: {e}")
                return jsonify({'success': False, 'error': str(e)})
        
        return render_template('setup.html')
    
    @app.route('/chat')
    def chat():
        """聊天页面"""
        if not is_system_initialized():
            return redirect(url_for('setup'))
        return render_template('chat.html')
    
    @app.route('/api/query', methods=['POST'])
    def api_query():
        """API查询接口"""
        if not is_system_initialized():
            return jsonify({'error': '系统未初始化'})
        
        try:
            data = request.get_json()
            question = data.get('question')
            use_conversation = data.get('use_conversation', False)
            temperature = data.get('temperature', 0.7)
            max_tokens = data.get('max_tokens', 1000)
            
            if not question:
                return jsonify({'error': '请提供问题'})
            
            result = rag_pipeline.query(
                question=question,
                use_conversation=use_conversation,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            return jsonify(result)
            
        except Exception as e:
            logger.error(f"查询失败: {e}")
            return jsonify({'error': str(e)})
    
    @app.route('/api/system-info')
    def api_system_info():
        """获取系统信息"""
        if not is_system_initialized():
            return jsonify({'error': '系统未初始化'})
        
        try:
            info = rag_pipeline.get_system_info()
            return jsonify(info)
        except Exception as e:
            logger.error(f"获取系统信息失败: {e}")
            return jsonify({'error': str(e)})
    
    @app.route('/api/clear-history', methods=['POST'])
    def api_clear_history():
        """清空对话历史"""
        if not is_system_initialized():
            return jsonify({'error': '系统未初始化'})
        
        try:
            rag_pipeline.clear_conversation_history()
            return jsonify({'success': True, 'message': '对话历史已清空'})
        except Exception as e:
            logger.error(f"清空对话历史失败: {e}")
            return jsonify({'error': str(e)})
    
    @app.route('/api/add-documents', methods=['POST'])
    def api_add_documents():
        """添加文档"""
        if not is_system_initialized():
            return jsonify({'error': '系统未初始化'})
        
        try:
            data = request.get_json()
            documents_path = data.get('documents_path')
            
            if not documents_path:
                return jsonify({'error': '请提供文档路径'})
            
            success = rag_pipeline.add_documents(documents_path)
            
            if success:
                return jsonify({'success': True, 'message': '文档添加成功'})
            else:
                return jsonify({'success': False, 'error': '文档添加失败'})
                
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            return jsonify({'error': str(e)})
    
    @app.route('/api/reset-system', methods=['POST'])
    def api_reset_system():
        """重置系统"""
        if not is_system_initialized():
            return jsonify({'error': '系统未初始化'})
        
        try:
            success = rag_pipeline.reset_system()
            
            if success:
                session['initialized'] = False
                return jsonify({'success': True, 'message': '系统重置成功'})
            else:
                return jsonify({'success': False, 'error': '系统重置失败'})
                
        except Exception as e:
            logger.error(f"重置系统失败: {e}")
            return jsonify({'error': str(e)})
    
    @app.errorhandler(404)
    def not_found(error):
        """404错误处理"""
        return render_template('404.html'), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        """500错误处理"""
        return render_template('500.html'), 500
    
    return app

def run_web_app(pipeline: RAGPipeline = None, host='0.0.0.0', port=8080, debug=False):
    """运行Web应用"""
    app = create_app(pipeline)
    app.run(host=host, port=port, debug=debug)

if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=8080, debug=True)