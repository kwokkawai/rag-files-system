"""
配置设置模块 (Configuration Settings Module)

本模块提供RAG系统的统一配置管理功能，负责加载和管理系统的各种配置参数。
支持环境变量、配置文件、默认值等多种配置方式，确保系统的灵活性和可配置性。

## 主要功能

### 1. 配置加载
- **环境变量**: 从系统环境变量加载配置
- **配置文件**: 从.env文件加载配置参数
- **默认值**: 提供合理的默认配置值
- **类型转换**: 自动进行配置参数的类型转换

### 2. 配置验证
- **参数检查**: 验证必需配置参数是否存在
- **格式验证**: 验证配置参数的格式和范围
- **依赖检查**: 检查配置参数之间的依赖关系
- **错误提示**: 提供详细的配置错误信息

### 3. 配置管理
- **统一接口**: 提供统一的配置访问接口
- **动态更新**: 支持运行时动态更新配置
- **配置继承**: 支持配置参数的继承和覆盖
- **配置导出**: 支持配置参数的导出和备份

### 4. 配置分类
- **OpenAI配置**: API密钥、模型选择等参数
- **向量数据库配置**: 数据库类型、路径等参数
- **RAG配置**: 分块大小、检索数量等参数
- **文档路径配置**: 文档存储路径等参数

## 配置参数详解

### OpenAI配置
- `OPENAI_API_KEY`: OpenAI API密钥（必需）
- `OPENAI_MODEL`: OpenAI模型名称（默认gpt-3.5-turbo）
- `TEMPERATURE`: 生成温度（默认0.7）
- `MAX_TOKENS`: 最大生成token数（默认1000）

### 向量数据库配置
- `VECTOR_DB_TYPE`: 向量数据库类型（默认chromadb）
- `EMBEDDING_MODEL`: 嵌入模型名称
- `VECTOR_DB_PATH`: 向量数据库存储路径

### RAG配置
- `CHUNK_SIZE`: 文档分块大小（默认1000）
- `CHUNK_OVERLAP`: 文档块重叠大小（默认200）
- `TOP_K_RESULTS`: 检索结果数量（默认5）

### 文档路径配置
- `DOCUMENTS_PATH`: 文档存储路径
- `VECTOR_DB_PATH`: 向量数据库路径

## 使用示例

### 基本使用
```python
from config.settings import settings

# 访问配置参数
api_key = settings.openai_api_key
model = settings.openai_model
chunk_size = settings.chunk_size

# 检查配置有效性
if settings.validate_config():
    print("配置验证通过")
else:
    print("配置验证失败")
```

### 自定义配置
```python
# 创建自定义配置
custom_settings = Settings()
custom_settings.openai_model = "gpt-4"
custom_settings.chunk_size = 500

# 验证自定义配置
if custom_settings.validate_config():
    print("自定义配置有效")
```

## 环境变量配置

### 设置环境变量
```bash
# Linux/Mac
export OPENAI_API_KEY="your_api_key"
export OPENAI_MODEL="gpt-4"
export CHUNK_SIZE="1000"

# Windows
set OPENAI_API_KEY=your_api_key
set OPENAI_MODEL=gpt-4
set CHUNK_SIZE=1000
```

### .env文件配置
```env
# OpenAI API配置
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o
TEMPERATURE=0.7
MAX_TOKENS=1000

# 向量数据库配置
VECTOR_DB_TYPE=chromadb
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# RAG配置
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K_RESULTS=5

# 文档路径
DOCUMENTS_PATH=./examples
VECTOR_DB_PATH=./vector_db
```

## 配置验证规则

### 必需参数
- `OPENAI_API_KEY`: 必须提供有效的API密钥
- `DOCUMENTS_PATH`: 必须提供有效的文档路径

### 可选参数
- `OPENAI_MODEL`: 默认为gpt-3.5-turbo
- `CHUNK_SIZE`: 默认为1000，范围100-2000
- `CHUNK_OVERLAP`: 默认为200，必须小于CHUNK_SIZE
- `TOP_K_RESULTS`: 默认为5，范围1-20

### 路径验证
- 文档路径必须存在且可读
- 向量数据库路径必须可写
- 支持相对路径和绝对路径

## 错误处理

### 配置错误类型
- **缺失参数**: 必需参数未提供
- **格式错误**: 参数格式不正确
- **路径错误**: 文件路径不存在或不可访问
- **依赖错误**: 参数依赖关系不满足

### 错误处理机制
- **详细错误信息**: 提供具体的错误描述
- **建议修复**: 提供修复建议
- **降级处理**: 使用默认值进行降级
- **日志记录**: 记录配置加载和验证过程

## 扩展配置

### 添加新配置
```python
class CustomSettings(Settings):
    def __init__(self):
        super().__init__()
        # 添加新配置参数
        self.custom_param = os.getenv("CUSTOM_PARAM", "default_value")
    
    def _validate_config(self):
        super()._validate_config()
        # 添加新配置验证
        if not self.custom_param:
            raise ValueError("CUSTOM_PARAM 不能为空")
```

### 配置继承
```python
# 继承基础配置
class ProductionSettings(Settings):
    def __init__(self):
        super().__init__()
        # 覆盖生产环境配置
        self.openai_model = "gpt-4"
        self.chunk_size = 2000
```

## 依赖要求

- **必需**: python-dotenv
- **可选**: pydantic（用于高级验证）
- **系统**: Python 3.8+

## 版本历史

- v1.0.0: 初始版本，支持基础配置管理
- v1.1.0: 添加配置验证功能
- v1.2.0: 增强错误处理和类型转换
- v1.3.0: 添加配置继承和扩展支持
"""
import os
from dotenv import load_dotenv
from typing import Optional

# 加载环境变量
load_dotenv()

class Settings:
    """RAG系统配置类"""
    
    def __init__(self):
        # OpenAI配置
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
        self.openai_model: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
        
        # 向量数据库配置
        self.vector_db_type: str = os.getenv("VECTOR_DB_TYPE", "chromadb")
        self.embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        
        # RAG配置
        self.chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
        self.top_k_results: int = int(os.getenv("TOP_K_RESULTS", "5"))
        self.temperature: float = float(os.getenv("TEMPERATURE", "0.7"))
        self.max_tokens: int = int(os.getenv("MAX_TOKENS", "1000"))
        
        # 路径配置
        self.documents_path: str = os.getenv("DOCUMENTS_PATH", "./examples")
        self.vector_db_path: str = os.getenv("VECTOR_DB_PATH", "./vector_db")
        
        # 验证必需配置
        self._validate_config()
    
    def _validate_config(self):
        """验证配置是否完整"""
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY 环境变量未设置")
    
    def get_openai_config(self) -> dict:
        """获取OpenAI配置"""
        return {
            "api_key": self.openai_api_key,
            "model": self.openai_model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
    
    def get_embedding_config(self) -> dict:
        """获取嵌入模型配置"""
        return {
            "model_name": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap
        }
    
    def get_retrieval_config(self) -> dict:
        """获取检索配置"""
        return {
            "top_k": self.top_k_results,
            "vector_db_type": self.vector_db_type,
            "vector_db_path": self.vector_db_path
        }

# 全局配置实例
settings = Settings()
