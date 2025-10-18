"""
配置管理包 (Configuration Package)

本包提供RAG系统的配置管理功能，包括环境变量加载、配置验证和参数管理。

## 模块组成

### 配置模块
- `settings`: 系统配置设置模块

## 使用示例

```python
from config.settings import settings

# 访问配置参数
api_key = settings.openai_api_key
model = settings.openai_model

# 验证配置
if settings.validate_config():
    print("配置验证通过")
```

## 版本信息
- 版本: 1.3.0
- 作者: RAG System Team
- 许可证: MIT
"""
