"""
RAG系统核心模块包 (RAG System Core Package)

本包包含RAG系统的所有核心功能模块，提供完整的检索增强生成功能。

## 模块组成

### 核心功能模块
- `document_loader`: 文档加载和预处理模块
- `vector_store`: 向量存储和检索模块
- `retriever`: 文档检索策略模块
- `llm_client`: OpenAI LLM集成模块
- `rag_pipeline`: RAG主流程协调模块

## 快速开始

```python
from src.rag_pipeline import RAGManager

# 创建RAG管理器
rag_manager = RAGManager()

# 快速设置
success = rag_manager.quick_setup(
    documents_path="./documents",
    openai_api_key="your_api_key"
)

if success:
    pipeline = rag_manager.get_pipeline()
    result = pipeline.query("什么是人工智能？")
    print(result['answer'])
```

## 版本信息
- 版本: 1.3.0
- 作者: RAG System Team
- 许可证: MIT
"""
