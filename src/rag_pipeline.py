"""
RAG主流程模块 (RAG Pipeline Module)

本模块是RAG系统的核心协调器，负责整合文档处理、向量存储、检索和生成等各个组件，
提供完整的检索增强生成(RAG)功能。

## 主要功能

### 1. 端到端RAG流程
- **文档处理**: 自动加载和处理各种格式的文档
- **向量化存储**: 将文档转换为向量并存储到向量数据库
- **智能检索**: 根据用户查询检索相关文档片段
- **内容生成**: 基于检索到的文档生成回答
- **上下文管理**: 维护对话历史和上下文信息

### 2. 多种检索策略
- **基础检索**: 使用DocumentRetriever进行标准向量检索
- **混合检索**: 结合语义检索和关键词匹配的HybridRetriever
- **上下文检索**: 考虑对话历史的ContextualRetriever
- **可配置参数**: 支持top_k、相似度阈值等参数调整

### 3. 灵活的LLM集成
- **OpenAI集成**: 支持GPT-3.5、GPT-4等模型
- **自定义提示**: 可配置的提示模板和参数
- **流式输出**: 支持实时流式响应
- **错误处理**: 完善的API调用错误处理

### 4. 系统管理功能
- **初始化管理**: 自动检测和初始化各个组件
- **状态监控**: 实时监控系统运行状态
- **配置管理**: 统一的配置参数管理
- **日志记录**: 详细的操作日志和错误记录

## 核心类

### RAGPipeline
主要的RAG流程类，提供完整的RAG功能。

### RAGManager
RAG管理器，提供高级的RAG系统管理功能。

## 使用示例

```python
# 创建RAG管理器
rag_manager = RAGManager()

# 快速设置RAG系统
success = rag_manager.quick_setup(
    documents_path="./documents",
    openai_api_key="your_api_key",
    force_rebuild=True
)

if success:
    # 获取RAG流程实例
    pipeline = rag_manager.get_pipeline()
    
    # 查询RAG系统
    result = pipeline.query("什么是人工智能？")
    print(f"回答: {result['answer']}")
    print(f"来源: {result['sources']}")
```

## 技术特性

- **模块化设计**: 各组件独立，易于维护和扩展
- **错误恢复**: 完善的错误处理和恢复机制
- **性能优化**: 支持批量处理和缓存机制
- **可配置性**: 丰富的配置选项和参数调整
- **可扩展性**: 易于添加新的检索策略和LLM模型

## 依赖要求

- **必需**: openai, chromadb, sentence-transformers
- **可选**: langchain, python-docx, beautifulsoup4
- **配置**: 需要有效的OpenAI API密钥

## 配置选项

- `documents_path`: 文档存储路径
- `vector_db_path`: 向量数据库路径
- `openai_api_key`: OpenAI API密钥
- `openai_model`: OpenAI模型名称
- `chunk_size`: 文档分块大小
- `top_k_results`: 检索结果数量
- `temperature`: LLM生成温度

## 版本历史

- v1.0.0: 初始版本，支持基础RAG功能
- v1.1.0: 添加多种检索策略
- v1.2.0: 增强错误处理和状态管理
- v1.3.0: 添加对话管理和上下文功能
"""
import logging
from typing import List, Dict, Any, Optional
import os
from pathlib import Path

from .document_loader import DocumentProcessor
from .vector_store import VectorStore
from .retriever import DocumentRetriever, HybridRetriever, ContextualRetriever
from .llm_client import OpenAIClient, RAGGenerator, ConversationManager
from config.settings import settings

logger = logging.getLogger(__name__)

class RAGPipeline:
    """RAG主流程"""
    
    def __init__(self, 
                 documents_path: Optional[str] = None,
                 vector_db_path: Optional[str] = None,
                 openai_api_key: Optional[str] = None,
                 openai_model: Optional[str] = None):
        
        # 使用配置或传入参数
        self.documents_path = documents_path or settings.documents_path
        self.vector_db_path = vector_db_path or settings.vector_db_path
        self.openai_api_key = openai_api_key or settings.openai_api_key
        self.openai_model = openai_model or settings.openai_model
        
        # 初始化组件
        self._init_components()
        
        # 初始化状态
        self.is_initialized = False
    
    def _init_components(self):
        """初始化所有组件"""
        try:
            # 文档处理器
            self.doc_processor = DocumentProcessor(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap
            )
            
            # 向量存储
            self.vector_store = VectorStore(
                vector_db_path=self.vector_db_path,
                embedding_model=settings.embedding_model
            )
            
            # 检索器
            self.retriever = DocumentRetriever(
                vector_store=self.vector_store,
                top_k=settings.top_k_results
            )
            
            # OpenAI客户端
            self.openai_client = OpenAIClient(
                api_key=self.openai_api_key,
                model=self.openai_model
            )
            
            # RAG生成器
            self.rag_generator = RAGGenerator(self.openai_client)
            
            # 对话管理器
            self.conversation_manager = ConversationManager(self.openai_client)
            
            logger.info("RAG组件初始化完成")
            
        except Exception as e:
            logger.error(f"初始化RAG组件失败: {e}")
            raise
    
    def initialize(self, force_rebuild: bool = False) -> bool:
        """初始化RAG系统"""
        try:
            # 检查是否需要重建向量数据库
            if force_rebuild or not self._is_vector_db_populated():
                logger.info("开始构建向量数据库...")
                success = self._build_vector_database()
                if not success:
                    return False
            
            self.is_initialized = True
            logger.info("RAG系统初始化完成")
            return True
            
        except Exception as e:
            logger.error(f"RAG系统初始化失败: {e}")
            return False
    
    def _is_vector_db_populated(self) -> bool:
        """检查向量数据库是否已填充"""
        try:
            info = self.vector_store.get_collection_info()
            return info.get("document_count", 0) > 0
        except:
            return False
    
    def _build_vector_database(self) -> bool:
        """构建向量数据库"""
        try:
            # 处理文档
            documents = self.doc_processor.process_documents(self.documents_path)
            
            if not documents:
                logger.warning("没有找到可处理的文档")
                return False
            
            # 添加到向量数据库
            success = self.vector_store.add_documents(documents)
            
            if success:
                # 打印统计信息
                stats = self.doc_processor.get_document_stats(documents)
                logger.info(f"向量数据库构建完成: {stats}")
            
            return success
            
        except Exception as e:
            logger.error(f"构建向量数据库失败: {e}")
            return False
    
    def query(self, 
              question: str, 
              use_conversation: bool = False,
              temperature: float = None,
              max_tokens: int = None) -> Dict[str, Any]:
        """查询RAG系统"""
        if not self.is_initialized:
            logger.error("RAG系统未初始化")
            return {"error": "RAG系统未初始化"}
        
        try:
            # 设置参数
            temp = temperature if temperature is not None else settings.temperature
            tokens = max_tokens if max_tokens is not None else settings.max_tokens
            
            if use_conversation:
                # 使用对话模式
                answer = self.conversation_manager.generate_conversational_response(
                    query=question,
                    temperature=temp,
                    max_tokens=tokens
                )
                
                return {
                    "answer": answer,
                    "mode": "conversation",
                    "sources": [],
                    "conversation_history": self.conversation_manager.get_history()
                }
            else:
                # 使用RAG模式
                # 检索相关文档
                retrieved_docs = self.retriever.retrieve_documents(question)
                
                if not retrieved_docs:
                    return {
                        "answer": "抱歉，没有找到与您的问题相关的文档。",
                        "mode": "rag",
                        "sources": [],
                        "num_documents": 0
                    }
                
                # 生成答案
                result = self.rag_generator.generate_answer(
                    query=question,
                    retrieved_docs=retrieved_docs,
                    temperature=temp,
                    max_tokens=tokens
                )
                
                return {
                    "answer": result["answer"],
                    "mode": "rag",
                    "sources": result["sources"],
                    "num_documents": result["num_documents"],
                    "context_length": result["context_length"]
                }
                
        except Exception as e:
            logger.error(f"查询失败: {e}")
            return {"error": f"查询失败: {str(e)}"}
    
    def add_documents(self, documents_path: str) -> bool:
        """添加新文档到系统"""
        try:
            # 处理新文档
            documents = self.doc_processor.process_documents(documents_path)
            
            if not documents:
                logger.warning("没有找到可处理的新文档")
                return False
            
            # 添加到向量数据库
            success = self.vector_store.add_documents(documents)
            
            if success:
                stats = self.doc_processor.get_document_stats(documents)
                logger.info(f"成功添加文档: {stats}")
            
            return success
            
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            return False
    
    def get_system_info(self) -> Dict[str, Any]:
        """获取系统信息"""
        try:
            vector_info = self.vector_store.get_collection_info()
            
            return {
                "is_initialized": self.is_initialized,
                "documents_path": self.documents_path,
                "vector_db_path": self.vector_db_path,
                "openai_model": self.openai_model,
                "vector_store": vector_info,
                "settings": {
                    "chunk_size": settings.chunk_size,
                    "chunk_overlap": settings.chunk_overlap,
                    "top_k_results": settings.top_k_results,
                    "temperature": settings.temperature,
                    "max_tokens": settings.max_tokens
                }
            }
        except Exception as e:
            logger.error(f"获取系统信息失败: {e}")
            return {"error": str(e)}
    
    def reset_system(self) -> bool:
        """重置系统"""
        try:
            # 重置向量数据库
            self.vector_store.reset_collection()
            
            # 清空对话历史
            self.conversation_manager.clear_history()
            
            # 重新初始化
            self.is_initialized = False
            
            logger.info("系统重置完成")
            return True
            
        except Exception as e:
            logger.error(f"重置系统失败: {e}")
            return False
    
    def clear_conversation_history(self):
        """清空对话历史"""
        self.conversation_manager.clear_history()
        logger.info("对话历史已清空")

class RAGManager:
    """RAG管理器 - 高级接口"""
    
    def __init__(self):
        self.pipeline = None
    
    def create_pipeline(self, **kwargs) -> RAGPipeline:
        """创建RAG流程"""
        self.pipeline = RAGPipeline(**kwargs)
        return self.pipeline
    
    def get_pipeline(self) -> Optional[RAGPipeline]:
        """获取当前流程"""
        return self.pipeline
    
    def quick_setup(self, 
                   documents_path: str,
                   openai_api_key: str,
                   force_rebuild: bool = False) -> bool:
        """快速设置RAG系统"""
        try:
            # 创建流程
            self.pipeline = RAGPipeline(
                documents_path=documents_path,
                openai_api_key=openai_api_key
            )
            
            # 初始化
            return self.pipeline.initialize(force_rebuild=force_rebuild)
            
        except Exception as e:
            logger.error(f"快速设置失败: {e}")
            return False
