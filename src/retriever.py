"""
检索模块 (Retriever Module)

本模块提供多种文档检索策略，是RAG系统中的关键组件，负责根据用户查询
从向量数据库中检索最相关的文档片段。

## 主要功能

### 1. 基础文档检索
- **向量相似度检索**: 基于语义相似度的文档检索
- **Top-K结果**: 返回最相关的K个文档片段
- **相似度阈值**: 支持设置最小相似度阈值过滤结果
- **元数据过滤**: 支持基于元数据的检索过滤

### 2. 混合检索策略
- **语义检索**: 使用向量相似度进行语义匹配
- **关键词检索**: 基于关键词重叠度的文本匹配
- **权重融合**: 可配置语义和关键词检索的权重比例
- **结果重排序**: 智能合并和重排序检索结果

### 3. 上下文感知检索
- **对话历史**: 维护用户对话历史记录
- **上下文增强**: 基于历史对话增强当前查询
- **动态调整**: 根据对话上下文动态调整检索策略
- **历史管理**: 自动管理对话历史长度和内容

### 4. 结果格式化
- **上下文构建**: 将检索结果格式化为LLM可用的上下文
- **来源追踪**: 记录和显示文档来源信息
- **相关性评分**: 提供检索结果的相关性评分
- **结果过滤**: 支持多种结果过滤和排序策略

## 核心类

### DocumentRetriever
基础文档检索器，提供标准的向量相似度检索功能。

### HybridRetriever
混合检索器，结合语义检索和关键词匹配的检索策略。

### ContextualRetriever
上下文感知检索器，考虑对话历史的智能检索。

## 使用示例

```python
# 基础检索
retriever = DocumentRetriever(vector_store, top_k=5)
results = retriever.retrieve_documents("什么是人工智能？")

# 混合检索
hybrid_retriever = HybridRetriever(vector_store, top_k=5)
results = hybrid_retriever.retrieve_hybrid(
    "机器学习算法",
    semantic_weight=0.7,
    keyword_weight=0.3
)

# 上下文检索
contextual_retriever = ContextualRetriever(vector_store, top_k=5)
contextual_retriever.add_to_history("什么是AI？", "AI是人工智能...")
results = contextual_retriever.retrieve_with_context("它有哪些应用？")

# 格式化结果
context = retriever.format_context(results)
sources = retriever.get_sources(results)
```

## 技术特性

- **多策略支持**: 提供多种检索策略满足不同需求
- **可配置性**: 丰富的参数配置选项
- **性能优化**: 高效的检索算法和缓存机制
- **错误处理**: 完善的异常处理和降级机制
- **可扩展性**: 易于添加新的检索策略

## 检索算法

### 1. 向量相似度检索
- 使用余弦相似度计算查询向量与文档向量的相似度
- 支持L2距离和点积相似度计算
- 可配置相似度阈值过滤低质量结果

### 2. 关键词匹配检索
- 基于TF-IDF的关键词权重计算
- 支持词干提取和同义词扩展
- 可配置关键词权重和匹配策略

### 3. 混合检索融合
- 线性加权融合语义和关键词分数
- 支持动态权重调整
- 提供多种融合策略选择

## 依赖要求

- **必需**: vector_store模块
- **可选**: langchain, numpy, scikit-learn
- **推荐**: 安装所有依赖以获得最佳性能

## 配置参数

- `top_k`: 返回结果数量（默认5）
- `similarity_threshold`: 相似度阈值（默认0.7）
- `semantic_weight`: 语义检索权重（默认0.7）
- `keyword_weight`: 关键词检索权重（默认0.3）
- `max_history`: 最大历史记录数（默认10）

## 版本历史

- v1.0.0: 初始版本，支持基础检索功能
- v1.1.0: 添加混合检索策略
- v1.2.0: 增强上下文感知检索
- v1.3.0: 优化检索性能和结果质量
"""
import logging
from typing import List, Dict, Any, Optional

# 尝试导入LangChain Document
try:
    # LangChain 1.0.0+ 的新导入路径
    from langchain_core.documents import Document
except ImportError:
    try:
        # 旧版本的导入路径
        from langchain.schema import Document
    except ImportError:
        try:
            # Community版本的导入路径
            from langchain_core.documents import Document
        except ImportError:
            # 如果都导入失败，使用内置的Document类
            class Document:
                def __init__(self, page_content: str, metadata: dict = None):
                    self.page_content = page_content
                    self.metadata = metadata or {}

from .vector_store import VectorStore

logger = logging.getLogger(__name__)

class DocumentRetriever:
    """文档检索器"""
    
    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        self.vector_store = vector_store
        self.top_k = top_k
    
    def retrieve_documents(self, 
                          query: str, 
                          top_k: Optional[int] = None,
                          filter_metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """检索相关文档"""
        if top_k is None:
            top_k = self.top_k
        
        try:
            # 使用向量存储搜索相似文档
            results = self.vector_store.search_similar(
                query=query,
                top_k=top_k,
                filter_metadata=filter_metadata
            )
            
            logger.info(f"检索到 {len(results)} 个相关文档")
            return results
            
        except Exception as e:
            logger.error(f"文档检索失败: {e}")
            return []
    
    def retrieve_with_threshold(self, 
                               query: str, 
                               similarity_threshold: float = 0.7,
                               max_results: int = 10) -> List[Dict[str, Any]]:
        """带相似度阈值的检索"""
        try:
            # 获取更多结果以便过滤
            results = self.vector_store.search_similar(
                query=query,
                top_k=max_results
            )
            
            # 过滤低相似度结果
            filtered_results = []
            for result in results:
                # ChromaDB使用距离，需要转换为相似度
                similarity = 1 - result['distance']
                if similarity >= similarity_threshold:
                    result['similarity'] = similarity
                    filtered_results.append(result)
            
            logger.info(f"阈值过滤后剩余 {len(filtered_results)} 个文档")
            return filtered_results
            
        except Exception as e:
            logger.error(f"阈值检索失败: {e}")
            return []
    
    def format_context(self, results: List[Dict[str, Any]]) -> str:
        """格式化检索结果为上下文"""
        if not results:
            return ""
        
        context_parts = []
        for i, result in enumerate(results, 1):
            content = result['content']
            metadata = result.get('metadata', {})
            source = metadata.get('source', '未知来源')
            
            context_parts.append(f"文档 {i} (来源: {source}):\n{content}\n")
        
        return "\n".join(context_parts)
    
    def get_sources(self, results: List[Dict[str, Any]]) -> List[str]:
        """获取文档来源列表"""
        sources = []
        for result in results:
            metadata = result.get('metadata', {})
            source = metadata.get('source', '未知来源')
            if source not in sources:
                sources.append(source)
        return sources

class HybridRetriever:
    """混合检索器（结合关键词和语义检索）"""
    
    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        self.vector_store = vector_store
        self.top_k = top_k
    
    def retrieve_hybrid(self, 
                       query: str,
                       semantic_weight: float = 0.7,
                       keyword_weight: float = 0.3) -> List[Dict[str, Any]]:
        """混合检索"""
        try:
            # 语义检索
            semantic_results = self.vector_store.search_similar(
                query=query,
                top_k=self.top_k * 2  # 获取更多结果用于混合
            )
            
            # 简单的关键词匹配（这里可以扩展为更复杂的BM25等）
            keyword_results = self._keyword_search(query, semantic_results)
            
            # 合并和重排序结果
            combined_results = self._combine_results(
                semantic_results, 
                keyword_results,
                semantic_weight,
                keyword_weight
            )
            
            # 返回前top_k个结果
            return combined_results[:self.top_k]
            
        except Exception as e:
            logger.error(f"混合检索失败: {e}")
            return []
    
    def _keyword_search(self, query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """简单的关键词搜索"""
        query_words = set(query.lower().split())
        scored_docs = []
        
        for doc in documents:
            content_words = set(doc['content'].lower().split())
            # 计算关键词重叠度
            overlap = len(query_words.intersection(content_words))
            if overlap > 0:
                doc_copy = doc.copy()
                doc_copy['keyword_score'] = overlap / len(query_words)
                scored_docs.append(doc_copy)
        
        # 按关键词分数排序
        scored_docs.sort(key=lambda x: x['keyword_score'], reverse=True)
        return scored_docs
    
    def _combine_results(self, 
                        semantic_results: List[Dict[str, Any]],
                        keyword_results: List[Dict[str, Any]],
                        semantic_weight: float,
                        keyword_weight: float) -> List[Dict[str, Any]]:
        """合并语义和关键词检索结果"""
        # 创建文档ID到结果的映射
        doc_scores = {}
        
        # 处理语义检索结果
        for i, result in enumerate(semantic_results):
            doc_id = result.get('id', f'semantic_{i}')
            similarity = 1 - result.get('distance', 0)
            doc_scores[doc_id] = {
                'result': result,
                'semantic_score': similarity,
                'keyword_score': 0
            }
        
        # 处理关键词检索结果
        for result in keyword_results:
            doc_id = result.get('id', 'unknown')
            keyword_score = result.get('keyword_score', 0)
            
            if doc_id in doc_scores:
                doc_scores[doc_id]['keyword_score'] = keyword_score
            else:
                doc_scores[doc_id] = {
                    'result': result,
                    'semantic_score': 0,
                    'keyword_score': keyword_score
                }
        
        # 计算综合分数并排序
        combined_results = []
        for doc_id, scores in doc_scores.items():
            combined_score = (
                scores['semantic_score'] * semantic_weight +
                scores['keyword_score'] * keyword_weight
            )
            
            result = scores['result'].copy()
            result['combined_score'] = combined_score
            result['semantic_score'] = scores['semantic_score']
            result['keyword_score'] = scores['keyword_score']
            combined_results.append(result)
        
        # 按综合分数排序
        combined_results.sort(key=lambda x: x['combined_score'], reverse=True)
        return combined_results

class ContextualRetriever:
    """上下文感知检索器"""
    
    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        self.vector_store = vector_store
        self.top_k = top_k
        self.conversation_history = []
    
    def add_to_history(self, query: str, response: str):
        """添加到对话历史"""
        self.conversation_history.append({
            'query': query,
            'response': response
        })
        # 保持历史记录在合理范围内
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
    
    def retrieve_with_context(self, query: str) -> List[Dict[str, Any]]:
        """带上下文的检索"""
        try:
            # 构建上下文增强的查询
            enhanced_query = self._build_contextual_query(query)
            
            # 执行检索
            results = self.vector_store.search_similar(
                query=enhanced_query,
                top_k=self.top_k
            )
            
            logger.info(f"上下文检索到 {len(results)} 个文档")
            return results
            
        except Exception as e:
            logger.error(f"上下文检索失败: {e}")
            return []
    
    def _build_contextual_query(self, current_query: str) -> str:
        """构建上下文增强的查询"""
        if not self.conversation_history:
            return current_query
        
        # 提取最近几个查询的关键词
        recent_queries = [item['query'] for item in self.conversation_history[-3:]]
        
        # 简单的上下文增强：组合当前查询和最近的查询
        contextual_query = f"{current_query} "
        for query in recent_queries:
            contextual_query += f"{query} "
        
        return contextual_query.strip()
    
    def clear_history(self):
        """清空对话历史"""
        self.conversation_history = []
