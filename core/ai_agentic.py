"""AI Agent for question answering using Ollama integration - Fixed with robust initialization."""

import logging
from typing import Any, Dict, List, Optional, Tuple
import time
import numpy as np

from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun

from config import config

logger = logging.getLogger(__name__)

def convert_numpy_types(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj

class DocumentAIAgent:
    """Main AI Agent for document-based question answering."""
    
    def __init__(self):
        """Initialize the AI agent with document processor and language model."""
        # Initialize all attributes first to prevent AttributeError
        self.document_processor = None
        self.llm = None
        self.initialization_error = None
        self._initialized = False
        
        try:
            logger.info("🔄 Initializing DocumentAIAgent...")
            
            # Initialize document processor
            logger.info("📄 Creating document processor...")
            self._init_document_processor()
            
            # Initialize LLM
            logger.info("🤖 Creating Ollama LLM...")
            self._init_llm()
            
            # Setup prompts
            logger.info("📝 Setting up prompts...")
            self._setup_qa_prompts()
            
            self._initialized = True
            logger.info("✅ DocumentAIAgent initialized successfully")
            
        except Exception as e:
            self.initialization_error = str(e)
            logger.error(f"❌ Error initializing DocumentAIAgent: {e}")
            logger.warning("⚠ Agent running in degraded mode")
    
    def _init_document_processor(self):
        """Initialize document processor with error handling."""
        try:
            from core.document_processor import DocumentProcessor
            self.document_processor = DocumentProcessor()
            logger.info("✅ Document processor initialized")
        except Exception as e:
            logger.error(f"❌ Failed to initialize document processor: {e}")
            self.document_processor = None
            raise
    
    def _init_llm(self):
        """Initialize LLM with error handling."""
        try:
            from core.ollama_llm import create_ollama_llm
            self.llm = create_ollama_llm()
            logger.info("✅ LLM initialized")
        except Exception as e:
            logger.error(f"❌ Failed to initialize LLM: {e}")
            self.llm = None
            raise
    
    def is_ready(self) -> bool:
        """Check if the AI agent is ready to handle requests."""
        try:
            # Check if initialization completed successfully
            if not self._initialized:
                logger.debug("Agent not initialized")
                return False
            
            # Check if document processor exists and is ready
            if not hasattr(self, 'document_processor') or self.document_processor is None:
                logger.debug("Document processor not available")
                return False
            
            if not self.document_processor.is_ready():
                logger.debug("Document processor not ready")
                return False
            
            # Check if LLM exists
            if not hasattr(self, 'llm') or self.llm is None:
                logger.debug("LLM not available")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error checking readiness: {e}")
            return False
    
    def get_initialization_status(self) -> Dict[str, Any]:
        """Get detailed initialization status for debugging."""
        status = {
            "initialized": self._initialized,
            "has_document_processor": hasattr(self, 'document_processor') and self.document_processor is not None,
            "has_llm": hasattr(self, 'llm') and self.llm is not None,
            "error": self.initialization_error
        }
        
        if hasattr(self, 'document_processor') and self.document_processor is not None:
            try:
                status["document_processor_ready"] = self.document_processor.is_ready()
            except Exception as e:
                status["document_processor_error"] = str(e)
        
        return status
    
    def _setup_qa_prompts(self):
        """Set up the QA prompt templates."""
        # Custom prompt template for better responses
        self.prompt = PromptTemplate(
            template="""Use the following pieces of context to answer the question. If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}

Answer: Let me help you with that based on the documents. """,
            input_variables=["context", "question"]
        )
        
        # Summary prompt for document analysis
        self.summary_prompt = PromptTemplate(
            template="""Please provide a comprehensive summary of the following documents:
            
{context}

Summary:""",
            input_variables=["context"]
        )
    
    def process_documents(self, file_paths: List[str]) -> Dict:
        """Process multiple documents."""
        from pathlib import Path
        
        # Check if components are ready
        if not self.is_ready():
            logger.error("❌ DocumentAIAgent not ready - missing components")
            return {
                'successful': [],
                'failed': file_paths,
                'total_chunks': 0,
                'error': f'Agent not properly initialized: {self.initialization_error}'
            }
        
        try:
            path_objects = [Path(fp) for fp in file_paths]
            result = self.document_processor.process_multiple_documents(path_objects)
            logger.info(f"📊 Processed {len(result.get('successful', []))} documents successfully")
            
            # Convert numpy types to ensure JSON serialization
            result = convert_numpy_types(result)
            return result
        except Exception as e:
            logger.error(f"❌ Error processing documents: {e}")
            return {
                'successful': [],
                'failed': file_paths,
                'total_chunks': 0,
                'error': str(e)
            }
    
    def _calculate_confidence(self, retrieved_docs: List[Tuple[Document, float]]) -> float:
        """Calculate confidence score based on retrieval scores."""
        if not retrieved_docs:
            return 0.0
        
        # Use the best similarity score as base confidence
        best_score = min(score for _, score in retrieved_docs)  # Lower is better for FAISS
        
        # Convert distance to confidence (approximate)
        confidence = max(0.0, 1.0 - (best_score / 2.0))
        
        # Ensure it's a Python float, not numpy float
        confidence = float(confidence)
        return min(confidence, 1.0)
    
    def _format_sources(self, retrieved_docs: List[Tuple[Document, float]]) -> List[Dict]:
        """Format source information from retrieved documents."""
        sources = []
        seen_sources = set()
        
        for doc, score in retrieved_docs:
            # Convert numpy types to Python types
            score = float(score)
            confidence_score = float(1.0 - (score / 2.0))  # Convert to confidence-like score
            
            source_info = {
                'filename': doc.metadata.get('filename', 'Unknown'),
                'page': doc.metadata.get('page', 'N/A'),
                'score': round(confidence_score, 3),
                'snippet': doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            }
            
            # Avoid duplicate sources
            source_key = f"{source_info['filename']}_{source_info['page']}"
            if source_key not in seen_sources:
                sources.append(source_info)
                seen_sources.add(source_key)
        
        return sources
    
    def ask_question(self, question: str) -> Dict:
        """Answer a question based on processed documents."""
        # Check if components are ready
        if not self.is_ready():
            status = self.get_initialization_status()
            error_msg = f"The AI agent is not properly initialized. Status: {status}"
            logger.error(error_msg)
            return {
                'answer': "The AI agent is not properly initialized. Please check the system status.",
                'confidence': 0.0,
                'sources': [],
                'error': error_msg
            }
        
        try:
            # Validate input
            if not question or not question.strip():
                return {
                    'answer': "Please provide a valid question.",
                    'confidence': 0.0,
                    'sources': [],
                    'error': "Empty question"
                }
            
            # Search for relevant documents
            retrieved_docs = self.document_processor.search_with_scores(
                question, 
                k=config.get("document_processing.top_k_retrieval", 5)
            )
            
            if not retrieved_docs:
                return {
                    'answer': "I don't have any relevant documents to answer your question. Please upload some documents first.",
                    'confidence': 0.0,
                    'sources': [],
                    'error': "No documents found"
                }
            
            # Calculate confidence
            confidence = self._calculate_confidence(retrieved_docs)
            
            # Check confidence threshold
            confidence_threshold = config.get("document_processing.confidence_threshold", 0.7)
            if confidence < confidence_threshold:
                return {
                    'answer': "I don't have enough relevant information to provide a confident answer to your question.",
                    'confidence': float(confidence),  # Ensure Python float
                    'sources': self._format_sources(retrieved_docs),
                    'error': "Low confidence"
                }
            
            # Prepare context from retrieved documents
            context = "\n\n".join([doc.page_content for doc, _ in retrieved_docs])
            
            # Generate answer using the language model
            prompt = self.prompt.format(context=context, question=question)
            answer = self.llm._call(prompt)
            
            # Clean up the answer
            answer = answer.strip()
            if not answer or answer.lower() in ['', 'i don\'t know', 'i don\'t know.']:
                answer = "Based on the available documents, I cannot provide a specific answer to your question."
            
            result = {
                'answer': answer,
                'confidence': float(confidence),  # Ensure Python float
                'sources': self._format_sources(retrieved_docs),
                'error': None
            }
            
            # Convert any remaining numpy types
            return convert_numpy_types(result)
        
        except Exception as e:
            logger.error(f"❌ Error answering question: {e}")
            return {
                'answer': "I encountered an error while processing your question. Please try again.",
                'confidence': 0.0,
                'sources': [],
                'error': str(e)
            }
    
    def ask_with_context(self, question: str, custom_config: Dict = None) -> Dict:
        """Ask a question with optional custom configuration."""
        try:
            # Temporarily update LLM config if provided
            if custom_config and hasattr(self.llm, 'update_config'):
                original_config = {
                    'temperature': getattr(self.llm, 'temperature', 0.7),
                    'max_tokens': getattr(self.llm, 'max_tokens', 1024)
                }
                
                # Apply custom config
                self.llm.update_config(custom_config)
                
                try:
                    # Get answer with custom config
                    result = self.ask_question(question)
                finally:
                    # Restore original config
                    self.llm.update_config(original_config)
                
                return convert_numpy_types(result)
            else:
                # Use default configuration
                return self.ask_question(question)
        
        except Exception as e:
            logger.error(f"Error in ask_with_context: {e}")
            return {
                'answer': "I encountered an error while processing your question with custom configuration.",
                'confidence': 0.0,
                'sources': [],
                'error': str(e)
            }
    
    def summarize_documents(self, query: str = None, max_docs: int = 10) -> Dict:
        """Generate a summary of uploaded documents."""
        try:
            if not self.is_ready():
                return {
                    'summary': "The AI agent is not properly initialized. Please check the system status.",
                    'confidence': 0.0,
                    'sources': [],
                    'error': "Agent not ready"
                }
            
            if not self.document_processor.has_documents():
                return {
                    'summary': "No documents have been uploaded yet. Please upload some documents first.",
                    'confidence': 0.0,
                    'sources': [],
                    'error': "No documents available"
                }
            
            # Get relevant documents
            if query:
                docs = self.document_processor.search_documents(query, k=max_docs)
            else:
                # Get a sample of documents from the vector store
                docs = self.document_processor.search_documents("", k=max_docs)
            
            if not docs:
                return {
                    'summary': "No documents found to summarize.",
                    'confidence': 0.0,
                    'sources': []
                }
            
            # Combine document content
            context = "\n\n".join([doc.page_content for doc in docs])
            
            # Generate summary
            summary_prompt = self.summary_prompt.format(context=context)
            summary = self.llm._call(summary_prompt)
            
            # Format sources
            sources = []
            for doc in docs:
                sources.append({
                    'filename': doc.metadata.get('filename', 'Unknown'),
                    'snippet': doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
                })
            
            result = {
                'summary': summary,
                'confidence': 0.8,  # Summaries generally have good confidence
                'sources': sources,
                'document_count': len(docs)
            }
            
            return convert_numpy_types(result)
        
        except Exception as e:
            logger.error(f"Error in summarize_documents: {e}")
            return {
                'summary': "I encountered an error while generating the summary.",
                'confidence': 0.0,
                'sources': [],
                'error': str(e)
            }
    
    def get_similar_questions(self, question: str, limit: int = 3) -> List[str]:
        """Get similar questions based on document content."""
        try:
            if not self.is_ready():
                return []
                
            retrieved_docs = self.document_processor.search_documents(question, k=limit)
            
            similar_questions = []
            for doc in retrieved_docs:
                # Extract potential questions from document content
                content = doc.page_content
                sentences = content.split('.')
                
                for sentence in sentences:
                    sentence = sentence.strip()
                    if '?' in sentence and len(sentence) > 10:
                        similar_questions.append(sentence)
                        if len(similar_questions) >= limit:
                            break
                
                if len(similar_questions) >= limit:
                    break
            
            return similar_questions[:limit]
        
        except Exception as e:
            logger.error(f"Error getting similar questions: {e}")
            return []
    
    def analyze_document(self, file_path: str) -> Dict:
        """Analyze a specific document."""
        try:
            if not self.is_ready():
                return {'error': 'AI agent not properly initialized'}
                
            from pathlib import Path
            
            # Process the document if not already processed
            file_path_obj = Path(file_path)
            if not file_path_obj.exists():
                return {'error': f'File not found: {file_path}'}
            
            # Get document content
            docs = self.document_processor._load_document(file_path_obj)
            if not docs:
                return {'error': 'Could not load document'}
            
            content = "\n".join([doc.page_content for doc in docs])
            
            # Generate analysis
            analysis_prompt = f"""
            Analyze the following document and provide insights:
            
            Document: {file_path_obj.name}
            Content:
            {content[:2000]}...
            
            Please provide:
            1. Document type and purpose
            2. Main topics covered
            3. Key insights
            4. Structure analysis
            """
            
            analysis = self.llm._call(analysis_prompt)
            
            result = {
                'filename': file_path_obj.name,
                'analysis': analysis,
                'word_count': len(content.split()),
                'char_count': len(content)
            }
            
            return convert_numpy_types(result)
        
        except Exception as e:
            logger.error(f"Error analyzing document: {e}")
            return {'error': str(e)}
    
    def get_stats(self) -> Dict:
        """Get statistics about the AI agent."""
        try:
            # Basic stats even if not fully initialized
            base_stats = {
                'agent_ready': self.is_ready(),
                'initialization_status': self.get_initialization_status(),
                'generation_model': getattr(self.llm, 'model', config.get('ollama.model', 'gemma:latest')) if self.llm else 'Not available',
                'top_k_retrieval': config.get("document_processing.top_k_retrieval", 5),
                'confidence_threshold': config.get("document_processing.confidence_threshold", 0.7)
            }
            
            # Add document processor stats if available
            if hasattr(self, 'document_processor') and self.document_processor is not None:
                try:
                    doc_stats = self.document_processor.get_stats()
                    base_stats.update(doc_stats)
                    base_stats['has_documents'] = self.document_processor.has_documents()
                except Exception as e:
                    base_stats['document_processor_error'] = str(e)
                    base_stats['has_documents'] = False
            else:
                base_stats.update({
                    'total_documents': 0,
                    'vector_store_size': 0,
                    'embedding_model': 'Not available',
                    'vector_store_type': 'Not available',
                    'has_vector_store': False,
                    'has_documents': False
                })
            
            return convert_numpy_types(base_stats)
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {
                'error': str(e),
                'agent_ready': False,
                'has_documents': False,
                'initialization_status': self.get_initialization_status()
            }
    
    def clear_knowledge_base(self) -> bool:
        """Clear all processed documents."""
        try:
            if not hasattr(self, 'document_processor') or self.document_processor is None:
                logger.warning("Document processor not available for clearing")
                return False
            return self.document_processor.clear_vector_store()
        except Exception as e:
            logger.error(f"Error clearing knowledge base: {e}")
            return False
    
    def reload_config(self) -> bool:
        """Reload configuration and reinitialize components."""
        try:
            # Reinitialize LLM with new config
            self._init_llm()
            logger.info("✅ Configuration reloaded successfully")
            return True
        except Exception as e:
            logger.error(f"❌ Error reloading configuration: {e}")
            return False
    
    def health_check(self) -> Dict:
        """Perform health check on all components."""
        health = {
            'status': 'healthy',
            'components': {},
            'timestamp': time.time(),
            'initialization_status': self.get_initialization_status()
        }
        
        try:
            # Check document processor
            if hasattr(self, 'document_processor') and self.document_processor is not None:
                try:
                    health['components']['document_processor'] = {
                        'status': 'healthy' if self.document_processor.is_ready() else 'unhealthy',
                        'has_documents': self.document_processor.has_documents(),
                        'document_count': self.document_processor.get_document_count()
                    }
                except Exception as e:
                    health['components']['document_processor'] = {
                        'status': 'unhealthy',
                        'error': str(e)
                    }
            else:
                health['components']['document_processor'] = {
                    'status': 'unhealthy',
                    'error': 'Document processor not initialized'
                }
            
            # Check LLM
            if hasattr(self, 'llm') and self.llm is not None:
                try:
                    test_response = self.llm._call("Hello")
                    health['components']['llm'] = {
                        'status': 'healthy' if test_response else 'unhealthy',
                        'model': getattr(self.llm, 'model', 'Unknown')
                    }
                except Exception as e:
                    health['components']['llm'] = {
                        'status': 'unhealthy',
                        'error': str(e)
                    }
            else:
                health['components']['llm'] = {
                    'status': 'unhealthy',
                    'error': 'LLM not initialized'
                }
            
            # Overall status
            unhealthy_components = [
                comp for comp in health['components'].values() 
                if comp.get('status') != 'healthy'
            ]
            
            if unhealthy_components:
                health['status'] = 'degraded' if len(unhealthy_components) < len(health['components']) else 'unhealthy'
        
        except Exception as e:
            health['status'] = 'unhealthy'
            health['error'] = str(e)
        
        return convert_numpy_types(health)