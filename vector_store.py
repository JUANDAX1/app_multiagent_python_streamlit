from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity

class VectorStore:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """Initialize the vector store with a sentence transformer model."""
        self.model = SentenceTransformer(model_name)
        self.embedding_dimension = self.model.get_sentence_embedding_dimension()
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a given text."""
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return [0.0] * self.embedding_dimension
    
    def find_similar_memories(self, query: str, memories: List[Dict], 
                            top_k: int = 3) -> List[Tuple[Dict, float]]:
        """Find the most similar memories to a query."""
        if not memories:
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.generate_embedding(query)
            query_embedding = np.array(query_embedding).reshape(1, -1)
            
            # Prepare memory embeddings
            memory_embeddings = []
            valid_memories = []
            
            for memory in memories:
                try:
                    embedding = np.array(memory['embedding']).reshape(1, -1)
                    memory_embeddings.append(embedding)
                    valid_memories.append(memory)
                except Exception as e:
                    print(f"Error processing memory embedding: {e}")
                    continue
            
            if not memory_embeddings:
                return []
            
            # Calculate similarities
            similarities = []
            for i, mem_embedding in enumerate(memory_embeddings):
                similarity = cosine_similarity(query_embedding, mem_embedding)[0][0]
                similarities.append((valid_memories[i], float(similarity)))
            
            # Sort by similarity and return top_k
            similarities.sort(key=lambda x: x[1], reverse=True)
            return similarities[:top_k]
        
        except Exception as e:
            print(f"Error finding similar memories: {e}")
            return []
    
    def create_context_from_memories(self, similar_memories: List[Tuple[Dict, float]], 
                                    threshold: float = 0.3) -> str:
        """Create a context string from similar memories."""
        if not similar_memories:
            return ""
        
        context_parts = []
        for memory, similarity in similar_memories:
            if similarity >= threshold:
                context_parts.append(memory['content'])
        
        if context_parts:
            return "Relevant context from previous conversations:\n" + "\n".join(context_parts)
        return ""
    
    def can_answer_from_memory(self, query: str, memories: List[Dict], 
                              similarity_threshold: float = 0.85) -> Optional[Tuple[str, float]]:
        """
        Check if we can answer directly from memory based on similarity threshold.
        Returns (answer, similarity_score) if found, None otherwise.
        """
        if not memories:
            return None
        
        similar_memories = self.find_similar_memories(query, memories, top_k=1)
        
        if similar_memories and similar_memories[0][1] >= similarity_threshold:
            memory, score = similar_memories[0]
            # Look for the corresponding response (next message in conversation)
            return (memory['content'], score)
        
        return None
    
    def generate_rag_response(self, query: str, memories: List[Dict], 
                             top_k: int = 5, min_similarity: float = 0.5) -> Optional[str]:
        """
        Generate a response using RAG from vector memories without calling external LLM.
        Returns a formatted response combining relevant memories.
        """
        if not memories:
            return None
        
        similar_memories = self.find_similar_memories(query, memories, top_k=top_k)
        
        # Filter by minimum similarity
        relevant_memories = [
            (mem, score) for mem, score in similar_memories 
            if score >= min_similarity
        ]
        
        if not relevant_memories:
            return None
        
        # If we have highly similar memory (>0.85), return it directly
        if relevant_memories[0][1] >= 0.85:
            return relevant_memories[0][0]['content']
        
        # Otherwise, combine multiple relevant memories
        if len(relevant_memories) >= 2 and relevant_memories[0][1] >= min_similarity:
            response_parts = []
            response_parts.append("Based on previous conversations, here's what I found:")
            response_parts.append("")
            
            for i, (memory, score) in enumerate(relevant_memories[:3], 1):
                response_parts.append(f"{i}. {memory['content']}")
                response_parts.append("")
            
            return "\n".join(response_parts)
        
        return None
    
    def check_exact_or_near_match(self, query: str, messages: List[Dict], 
                                  threshold: float = 0.90) -> Optional[str]:
        """
        Check if the query has been asked before and return the previous response.
        This is for exact or near-exact question matching.
        """
        if not messages or len(messages) < 2:
            return None
        
        query_embedding = self.generate_embedding(query)
        query_embedding = np.array(query_embedding).reshape(1, -1)
        
        # Look through previous user messages
        for i in range(len(messages) - 1):
            if messages[i]['role'] == 'user':
                msg_embedding = self.generate_embedding(messages[i]['content'])
                msg_embedding = np.array(msg_embedding).reshape(1, -1)
                
                similarity = cosine_similarity(query_embedding, msg_embedding)[0][0]
                
                if similarity >= threshold:
                    # Return the next assistant message if it exists
                    if i + 1 < len(messages) and messages[i + 1]['role'] == 'assistant':
                        return messages[i + 1]['content']
        
        return None