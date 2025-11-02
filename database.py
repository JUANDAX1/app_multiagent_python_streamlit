import sqlite3
import pandas as pd
from datetime import datetime
import json
from typing import Optional, List, Dict, Any
import uuid
import bcrypt

class Database:
    def __init__(self, db_name: str = "multi_agent_ai.db"):
        self.db_name = db_name
        self.init_database()
    
    def get_connection(self):
        """Create and return a database connection."""
        conn = sqlite3.connect(self.db_name, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_database(self):
        """Initialize database with all required tables."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                session_id TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Agents table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS agents (
                agent_id TEXT PRIMARY KEY,
                user_id TEXT,
                name TEXT NOT NULL,
                system_prompt TEXT,
                llm_provider TEXT DEFAULT 'gemini',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        ''')
        
        # Conversations table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                agent_id TEXT,
                title TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
            )
        ''')
        
        # Messages table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT,
                role TEXT,
                content TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id)
            )
        ''')
        
        # Vector memory table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS vector_memory (
                memory_id TEXT PRIMARY KEY,
                conversation_id TEXT,
                embedding TEXT,
                content TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id)
            )
        ''')
        
        conn.commit()
        conn.close()


    def register_user(self, username: str, password: str, email: str = None) -> tuple[bool, str]:
        """
        Register a new user.
        Returns: (success: bool, message: str)
        """
        try:
            # Validate username
            if len(username) < 3:
                return False, "Username must be at least 3 characters long"
            
            if len(password) < 6:
                return False, "Password must be at least 6 characters long"
            
            # Check if username already exists
            if self.get_user_by_username(username):
                return False, "Username already exists"
            
            # Hash password
            password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
            
            # Create user
            user_id = str(uuid.uuid4())
            conn = self.get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                """INSERT INTO users (user_id, username, password_hash, email, session_id, created_at) 
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (user_id, username, password_hash.decode('utf-8'), email, str(uuid.uuid4()), datetime.now())
            )
            
            conn.commit()
            conn.close()
            
            return True, "Registration successful!"
        
        except Exception as e:
            print(f"Error registering user: {e}")
            return False, f"Registration failed: {str(e)}"
    
    def authenticate_user(self, username: str, password: str) -> Optional[Dict]:
        """
        Authenticate a user.
        Returns: User dict if successful, None if failed
        """
        try:
            user = self.get_user_by_username(username)
            
            if not user:
                return None
            
            # Verify password
            password_hash = user['password_hash'].encode('utf-8')
            if bcrypt.checkpw(password.encode('utf-8'), password_hash):
                return user
            
            return None
        
        except Exception as e:
            print(f"Error authenticating user: {e}")
            return None
    
    def get_user_by_username(self, username: str) -> Optional[Dict]:
        """Get user by username."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
            row = cursor.fetchone()
            conn.close()
            return dict(row) if row else None
        except Exception as e:
            print(f"Error getting user by username: {e}")
            return None
    
    def update_user_session(self, user_id: str, session_id: str) -> bool:
        """Update user's session ID."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE users SET session_id = ? WHERE user_id = ?",
                (session_id, user_id)
            )
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error updating session: {e}")
            return False

    
    # User operations
    def create_user(self, user_id: str, session_id: str) -> bool:
        """Create a new user."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO users (user_id, session_id, created_at) VALUES (?, ?, ?)",
                (user_id, session_id, datetime.now())
            )
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error creating user: {e}")
            return False
    
    def get_user(self, user_id: str) -> Optional[Dict]:
        """Get user by user_id."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
            row = cursor.fetchone()
            conn.close()
            return dict(row) if row else None
        except Exception as e:
            print(f"Error getting user: {e}")
            return None
    
    # Agent operations
    def create_agent(self, user_id: str, name: str, system_prompt: str, 
                    llm_provider: str = "gemini") -> str:
        """Create a new agent."""
        try:
            agent_id = str(uuid.uuid4())
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute(
                """INSERT INTO agents (agent_id, user_id, name, system_prompt, 
                   llm_provider, created_at) VALUES (?, ?, ?, ?, ?, ?)""",
                (agent_id, user_id, name, system_prompt, llm_provider, datetime.now())
            )
            conn.commit()
            conn.close()
            return agent_id
        except Exception as e:
            print(f"Error creating agent: {e}")
            return ""
    
    def get_agents(self, user_id: str) -> List[Dict]:
        """Get all agents for a user."""
        try:
            conn = self.get_connection()
            df = pd.read_sql_query(
                "SELECT * FROM agents WHERE user_id = ? ORDER BY created_at DESC",
                conn,
                params=(user_id,)
            )
            conn.close()
            return df.to_dict('records')
        except Exception as e:
            print(f"Error getting agents: {e}")
            return []
    
    def get_agent(self, agent_id: str) -> Optional[Dict]:
        """Get agent by agent_id."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM agents WHERE agent_id = ?", (agent_id,))
            row = cursor.fetchone()
            conn.close()
            return dict(row) if row else None
        except Exception as e:
            print(f"Error getting agent: {e}")
            return None
    
    def update_agent(self, agent_id: str, name: str = None, 
                    system_prompt: str = None, llm_provider: str = None) -> bool:
        """Update agent details."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            updates = []
            params = []
            
            if name is not None:
                updates.append("name = ?")
                params.append(name)
            if system_prompt is not None:
                updates.append("system_prompt = ?")
                params.append(system_prompt)
            if llm_provider is not None:
                updates.append("llm_provider = ?")
                params.append(llm_provider)
            
            if updates:
                params.append(agent_id)
                query = f"UPDATE agents SET {', '.join(updates)} WHERE agent_id = ?"
                cursor.execute(query, params)
                conn.commit()
            
            conn.close()
            return True
        except Exception as e:
            print(f"Error updating agent: {e}")
            return False
    
    def delete_agent(self, agent_id: str) -> bool:
        """Delete an agent and all associated data."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            # Get all conversations for this agent
            cursor.execute("SELECT conversation_id FROM conversations WHERE agent_id = ?", 
                         (agent_id,))
            conversations = cursor.fetchall()
            
            # Delete messages and vector memory for each conversation
            for conv in conversations:
                conv_id = conv[0]
                cursor.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
                cursor.execute("DELETE FROM vector_memory WHERE conversation_id = ?", (conv_id,))
            
            # Delete conversations
            cursor.execute("DELETE FROM conversations WHERE agent_id = ?", (agent_id,))
            
            # Delete agent
            cursor.execute("DELETE FROM agents WHERE agent_id = ?", (agent_id,))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error deleting agent: {e}")
            return False
    
    # Conversation operations
    def create_conversation(self, agent_id: str, title: str = "New Conversation") -> str:
        """Create a new conversation."""
        try:
            conversation_id = str(uuid.uuid4())
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversations (conversation_id, agent_id, title, created_at) VALUES (?, ?, ?, ?)",
                (conversation_id, agent_id, title, datetime.now())
            )
            conn.commit()
            conn.close()
            return conversation_id
        except Exception as e:
            print(f"Error creating conversation: {e}")
            return ""
    
    def get_conversations(self, agent_id: str) -> List[Dict]:
        """Get all conversations for an agent."""
        try:
            conn = self.get_connection()
            df = pd.read_sql_query(
                "SELECT * FROM conversations WHERE agent_id = ? ORDER BY created_at DESC",
                conn,
                params=(agent_id,)
            )
            conn.close()
            return df.to_dict('records')
        except Exception as e:
            print(f"Error getting conversations: {e}")
            return []
    
    def get_conversation(self, conversation_id: str) -> Optional[Dict]:
        """Get conversation by conversation_id."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM conversations WHERE conversation_id = ?", 
                         (conversation_id,))
            row = cursor.fetchone()
            conn.close()
            return dict(row) if row else None
        except Exception as e:
            print(f"Error getting conversation: {e}")
            return None
    
    def update_conversation_title(self, conversation_id: str, title: str) -> bool:
        """Update conversation title."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE conversations SET title = ? WHERE conversation_id = ?",
                (title, conversation_id)
            )
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error updating conversation title: {e}")
            return False
    
    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and all associated messages."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            cursor.execute("DELETE FROM messages WHERE conversation_id = ?", 
                         (conversation_id,))
            cursor.execute("DELETE FROM vector_memory WHERE conversation_id = ?", 
                         (conversation_id,))
            cursor.execute("DELETE FROM conversations WHERE conversation_id = ?", 
                         (conversation_id,))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error deleting conversation: {e}")
            return False
    
    # Message operations
    def add_message(self, conversation_id: str, role: str, content: str) -> str:
        """Add a message to a conversation."""
        try:
            message_id = str(uuid.uuid4())
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO messages (message_id, conversation_id, role, content, timestamp) VALUES (?, ?, ?, ?, ?)",
                (message_id, conversation_id, role, content, datetime.now())
            )
            conn.commit()
            conn.close()
            return message_id
        except Exception as e:
            print(f"Error adding message: {e}")
            return ""
    
    def get_messages(self, conversation_id: str) -> List[Dict]:
        """Get all messages for a conversation."""
        try:
            conn = self.get_connection()
            df = pd.read_sql_query(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY timestamp ASC",
                conn,
                params=(conversation_id,)
            )
            conn.close()
            return df.to_dict('records')
        except Exception as e:
            print(f"Error getting messages: {e}")
            return []
    
    # Vector memory operations
    def add_vector_memory(self, conversation_id: str, embedding: List[float], 
                         content: str) -> str:
        """Add a vector memory entry."""
        try:
            memory_id = str(uuid.uuid4())
            conn = self.get_connection()
            cursor = conn.cursor()
            embedding_json = json.dumps(embedding)
            cursor.execute(
                """INSERT INTO vector_memory (memory_id, conversation_id, embedding, 
                   content, timestamp) VALUES (?, ?, ?, ?, ?)""",
                (memory_id, conversation_id, embedding_json, content, datetime.now())
            )
            conn.commit()
            conn.close()
            return memory_id
        except Exception as e:
            print(f"Error adding vector memory: {e}")
            return ""
    
    def get_vector_memories(self, conversation_id: str) -> List[Dict]:
        """Get all vector memories for a conversation."""
        try:
            conn = self.get_connection()
            df = pd.read_sql_query(
                "SELECT * FROM vector_memory WHERE conversation_id = ? ORDER BY timestamp DESC",
                conn,
                params=(conversation_id,)
            )
            conn.close()
            memories = df.to_dict('records')
            # Parse embedding JSON
            for memory in memories:
                memory['embedding'] = json.loads(memory['embedding'])
            return memories
        except Exception as e:
            print(f"Error getting vector memories: {e}")
            return []