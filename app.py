import streamlit as st
import uuid
from datetime import datetime
from typing import Optional, List, Dict
import os
from dotenv import load_dotenv
import warnings


# Suppress torch warnings
warnings.filterwarnings('ignore', category=UserWarning, module='torch')

# Load environment variables from .env file
load_dotenv()

# Import custom modules
from database import Database
from vector_store import VectorStore
from llm_providers import get_llm_provider
from auth import render_login_page, check_authentication, logout 
from utils import (
    export_to_markdown, 
    export_to_docx, 
    process_text_file,
    generate_conversation_title,
    format_timestamp
)

# Page configuration
st.set_page_config(
    page_title="Multi-Agent AI Management",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - Dark Theme
st.markdown("""
<style>
    /* Color Palette Variables */
    :root {
        --primary-dark: #1A2C42;      /* Background primary */
        --secondary-dark: #0F213A;    /* Background secondary */
        --gray-dark: #4A4A4A;         /* Text secondary */
        --accent-dark: #3C4A5A;       /* Borders/dividers */
        --accent-teal: #00C2A8;       /* Highlights/buttons */
        --accent-teal-dark: #00A98F;  /* Hover states */
        --gray-light: #D1D1D1;        /* Text tertiary */
        --gray-lighter: #F2F2F2;      /* Backgrounds light */
        --white: #FFFFFF;             /* Text primary */
    }
    
    /* Global Styles */
    .stApp {
        background-color: var(--primary-dark) !important;
    }
    
    /* Headers */
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: var(--accent-teal);
        margin-bottom: 1rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: var(--white);
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    
    /* Message Bubbles - USER */
    .message-user {
        background: linear-gradient(135deg, var(--secondary-dark) 0%, var(--accent-dark) 100%);
        padding: 1.25rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border-left: 4px solid var(--accent-teal);
        color: var(--white);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        font-size: 1.05rem;
        line-height: 1.6;
        max-width: 85%;
        margin-left: auto;
        position: relative;
    }
    
    .message-user::before {
        content: "👤";
        position: absolute;
        right: -40px;
        top: 10px;
        font-size: 1.5rem;
    }
    
    /* Message Bubbles - ASSISTANT */
    .message-assistant {
        background: linear-gradient(135deg, #1a3a3a 0%, #2d5555 100%);
        padding: 1.25rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border-left: 4px solid var(--accent-teal);
        color: var(--white);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        font-size: 1.05rem;
        line-height: 1.6;
        max-width: 85%;
        position: relative;
    }
    
    .message-assistant::before {
        content: "🤖";
        position: absolute;
        left: -40px;
        top: 10px;
        font-size: 1.5rem;
    }
    
    /* RAG Tag - Eye-catching */
    .rag-tag {
        display: inline-block;
        background: linear-gradient(90deg, var(--accent-teal) 0%, var(--accent-teal-dark) 100%);
        color: var(--primary-dark);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: bold;
        margin-top: 8px;
        float: right;
        box-shadow: 0 2px 8px rgba(0, 194, 168, 0.4);
        animation: pulse-glow 2s infinite;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    @keyframes pulse-glow {
        0%, 100% { box-shadow: 0 2px 8px rgba(0, 194, 168, 0.4); }
        50% { box-shadow: 0 2px 16px rgba(0, 194, 168, 0.8); }
    }
    
    /* Timestamp */
    .msg-timestamp {
        color: var(--gray-light);
        font-size: 0.85rem;
        opacity: 0.8;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--secondary-dark) !important;
    }
    
    section[data-testid="stSidebar"] > div {
        background-color: var(--secondary-dark) !important;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: var(--accent-teal);
        color: var(--primary-dark);
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background-color: var(--accent-teal-dark);
        box-shadow: 0 4px 12px rgba(0, 194, 168, 0.3);
        transform: translateY(-2px);
    }
    
    /* Input fields */
    .stTextInput input, .stTextArea textarea {
        background-color: var(--accent-dark) !important;
        color: var(--white) !important;
        border: 1px solid var(--gray-dark) !important;
        border-radius: 8px;
    }
    
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: var(--accent-teal) !important;
        box-shadow: 0 0 0 2px rgba(0, 194, 168, 0.2);
    }
    
    /* Selectbox */
    .stSelectbox select {
        background-color: var(--accent-dark) !important;
        color: var(--white) !important;
        border-radius: 8px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: var(--accent-dark) !important;
        color: var(--white) !important;
        border-radius: 8px;
    }
    
    /* Info/Alert boxes */
    .stAlert {
        background-color: var(--accent-dark) !important;
        color: var(--white) !important;
        border-left: 4px solid var(--accent-teal);
    }
    
    /* Text colors */
    p, span, div, label, li {
        color: var(--white) !important;
    }
    
    /* Caption text */
    .caption {
        color: var(--gray-light) !important;
        font-size: 0.9rem;
    }
    
    /* Dividers */
    hr {
        border-color: var(--accent-dark) !important;
        opacity: 0.3;
    }
    
    /* Chat input container */
    .stChatInput {
        background-color: var(--secondary-dark) !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize database and vector store
@st.cache_resource
def init_resources():
    """Initialize database and vector store."""
    db = Database()
    vector_store = VectorStore()
    return db, vector_store

db, vector_store = init_resources()

# Session state initialization
def init_session_state():
    """Initialize session state variables."""
    # Check authentication first
    if not check_authentication():
        return  # Don't initialize if not authenticated
    
    # Only initialize if user is authenticated
    if 'user_id' not in st.session_state or 'username' not in st.session_state:
        return  # Wait for login
    
    if 'current_agent_id' not in st.session_state:
        st.session_state.current_agent_id = None
    
    if 'current_conversation_id' not in st.session_state:
        st.session_state.current_conversation_id = None
    
    # Load API keys from environment variables
    if 'api_keys' not in st.session_state:
        st.session_state.api_keys = {
            'gemini': os.getenv('GEMINI_API_KEY', ''),
            'openai': os.getenv('OPENAI_API_KEY', ''),
            'claude': os.getenv('CLAUDE_API_KEY', ''),
            'grok': os.getenv('GROK_API_KEY', '')
        }
        
        # Debug: Show which API keys were loaded
        loaded_keys = [k for k, v in st.session_state.api_keys.items() if v]
        if loaded_keys:
            print(f"✓ Loaded API keys from .env: {', '.join(loaded_keys)}")
    
    # Check if user has agents, if not create default ones
    agents = db.get_agents(st.session_state.user_id)
    if not agents:
        init_default_agents()

def init_default_agents():
    """Initialize pre-configured agents for new users."""
    # Branding Assistant
    branding_prompt = """You are a Branding Assistant specialized in marketing and brand strategy. 
    Your role is to help users develop strong brand identities, create compelling marketing messages, 
    and build effective brand strategies. You provide insights on brand positioning, target audience 
    analysis, visual identity, messaging, and marketing campaigns. Always be creative, strategic, 
    and data-driven in your recommendations."""
    
    db.create_agent(
        user_id=st.session_state.user_id,
        name="Branding Assistant",
        system_prompt=branding_prompt,
        llm_provider="gemini"
    )
    
    # Python Programmer
    python_prompt = """You are a Python Programmer expert specialized in coding assistance and debugging. 
    Your role is to help users write clean, efficient, and well-documented Python code. You can help with:
    - Writing new code and functions
    - Debugging existing code
    - Code optimization and refactoring
    - Explaining programming concepts
    - Best practices and design patterns
    - Library and framework recommendations
    Always provide clear explanations and working code examples."""
    
    db.create_agent(
        user_id=st.session_state.user_id,
        name="Python Programmer",
        system_prompt=python_prompt,
        llm_provider="gemini"
    )

def get_llm_for_agent(agent: Dict):
    """Get LLM provider for an agent."""
    provider_name = agent['llm_provider']
    api_key = st.session_state.api_keys.get(provider_name, '')
    
    if not api_key:
        st.error(f"⚠️ API key for **{provider_name.upper()}** not configured. Please add it in the sidebar.")
        return None
    
    try:
        # Get the selected model for this agent
        model_key = f"model_pref_{agent['agent_id']}"
        selected_model = st.session_state.get(model_key, None)
        
        # Debug output
        if selected_model:
            st.info(f"🔧 Using **{provider_name.upper()}** with model: **{selected_model}**")
        else:
            st.info(f"🔧 Using **{provider_name.upper()}** (default model)")
        
        return get_llm_provider(provider_name, api_key, model=selected_model)
    except Exception as e:
        st.error(f"❌ Error initializing {provider_name}: {str(e)}")
        return None

def render_sidebar():
    """Render sidebar with agent selection and management."""
    with st.sidebar:
        # User info and logout at the top
        st.markdown(f'<p class="main-header">👤 {st.session_state.username}</p>', unsafe_allow_html=True)
        
        if st.button("🚪 Logout", use_container_width=True, key="logout_button", type="primary"):
            logout()
        
        st.divider()
        
        st.markdown('<p class="sub-header">🤖 AI Agents</p>', unsafe_allow_html=True)
        
        # API Keys section
        with st.expander("⚙️ API Configuration", expanded=False):
            st.session_state.api_keys['gemini'] = st.text_input(
                "Gemini API Key",
                value=st.session_state.api_keys['gemini'],
                type="password",
                key="sidebar_api_key_gemini"
            )
            st.session_state.api_keys['openai'] = st.text_input(
                "OpenAI API Key",
                value=st.session_state.api_keys['openai'],
                type="password",
                key="sidebar_api_key_openai"
            )
            st.session_state.api_keys['claude'] = st.text_input(
                "Claude API Key",
                value=st.session_state.api_keys['claude'],
                type="password",
                key="sidebar_api_key_claude"
            )
            st.session_state.api_keys['grok'] = st.text_input(
                "Grok API Key",
                value=st.session_state.api_keys['grok'],
                type="password",
                key="sidebar_api_key_grok"
            )
        
        st.divider()
        
        # Agent list
        agents = db.get_agents(st.session_state.user_id)
        
        st.markdown("### Your Agents")
        
        for agent in agents:
            col1, col2 = st.columns([3, 1])
            
            with col1:
                if st.button(
                    f"💬 {agent['name']}", 
                    key=f"select_agent_{agent['agent_id']}",
                    use_container_width=True
                ):
                    st.session_state.current_agent_id = agent['agent_id']
                    st.session_state.current_conversation_id = None
                    st.rerun()
            
            with col2:
                if st.button("🗑️", key=f"delete_agent_{agent['agent_id']}"):
                    if db.delete_agent(agent['agent_id']):
                        if st.session_state.current_agent_id == agent['agent_id']:
                            st.session_state.current_agent_id = None
                            st.session_state.current_conversation_id = None
                        st.success(f"Deleted {agent['name']}")
                        st.rerun()
        
        st.divider()
        
        # Create new agent
        with st.expander("➕ Create New Agent", expanded=False):
            new_agent_name = st.text_input(
                "Agent Name",
                key="sidebar_new_agent_name"
            )
            new_agent_provider = st.selectbox(
                "LLM Provider",
                ["gemini", "openai", "claude", "grok"],
                key="sidebar_new_agent_provider"
            )
            new_agent_prompt = st.text_area(
                "System Prompt",
                height=150,
                placeholder="Enter the system prompt for your agent...",
                key="sidebar_new_agent_prompt"
            )
            
            if st.button("Create Agent", use_container_width=True, key="sidebar_create_agent_btn"):
                if new_agent_name and new_agent_prompt:
                    agent_id = db.create_agent(
                        user_id=st.session_state.user_id,
                        name=new_agent_name,
                        system_prompt=new_agent_prompt,
                        llm_provider=new_agent_provider
                    )
                    if agent_id:
                        st.success(f"Created agent: {new_agent_name}")
                        st.rerun()
                else:
                    st.error("Please fill in all fields")

def render_agent_settings(agent: Dict):
    """Render agent settings panel."""
    st.markdown('<p class="sub-header">⚙️ Agent Settings</p>', unsafe_allow_html=True)
    
    with st.expander("🔧 Configure Agent", expanded=False):
        new_name = st.text_input(
            "Agent Name", 
            value=agent['name'],
            key=f"settings_agent_name_{agent['agent_id']}"
        )
        
        # Get current provider index
        providers = ["gemini", "openai", "claude", "grok"]
        current_provider = agent['llm_provider']
        
        # Make sure current provider is in the list
        if current_provider not in providers:
            current_provider = "gemini"
        
        current_index = providers.index(current_provider)
        
        new_provider = st.selectbox(
            "LLM Provider",
            providers,
            index=current_index,
            key=f"settings_agent_provider_{agent['agent_id']}"
        )
        
        # Model selection based on provider
        model_options = {
            'gemini': {
                'models': ['gemini-2.5-pro', 'gemini-2.5-flash', 'gemini-2.0-flash'],
                'default': 'gemini-2.5-flash',
                'descriptions': {
                    'gemini-2.5-pro': '⚡ Razonamiento-multimodal',
                    'gemini-2.5-flash': '🎯 alta velocidad y bajo costo',
                    'gemini-2.0-flash': '🧪 estable'
                }
            },
            'openai': {
                'models': ['gpt-4o', 'gpt-4o-mini', 'gpt-4-turbo', 'gpt-3.5-turbo'],
                'default': 'gpt-4o-mini',
                'descriptions': {
                    'gpt-4o': '🎯 Most capable (expensive)',
                    'gpt-4o-mini': '⚡ Fast and affordable (recommended)',
                    'gpt-4-turbo': '🚀 Fast GPT-4',
                    'gpt-3.5-turbo': '💰 Most cost-effective'
                }
            },
            'claude': {
                'models': ['claude-sonnet-4-20250514', 'claude-opus-4-1-20250805', 'claude-haiku-4-5-20251001'],
                'default': 'claude-sonnet-4-20250514',
                'descriptions': {
                    'claude-sonnet-4-20250514': '🎯 Latest and most capable (recommended)',
                    'claude-opus-4-1-20250805': '💪 Previous flagship',
                    'claude-haiku-4-5-20251001': '⚡ Fast and efficient'
                }
            },
            'grok': {
                'models': ['grok-beta', 'grok-vision-beta'],
                'default': 'grok-beta',
                'descriptions': {
                    'grok-beta': '🧪 Latest text model',
                    'grok-vision-beta': '👁️ With vision capabilities'
                }
            }
        }
        
        # Get model info for selected provider
        provider_models = model_options.get(new_provider, {'models': [], 'default': '', 'descriptions': {}})
        
        # Initialize model preference in session state if not exists
        model_key = f"model_pref_{agent['agent_id']}"
        if model_key not in st.session_state:
            st.session_state[model_key] = provider_models['default']
        
        # Model selection
        if provider_models['models']:
            # Ensure current model is valid for the provider
            current_model = st.session_state[model_key]
            if current_model not in provider_models['models']:
                current_model = provider_models['default']
                st.session_state[model_key] = current_model
            
            model_index = provider_models['models'].index(current_model)
            
            selected_model = st.selectbox(
                "Model",
                options=provider_models['models'],
                index=model_index,
                format_func=lambda x: f"{x} - {provider_models['descriptions'].get(x, '')}",
                key=f"settings_model_select_{agent['agent_id']}",
                help="Select the specific model version to use"
            )
            
            st.session_state[model_key] = selected_model
        else:
            selected_model = provider_models['default']
        
        # Show which API keys are configured
        st.caption(f"📌 Current: **{current_provider.upper()}** → Selected: **{new_provider.upper()}** ({selected_model})")
        
        # Check if selected provider has API key
        if st.session_state.api_keys.get(new_provider):
            st.success(f"✓ {new_provider.upper()} API key is configured")
        else:
            st.warning(f"⚠️ {new_provider.upper()} API key is NOT configured")
        
        new_prompt = st.text_area(
            "System Prompt",
            value=agent['system_prompt'],
            height=200,
            key=f"settings_agent_prompt_{agent['agent_id']}"
        )
        
        # RAG Configuration
        st.markdown("**🧠 RAG Settings**")
        st.caption("Control how the agent uses its vector database memory")
        
        col1, col2 = st.columns(2)
        
        # Initialize RAG settings if not exists
        if f"rag_enabled_{agent['agent_id']}" not in st.session_state:
            st.session_state[f"rag_enabled_{agent['agent_id']}"] = True
        
        if f"rag_threshold_{agent['agent_id']}" not in st.session_state:
            st.session_state[f"rag_threshold_{agent['agent_id']}"] = 0.75
        
        with col1:
            rag_enabled = st.checkbox(
                "Enable RAG",
                value=st.session_state[f"rag_enabled_{agent['agent_id']}"],
                help="When enabled, the system will try to answer from vector database before calling the LLM API",
                key=f"settings_rag_enabled_{agent['agent_id']}"
            )
            st.session_state[f"rag_enabled_{agent['agent_id']}"] = rag_enabled
        
        with col2:
            rag_threshold = st.slider(
                "Similarity Threshold",
                min_value=0.50,
                max_value=0.95,
                value=st.session_state[f"rag_threshold_{agent['agent_id']}"],
                step=0.05,
                help="Minimum similarity score to use cached responses (higher = more strict)",
                key=f"settings_rag_threshold_{agent['agent_id']}"
            )
            st.session_state[f"rag_threshold_{agent['agent_id']}"] = rag_threshold
        
        st.info(f"💡 Current threshold: {rag_threshold:.0%} - {'Strict' if rag_threshold > 0.80 else 'Moderate' if rag_threshold > 0.65 else 'Lenient'}")
        
        st.divider()
        
        if st.button(
            "💾 Update Agent Settings", 
            use_container_width=True,
            key=f"settings_update_btn_{agent['agent_id']}"
        ):
            # Update the agent in database
            success = db.update_agent(
                agent['agent_id'],
                name=new_name,
                system_prompt=new_prompt,
                llm_provider=new_provider
            )
            
            if success:
                st.success(f"✅ Agent updated! Now using **{new_provider.upper()}** ({selected_model})")
                st.rerun()
            else:
                st.error("❌ Failed to update agent")

def render_conversation_list(agent_id: str):
    """Render list of conversations for an agent."""
    conversations = db.get_conversations(agent_id)
    
    st.markdown('<p class="sub-header">Conversations</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button(
            "➕ New Conversation", 
            use_container_width=True,
            key=f"new_conversation_btn_{agent_id}"
        ):
            conv_id = db.create_conversation(agent_id, "New Conversation")
            st.session_state.current_conversation_id = conv_id
            st.rerun()
    
    st.divider()
    
    for conv in conversations:
        col1, col2 = st.columns([3, 1])
        
        with col1:
            is_current = conv['conversation_id'] == st.session_state.current_conversation_id
            button_label = f"{'📍' if is_current else '💬'} {conv['title']}"
            
            if st.button(
                button_label, 
                key=f"select_conv_{conv['conversation_id']}", 
                use_container_width=True
            ):
                st.session_state.current_conversation_id = conv['conversation_id']
                st.rerun()
        
        with col2:
            if st.button("🗑️", key=f"delete_conv_{conv['conversation_id']}"):
                if db.delete_conversation(conv['conversation_id']):
                    if st.session_state.current_conversation_id == conv['conversation_id']:
                        st.session_state.current_conversation_id = None
                    st.success("Conversation deleted")
                    st.rerun()

def render_chat_interface(agent: Dict, conversation_id: str):
    """Render the chat interface."""
    conversation = db.get_conversation(conversation_id)
    messages = db.get_messages(conversation_id)
    
    # Conversation header with provider info
    col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
    
    with col1:
        # Show conversation title and current LLM provider
        provider_emoji = {
            'gemini': '🟣',
            'openai': '🟢', 
            'claude': '🟠',
            'grok': '⚫'
        }
        emoji = provider_emoji.get(agent['llm_provider'], '🔵')
        st.markdown(f'<p class="sub-header">{emoji} {conversation["title"]}</p>', 
                   unsafe_allow_html=True)
        st.caption(f"Using: **{agent['llm_provider'].upper()}**")
    
    with col2:
        if st.button(
            "🔄 Restart", 
            use_container_width=True, 
            key=f"restart_conv_{conversation_id}"
        ):
            db.delete_conversation(conversation_id)
            new_conv_id = db.create_conversation(agent['agent_id'], conversation['title'])
            st.session_state.current_conversation_id = new_conv_id
            st.rerun()
    
    with col3:
        # Export to Markdown
        if messages and st.button(
            "📄 MD", 
            use_container_width=True, 
            key=f"export_md_btn_{conversation_id}"
        ):
            markdown_content = export_to_markdown(
                messages, 
                agent['name'], 
                conversation['title']
            )
            st.download_button(
                label="Download MD",
                data=markdown_content,
                file_name=f"{conversation['title']}.md",
                mime="text/markdown",
                use_container_width=True,
                key=f"download_md_{conversation_id}"
            )
    
    with col4:
        # Export to DOCX
        if messages and st.button(
            "📝 DOC", 
            use_container_width=True, 
            key=f"export_doc_btn_{conversation_id}"
        ):
            docx_content = export_to_docx(
                messages,
                agent['name'],
                conversation['title']
            )
            st.download_button(
                label="Download DOC",
                data=docx_content,
                file_name=f"{conversation['title']}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
                key=f"download_doc_{conversation_id}"
            )
    
    st.divider()
    
    # Display messages
    message_container = st.container()
    with message_container:
        for msg in messages:
            role_class = "message-user" if msg['role'] == 'user' else "message-assistant"
            role_icon = "👤" if msg['role'] == 'user' else "🤖"
            
            # Check if message has RAG tag
            is_rag = msg.get('is_rag', False) or '[RAG]' in msg.get('content', '')
            
            with st.container():
                rag_badge = '<span class="rag-tag">⚡ Replied with RAG</span>' if (is_rag and msg['role'] == 'assistant') else ''
                
                st.markdown(f"""
                <div class="{role_class}">
                    <strong>{role_icon} {msg['role'].title()}</strong>
                    <small class="msg-timestamp" style="float: right;">{format_timestamp(msg['timestamp'])}</small>
                    <br><br>
                    {msg['content']}
                    <br>
                    {rag_badge}
                </div>
                """, unsafe_allow_html=True)
    
    st.divider()
    
    # File upload section
    with st.expander("📎 Attach Files", expanded=False):
        uploaded_file = st.file_uploader(
            "Upload a text file",
            type=['txt', 'md', 'py', 'json', 'csv'],
            key=f"file_uploader_{conversation_id}"
        )
        
        if uploaded_file:
            file_content = process_text_file(uploaded_file)
            st.text_area(
                "File Content Preview", 
                value=file_content[:500], 
                height=100,
                key=f"file_preview_{conversation_id}",
                disabled=True
            )
            
            if st.button(
                "Include in Next Message", 
                key=f"include_file_btn_{conversation_id}"
            ):
                st.session_state.file_content = file_content
                st.success("File content will be included in your next message")

def handle_user_input(agent: Dict, conversation_id: str, user_input: str):
    """Handle user input and generate response."""
    conversation = db.get_conversation(conversation_id)
    messages = db.get_messages(conversation_id)
    
    # Add file content if available
    if hasattr(st.session_state, 'file_content'):
        user_input = f"{user_input}\n\nAttached file content:\n{st.session_state.file_content}"
        delattr(st.session_state, 'file_content')
    
    # Add user message to database
    db.add_message(conversation_id, 'user', user_input)
    
    # Update conversation title if this is the first message
    if len(messages) == 0:
        title = generate_conversation_title(user_input)
        db.update_conversation_title(conversation_id, title)
    
    # Get RAG settings for this agent
    rag_enabled = st.session_state.get(f"rag_enabled_{agent['agent_id']}", True)
    rag_threshold = st.session_state.get(f"rag_threshold_{agent['agent_id']}", 0.75)
    
    # RAG SYSTEM - Try to answer from vector database first
    response_from_memory = None
    similarity_score = 0.0
    used_rag = False
    
    if rag_enabled:
        # Check for exact or near-exact matches in conversation history
        exact_match = vector_store.check_exact_or_near_match(
            user_input, 
            messages, 
            threshold=0.90
        )
        
        if exact_match:
            response_from_memory = exact_match
            similarity_score = 0.95
            used_rag = True
            st.info("💡 Answered from conversation history (no API call needed)")
        else:
            # Try to answer from vector memory
            vector_memories = db.get_vector_memories(conversation_id)
            
            if vector_memories:
                # Try RAG-based response
                rag_response = vector_store.generate_rag_response(
                    user_input,
                    vector_memories,
                    top_k=5,
                    min_similarity=0.6
                )
                
                if rag_response:
                    # Check if we have high confidence
                    similar_memories = vector_store.find_similar_memories(
                        user_input, 
                        vector_memories, 
                        top_k=1
                    )
                    
                    if similar_memories:
                        similarity_score = similar_memories[0][1]
                        
                        # Only use RAG if similarity meets threshold
                        if similarity_score >= rag_threshold:
                            response_from_memory = rag_response
                            used_rag = True
                            st.info(f"💡 Answered from vector database (similarity: {similarity_score:.2%}, no API call needed)")
    
    # If we found a response in memory, use it
    if response_from_memory:
        # Display the response
        with st.container():
            st.markdown(f"""
            <div class="message-assistant">
                <strong>🤖 Assistant</strong> 
                <small class="msg-timestamp" style="float: right;">{datetime.now().strftime('%H:%M:%S')}</small>
                <br><br>
                {response_from_memory}
                <br>
                <span class="rag-tag">⚡ Replied with RAG</span>
            </div>
            """, unsafe_allow_html=True)
               
        # Add assistant message to database with RAG indicator
        response_with_tag = f"{response_from_memory} [RAG]"
        db.add_message(conversation_id, 'assistant', response_with_tag)
        
        assistant_embedding = vector_store.generate_embedding(response_from_memory)
        db.add_vector_memory(conversation_id, assistant_embedding, response_from_memory)
        
        st.rerun()
    
    else:
        # No suitable answer in memory - call LLM API
        llm = get_llm_for_agent(agent)
        
        if llm:
            st.info("🌐 Calling LLM API for new response...")
            
            # Retrieve relevant context from vector memory
            vector_memories = db.get_vector_memories(conversation_id)
            similar_memories = vector_store.find_similar_memories(
                user_input, 
                vector_memories, 
                top_k=3
            )
            context = vector_store.create_context_from_memories(similar_memories)
            
            # Prepare messages for LLM
            conversation_messages = [
                {"role": msg['role'], "content": msg['content']} 
                for msg in messages
            ]
            conversation_messages.append({"role": "user", "content": user_input})
            
            # Add context to system prompt if available
            system_prompt = agent['system_prompt']
            if context:
                system_prompt = f"{system_prompt}\n\n{context}"
            
            # Generate response with streaming
            with st.spinner("Thinking..."):
                response_placeholder = st.empty()
                full_response = ""
                
                try:
                    for chunk in llm.generate_streaming_response(
                        conversation_messages, 
                        system_prompt
                    ):
                        full_response += chunk
                        response_placeholder.markdown(full_response + "▌")
                    
                    response_placeholder.markdown(full_response)
                    
                    # Add assistant message to database
                    db.add_message(conversation_id, 'assistant', full_response)
                    
                    # Add to vector memory
                    user_embedding = vector_store.generate_embedding(user_input)
                    db.add_vector_memory(conversation_id, user_embedding, user_input)
                    
                    assistant_embedding = vector_store.generate_embedding(full_response)
                    db.add_vector_memory(conversation_id, assistant_embedding, full_response)
                    
                    st.rerun()
                
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

def render_welcome_screen():
    """Render welcome screen when no agent is selected."""
    st.markdown('<p class="main-header">Welcome to Multi-Agent AI Management</p>', 
               unsafe_allow_html=True)
    
    # Add personalized greeting
    st.markdown(f"### Hello, **{st.session_state.username}**! 👋")
    
    st.markdown("""
    ### Getting Started
    
    This application allows you to create and manage multiple AI agents with different personalities 
    and capabilities. Each agent can use different LLM providers (Gemini, OpenAI, Claude, Grok).
    
    #### Pre-configured Agents:
    - **Branding Assistant**: Specialized in marketing and brand strategy
    - **Python Programmer**: Expert in coding assistance and debugging
    
    #### Features:
    - 🤖 Create custom AI agents with specific system prompts
    - 💬 Have multiple conversations with each agent
    - 🧠 **RAG System**: Intelligent vector-based memory that answers from cache when possible
    - 💰 **Cost Optimization**: Avoids API calls for repeated or similar questions
    - 📁 Upload text files to provide context
    - 📄 Export conversations to Markdown or Word documents
    - 🔄 Restart conversations or delete them
    - ⚡ **Instant responses** from vector database for known queries
    
    #### RAG (Retrieval-Augmented Generation):
    - Automatically detects when it can answer from memory
    - Three-level response strategy: exact match → RAG → LLM API
    - Configurable similarity thresholds per agent
    - Visual indicators showing response source
    
    #### Quick Start:
    1. Configure your API keys in the sidebar (⚙️ API Configuration)
    2. Select an agent from the sidebar or create a new one
    3. Start a new conversation
    4. Chat with your AI agent!
    
    ---
    
    👈 **Select an agent from the sidebar to begin**
    """)
    
    # Display session info
    with st.expander("ℹ️ Session Information"):
        st.text(f"Username: {st.session_state.username}")
        st.text(f"User ID: {st.session_state.user_id}")
        st.text(f"Session ID: {st.session_state.session_id}")
        
        agents = db.get_agents(st.session_state.user_id)
        st.text(f"Total Agents: {len(agents)}")
        
        # RAG Statistics
        st.divider()
        st.markdown("**RAG Statistics**")
        total_memories = 0
        for agent in agents:
            conversations = db.get_conversations(agent['agent_id'])
            for conv in conversations:
                memories = db.get_vector_memories(conv['conversation_id'])
                total_memories += len(memories)
        
        st.text(f"Total Vector Memories: {total_memories}")
        st.caption("💡 More memories = Better RAG performance")
        
        # Show API key status
        st.divider()
        st.markdown("**API Key Status**")
        for provider, key in st.session_state.api_keys.items():
            if key:
                st.success(f"✓ {provider.upper()}: Configured")
            else:
                st.warning(f"⚠️ {provider.upper()}: Not configured")

def main():
    """Main application function."""
    # Check if user is authenticated
    if not check_authentication():
        # Show login page
        render_login_page(db)
        return
    
    # User is authenticated, proceed with normal app
    # Initialize session state
    init_session_state()
    
    # Render sidebar
    render_sidebar()
    
    # Main content area
    if st.session_state.current_agent_id:
        agent = db.get_agent(st.session_state.current_agent_id)
        
        if agent:
            # Show agent name in header
            st.markdown(f'<p class="main-header">🤖 {agent["name"]}</p>', 
                       unsafe_allow_html=True)
            
            # Agent settings
            render_agent_settings(agent)
            
            st.divider()
            
            # Two-column layout
            col1, col2 = st.columns([1, 4])
            
            with col1:
                # Conversation list
                render_conversation_list(agent['agent_id'])
            
            with col2:
                # Chat interface
                if st.session_state.current_conversation_id:
                    render_chat_interface(agent, st.session_state.current_conversation_id)
                else:
                    st.info("👈 Select a conversation or create a new one to start chatting")
            
            # IMPORTANT: Chat input MUST be at root level (outside columns)
            if st.session_state.current_conversation_id:
                user_input = st.chat_input("Type your message here...")
                
                if user_input:
                    handle_user_input(agent, st.session_state.current_conversation_id, user_input)
        else:
            st.error("Agent not found")
    else:
        # Welcome screen
        render_welcome_screen()

if __name__ == "__main__":
    main()