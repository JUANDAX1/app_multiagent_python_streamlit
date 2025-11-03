# auth.py
import streamlit as st
from database import Database

def render_login_page(db: Database):
    """Render login page."""
    st.markdown('<p class="main-header">🔐 Login to Multi-Agent AI</p>', unsafe_allow_html=True)
    
    # Create tabs for login and register
    tab1, tab2 = st.tabs(["Login", "Register"])
    
    with tab1:
        render_login_form(db)
    
    with tab2:
        render_register_form(db)

def render_login_form(db: Database):
    """Render login form."""
    st.markdown('<p class="sub-header">👤 Login to Your Account</p>', unsafe_allow_html=True)
    
    with st.form("login_form"):
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        submit = st.form_submit_button("Login", use_container_width=True)
        
        if submit:
            if not username or not password:
                st.error("Please enter both username and password")
            else:
                user = db.authenticate_user(username, password)
                
                if user:
                    # Set session state
                    st.session_state.authenticated = True
                    st.session_state.user_id = user['user_id']
                    st.session_state.username = user['username']
                    st.session_state.session_id = user['session_id']
                    
                    st.success(f"Welcome back, {username}!")
                    st.rerun()
                else:
                    st.error("Invalid username or password")
    
    st.divider()
    st.info("💡 Don't have an account? Use the **Register** tab above")

def render_register_form(db: Database):
    """Render registration form."""
    st.markdown('<p class="sub-header">✨ Create New Account</p>', unsafe_allow_html=True)
    
    with st.form("register_form"):
        new_username = st.text_input("Username (min 3 characters)", key="register_username")
        new_email = st.text_input("Email (optional)", key="register_email")
        new_password = st.text_input("Password (min 6 characters)", type="password", key="register_password")
        confirm_password = st.text_input("Confirm Password", type="password", key="register_confirm_password")
        
        submit = st.form_submit_button("Create Account", use_container_width=True)
        
        if submit:
            if not new_username or not new_password:
                st.error("Username and password are required")
            elif len(new_username) < 3:
                st.error("Username must be at least 3 characters long")
            elif len(new_password) < 6:
                st.error("Password must be at least 6 characters long")
            elif new_password != confirm_password:
                st.error("Passwords do not match")
            else:
                success, message = db.register_user(new_username, new_password, new_email)
                
                if success:
                    st.success(message)
                    st.info("You can now login with your credentials!")
                else:
                    st.error(message)
    
    st.divider()
    st.info("💡 Already have an account? Use the **Login** tab above")

def check_authentication():
    """Check if user is authenticated."""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    
    return st.session_state.authenticated

def logout():
    """Logout user and clear session."""
    # Clear all session state
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    
    st.session_state.authenticated = False
    st.rerun()