from typing import List, Dict
from datetime import datetime
import io
from docx import Document
from docx.shared import Pt, RGBColor
from PIL import Image
import base64

def export_to_markdown(messages: List[Dict], agent_name: str, 
                      conversation_title: str) -> str:
    """Export conversation to Markdown format."""
    markdown = f"# {conversation_title}\n\n"
    markdown += f"**Agent:** {agent_name}\n\n"
    markdown += f"**Exported:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    markdown += "---\n\n"
    
    for msg in messages:
        role = "**User:**" if msg['role'] == 'user' else "**Assistant:**"
        timestamp = msg.get('timestamp', '')
        if timestamp:
            try:
                dt = datetime.fromisoformat(str(timestamp))
                timestamp_str = dt.strftime('%H:%M:%S')
            except:
                timestamp_str = ''
        else:
            timestamp_str = ''
        
        markdown += f"{role} {timestamp_str}\n\n{msg['content']}\n\n---\n\n"
    
    return markdown


def export_to_docx(messages: List[Dict], agent_name: str, 
                   conversation_title: str) -> io.BytesIO:
    """Export conversation to DOCX format."""
    document = Document()
    
    # Add title
    title = document.add_heading(conversation_title, 0)
    
    # Add metadata
    meta = document.add_paragraph()
    meta.add_run(f"Agent: {agent_name}\n").bold = True
    meta.add_run(f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    document.add_paragraph("_" * 50)
    
    # Add messages
    for msg in messages:
        role = "User" if msg['role'] == 'user' else "Assistant"
        timestamp = msg.get('timestamp', '')
        
        if timestamp:
            try:
                dt = datetime.fromisoformat(str(timestamp))
                timestamp_str = dt.strftime('%H:%M:%S')
            except:
                timestamp_str = ''
        else:
            timestamp_str = ''
        
        # Add role and timestamp
        role_para = document.add_paragraph()
        role_run = role_para.add_run(f"{role}")
        role_run.bold = True
        role_run.font.size = Pt(12)
        
        if msg['role'] == 'user':
            role_run.font.color.rgb = RGBColor(0, 102, 204)
        else:
            role_run.font.color.rgb = RGBColor(0, 153, 76)
        
        if timestamp_str:
            role_para.add_run(f" - {timestamp_str}")
        
        # Add content
        content_para = document.add_paragraph(msg['content'])
        content_para.paragraph_format.left_indent = Pt(20)
        
        # Add separator
        document.add_paragraph("_" * 50)
    
    # Save to BytesIO
    doc_io = io.BytesIO()
    document.save(doc_io)
    doc_io.seek(0)
    
    return doc_io


def process_text_file(uploaded_file) -> str:
    """Process uploaded text file."""
    try:
        content = uploaded_file.read()
        if isinstance(content, bytes):
            content = content.decode('utf-8')
        return content
    except Exception as e:
        return f"Error processing file: {str(e)}"


def process_image_file(uploaded_file) -> str:
    """Process uploaded image file and return base64 encoded string."""
    try:
        image = Image.open(uploaded_file)
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize if too large
        max_size = (1024, 1024)
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        # Convert to base64
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return img_str
    except Exception as e:
        return f"Error processing image: {str(e)}"


def generate_conversation_title(first_message: str, max_length: int = 50) -> str:
    """Generate a conversation title from the first message."""
    if len(first_message) <= max_length:
        return first_message
    return first_message[:max_length] + "..."


def format_timestamp(timestamp) -> str:
    """Format timestamp for display."""
    try:
        if isinstance(timestamp, str):
            dt = datetime.fromisoformat(timestamp)
        else:
            dt = timestamp
        return dt.strftime('%Y-%m-%d %H:%M:%S')
    except:
        return str(timestamp)