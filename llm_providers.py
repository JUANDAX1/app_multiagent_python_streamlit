from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Generator
import os

# LLM Provider imports with error handling
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    genai = None
    GENAI_AVAILABLE = False

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OpenAI = None
    OPENAI_AVAILABLE = False

try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    Anthropic = None
    ANTHROPIC_AVAILABLE = False


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def generate_response(self, messages: List[Dict[str, str]], 
                         system_prompt: str = "") -> str:
        """Generate a response from the LLM."""
        pass
    
    @abstractmethod
    def generate_streaming_response(self, messages: List[Dict[str, str]], 
                                   system_prompt: str = "") -> Generator:
        """Generate a streaming response from the LLM."""
        pass


class GeminiProvider(BaseLLMProvider):
    """Google Gemini LLM provider."""
    
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash"):
        if not GENAI_AVAILABLE:
            raise ImportError("google-generativeai package is required. Install: pip install google-generativeai")
        
        try:
            genai.configure(api_key=api_key)
            self.model_name = model
            self.model = genai.GenerativeModel(model)
        except Exception as e:
            raise Exception(f"Failed to initialize Gemini: {str(e)}")
    
    def generate_response(self, messages: List[Dict[str, str]], 
                         system_prompt: str = "") -> str:
        """Generate a response from Gemini."""
        try:
            full_prompt = self._prepare_prompt(messages, system_prompt)
            response = self.model.generate_content(full_prompt)
            return response.text
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def generate_streaming_response(self, messages: List[Dict[str, str]], 
                                   system_prompt: str = "") -> Generator:
        """Generate a streaming response from Gemini."""
        try:
            full_prompt = self._prepare_prompt(messages, system_prompt)
            response = self.model.generate_content(full_prompt, stream=True)
            
            for chunk in response:
                if hasattr(chunk, 'text') and chunk.text:
                    yield chunk.text
        except Exception as e:
            yield f"Error: {str(e)}"
    
    def _prepare_prompt(self, messages: List[Dict[str, str]], 
                       system_prompt: str = "") -> str:
        """Prepare the prompt for Gemini."""
        prompt_parts = []
        
        if system_prompt:
            prompt_parts.append(f"System Instructions: {system_prompt}\n")
        
        for msg in messages:
            role = "User" if msg['role'] == 'user' else "Model"
            prompt_parts.append(f"{role}: {msg['content']}")
        
        return "\n\n".join(prompt_parts)


class OpenAIProvider(BaseLLMProvider):
    """OpenAI LLM provider."""
    
    def __init__(self, api_key: str, model: str = "gpt-4"):
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package is required. Install: pip install openai")
        
        try:
            self.client = OpenAI(
                api_key=api_key,
                timeout=60.0,
                max_retries=2
            )
            self.model = model
        except Exception as e:
            raise Exception(f"Failed to initialize OpenAI: {str(e)}")
    
    def generate_response(self, messages: List[Dict[str, str]], 
                         system_prompt: str = "") -> str:
        """Generate a response from OpenAI."""
        try:
            formatted_messages = self._format_messages(messages, system_prompt)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=formatted_messages,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def generate_streaming_response(self, messages: List[Dict[str, str]], 
                                   system_prompt: str = "") -> Generator:
        """Generate a streaming response from OpenAI."""
        try:
            formatted_messages = self._format_messages(messages, system_prompt)
            
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=formatted_messages,
                temperature=0.7,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"Error: {str(e)}"
    
    def _format_messages(self, messages: List[Dict[str, str]], 
                        system_prompt: str = "") -> List[Dict]:
        """Format messages for OpenAI API."""
        formatted = []
        
        if system_prompt:
            formatted.append({"role": "system", "content": system_prompt})
        
        for msg in messages:
            formatted.append({
                "role": msg['role'],
                "content": msg['content']
            })
        
        return formatted


class ClaudeProvider(BaseLLMProvider):
    """Anthropic Claude LLM provider."""
    
    def __init__(self, api_key: str, model: str = "claude-3-5-sonnet-20241022"):
        if not ANTHROPIC_AVAILABLE:
            raise ImportError("anthropic package is required. Install: pip install anthropic")
        
        try:
            self.client = Anthropic(
                api_key=api_key,
                timeout=60.0,
                max_retries=2
            )
            self.model = model
        except Exception as e:
            raise Exception(f"Failed to initialize Claude: {str(e)}")
    
    def generate_response(self, messages: List[Dict[str, str]], 
                         system_prompt: str = "") -> str:
        """Generate a response from Claude."""
        try:
            formatted_messages = self._format_messages(messages)
            
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system_prompt if system_prompt else "You are a helpful AI assistant.",
                messages=formatted_messages,
                temperature=0.7
            )
            return response.content[0].text
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def generate_streaming_response(self, messages: List[Dict[str, str]], 
                                   system_prompt: str = "") -> Generator:
        """Generate a streaming response from Claude."""
        try:
            formatted_messages = self._format_messages(messages)
            
            with self.client.messages.stream(
                model=self.model,
                max_tokens=4096,
                system=system_prompt if system_prompt else "You are a helpful AI assistant.",
                messages=formatted_messages,
                temperature=0.7
            ) as stream:
                for text in stream.text_stream:
                    yield text
        except Exception as e:
            yield f"Error: {str(e)}"
    
    def _format_messages(self, messages: List[Dict[str, str]]) -> List[Dict]:
        """Format messages for Claude API."""
        return [{"role": msg['role'], "content": msg['content']} for msg in messages]


class GrokProvider(BaseLLMProvider):
    """xAI Grok LLM provider (using OpenAI-compatible API)."""
    
    def __init__(self, api_key: str, model: str = "grok-beta"):
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package is required for Grok. Install: pip install openai")
        
        try:
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://api.x.ai/v1",
                timeout=60.0,
                max_retries=2
            )
            self.model = model
        except Exception as e:
            raise Exception(f"Failed to initialize Grok: {str(e)}")
    
    def generate_response(self, messages: List[Dict[str, str]], 
                         system_prompt: str = "") -> str:
        """Generate a response from Grok."""
        try:
            formatted_messages = self._format_messages(messages, system_prompt)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=formatted_messages,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def generate_streaming_response(self, messages: List[Dict[str, str]], 
                                   system_prompt: str = "") -> Generator:
        """Generate a streaming response from Grok."""
        try:
            formatted_messages = self._format_messages(messages, system_prompt)
            
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=formatted_messages,
                temperature=0.7,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"Error: {str(e)}"
    
    def _format_messages(self, messages: List[Dict[str, str]], 
                        system_prompt: str = "") -> List[Dict]:
        """Format messages for Grok API."""
        formatted = []
        
        if system_prompt:
            formatted.append({"role": "system", "content": system_prompt})
        
        for msg in messages:
            formatted.append({
                "role": msg['role'],
                "content": msg['content']
            })
        
        return formatted


def get_llm_provider(provider_name: str, api_key: str, 
                    model: Optional[str] = None) -> BaseLLMProvider:
    """Factory function to get the appropriate LLM provider."""
    
    # Validate API key
    if not api_key or api_key.strip() == "":
        raise ValueError(f"API key for {provider_name} is empty or invalid")
    
    providers = {
        'gemini': (GeminiProvider, 'gemini-2.5-flash'),
        'openai': (OpenAIProvider, 'gpt-4o-mini'),
        'claude': (ClaudeProvider, 'claude-sonnet-4-20250514'),
        'grok': (GrokProvider, 'grok-3-mini')
    }
    
    provider_name_lower = provider_name.lower()
    
    if provider_name_lower not in providers:
        raise ValueError(f"Unsupported provider: {provider_name}. Supported: {', '.join(providers.keys())}")
    
    provider_class, default_model = providers[provider_name_lower]
    model_to_use = model if model else default_model
    
    try:
        return provider_class(api_key=api_key, model=model_to_use)
    except Exception as e:
        raise Exception(f"Failed to create {provider_name} provider: {str(e)}")