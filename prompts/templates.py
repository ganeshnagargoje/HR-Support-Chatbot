"""Prompt templates for HR chatbot.

This module re-exports all prompts from individual files for convenience.
You can import from here or from individual prompt files.
"""

from .reformulation_prompt import reformulation_prompt
from .agent_prompt import agent_prompt

__all__ = ['reformulation_prompt', 'agent_prompt']
