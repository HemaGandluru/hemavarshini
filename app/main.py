"""
HyperRAG - Production-Grade RAG System with ReAct Agent
Main Streamlit Application Entry Point
"""

import streamlit as st
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ui.streamlit_app import StreamlitApp

def main():
    """Main entry point for the Streamlit application."""
    app = StreamlitApp()
    app.run()

if __name__ == "__main__":
    main()
