"""
Basic tests for the Legal Dataset Pipeline
"""
import pytest
import os
import tempfile
from pathlib import Path

# Add src to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from dataset_preparation.utils.file_utils import save_json, load_json, save_jsonl, load_jsonl
from vector_db_manager.core.vector_db import VectorDatabase

class TestFileUtils:
    """Test file utility functions"""
    
    def test_save_and_load_json(self):
        """Test JSON save and load functionality"""
        test_data = {"test": "data", "number": 42}
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            # Test save
            result = save_json(test_data, temp_path)
            assert result == True
            
            # Test load
            loaded_data = load_json(temp_path)
            assert loaded_data == test_data
            
        finally:
            os.unlink(temp_path)
    
    def test_save_and_load_jsonl(self):
        """Test JSONL save and load functionality"""
        test_data = [
            {"id": 1, "text": "first"},
            {"id": 2, "text": "second"}
        ]
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            # Test save
            result = save_jsonl(test_data, temp_path)
            assert result == True
            
            # Test load
            loaded_data = load_jsonl(temp_path)
            assert loaded_data == test_data
            
        finally:
            os.unlink(temp_path)

class TestVectorDatabase:
    """Test vector database functionality"""
    
    def test_vector_db_initialization(self):
        """Test vector database initialization"""
        with tempfile.TemporaryDirectory() as temp_dir:
            db = VectorDatabase(persist_directory=temp_dir)
            assert db.collection_name == "law_sections"
            assert db.persist_directory == temp_dir
    
    def test_vector_db_stats(self):
        """Test vector database statistics"""
        with tempfile.TemporaryDirectory() as temp_dir:
            db = VectorDatabase(persist_directory=temp_dir)
            stats = db.get_collection_stats()
            assert "total_documents" in stats
            assert stats["total_documents"] == 0

if __name__ == "__main__":
    pytest.main([__file__]) 