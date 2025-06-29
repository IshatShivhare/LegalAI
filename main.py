#!/usr/bin/env python3
"""
Main script for Legal Dataset Preparation Pipeline
"""
import os
import sys
import argparse
from pathlib import Path

# Add components to path
sys.path.append(str(Path(__file__).parent))

from dataset_preparation.config.settings import RAW_DATA_DIR
from dataset_preparation.pipeline.dataset_pipeline import DatasetPipeline
from dataset_preparation.utils.file_utils import get_law_name_from_path

def get_law_files(data_dir: str = None) -> list:
    """Get all PDF law files from the data directory"""
    if data_dir is None:
        data_dir = RAW_DATA_DIR
    
    law_files = []
    if os.path.exists(data_dir):
        for file in os.listdir(data_dir):
            if file.lower().endswith('.pdf'):
                law_files.append(os.path.join(data_dir, file))
    
    return law_files

def main():
    """Main function to run the pipeline"""
    parser = argparse.ArgumentParser(description="Legal Dataset Preparation Pipeline")
    parser.add_argument(
        "--laws", 
        nargs="+", 
        help="Paths to law PDF files to process"
    )
    parser.add_argument(
        "--data-dir", 
        default=None,
        help="Directory containing law PDF files (default: data/raw)"
    )
    parser.add_argument(
        "--start-from", 
        default="extractor",
        choices=["extractor", "qna_generator", "verifier", "paraphraser"],
        help="Start pipeline from specific agent (default: extractor)"
    )
    parser.add_argument(
        "--reset-db", 
        action="store_true",
        help="Reset vector database before processing"
    )
    parser.add_argument(
        "--vector-db-path", 
        default=None,
        help="Path to vector database (default: data/vector_db)"
    )
    parser.add_argument(
        "--list-laws", 
        action="store_true",
        help="List available law files and exit"
    )
    parser.add_argument(
        "--status", 
        help="Check processing status for a specific law"
    )
    parser.add_argument(
        "--update-vector-db", 
        action="store_true",
        help="Update vector database from extractor files"
    )
    parser.add_argument(
        "--reset-vector-db", 
        action="store_true",
        help="Reset vector database before updating (use with --update-vector-db)"
    )
    parser.add_argument(
        "--specific-laws", 
        nargs="+",
        help="Specific laws to update in vector database (use with --update-vector-db)"
    )
    parser.add_argument(
        "--selective-update", 
        action="store_true",
        help="Selectively update specific laws by deleting existing sections first (use with --specific-laws)"
    )
    parser.add_argument(
        "--list-extractor-files", 
        action="store_true",
        help="List available extractor files for vector database updates"
    )
    
    args = parser.parse_args()
    
    # List available laws
    if args.list_laws:
        law_files = get_law_files(args.data_dir)
        if law_files:
            print("Available law files:")
            for law_file in law_files:
                law_name = get_law_name_from_path(law_file)
                print(f"  - {law_name}: {law_file}")
        else:
            print("No PDF files found in data directory")
        return
    
    # List available extractor files
    if args.list_extractor_files:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        extractor_files = pipeline.list_extractor_files()
        if extractor_files:
            print("Available extractor files for vector database updates:")
            for law_name in extractor_files:
                print(f"  - {law_name}")
        else:
            print("No extractor files found")
        return
    
    # Check status
    if args.status:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        status = pipeline.get_pipeline_status(args.status)
        print(f"Processing status for {args.status}:")
        for step, completed in status.items():
            if step != "law_name":
                print(f"  {step}: {'✅' if completed else '❌'}")
        return
    
    # Update vector database
    if args.update_vector_db:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        
        if args.selective_update and args.specific_laws:
            # Selective update - delete existing sections first
            result = pipeline.update_specific_laws_in_vector_db(
                law_names=args.specific_laws,
                reset_db=args.reset_vector_db
            )
        else:
            # Regular update
            result = pipeline.update_vector_database(
                reset_db=args.reset_vector_db,
                specific_laws=args.specific_laws
            )
        
        if "error" in result:
            print(f"❌ Vector database update failed: {result['error']}")
        else:
            print("✅ Vector database update completed successfully!")
        return
    
    # Get law files
    if args.laws:
        law_files = args.laws
    else:
        law_files = get_law_files(args.data_dir)
    
    if not law_files:
        print("No law files specified or found. Use --laws to specify files or --list-laws to see available files.")
        return
    
    print(f"Processing {len(law_files)} law files:")
    for law_file in law_files:
        law_name = get_law_name_from_path(law_file)
        print(f"  - {law_name}: {law_file}")
    
    # Initialize and run pipeline
    try:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        
        print(f"Starting pipeline from: {args.start_from}")
        if args.reset_db:
            print("Resetting vector database")
        
        result = pipeline.run(
            laws=law_files,
            reset_db=args.reset_db,
            start_from=args.start_from
        )
        
        if result:
            print("✅ Pipeline completed successfully!")
            print(f"Processed {result['pipeline_info']['total_laws_processed']} laws")
            print(f"Extracted {result['pipeline_info']['total_sections']} sections")
        else:
            print("❌ Pipeline failed or no results generated")
            
    except Exception as e:
        print(f"❌ Pipeline error: {e}")
        raise

if __name__ == "__main__":
    main() 