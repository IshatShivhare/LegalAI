#!/usr/bin/env python3
"""
Main script for Legal Dataset Preparation Pipeline
"""
import os
import sys
import logging
import argparse
from pathlib import Path

# Add components to path
sys.path.append(str(Path(__file__).parent))

from dataset_preparation.config.settings import LOGGING_CONFIG, RAW_DATA_DIR
from dataset_preparation.pipeline.dataset_pipeline import DatasetPipeline
from dataset_preparation.utils.file_utils import get_law_name_from_path

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, LOGGING_CONFIG["level"]),
        format=LOGGING_CONFIG["format"],
        handlers=[
            logging.FileHandler(LOGGING_CONFIG["file"]),
            logging.StreamHandler(sys.stdout)
        ]
    )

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
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # List available laws
    if args.list_laws:
        law_files = get_law_files(args.data_dir)
        if law_files:
            logger.info("Available law files:")
            for law_file in law_files:
                law_name = get_law_name_from_path(law_file)
                logger.info(f"  - {law_name}: {law_file}")
        else:
            logger.warning("No PDF files found in data directory")
        return
    
    # Check status
    if args.status:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        status = pipeline.get_pipeline_status(args.status)
        logger.info(f"Processing status for {args.status}:")
        for step, completed in status.items():
            if step != "law_name":
                logger.info(f"  {step}: {'✅' if completed else '❌'}")
        return
    
    # Get law files
    if args.laws:
        law_files = args.laws
    else:
        law_files = get_law_files(args.data_dir)
    
    if not law_files:
        logger.error("No law files specified or found. Use --laws to specify files or --list-laws to see available files.")
        return
    
    logger.info(f"Processing {len(law_files)} law files:")
    for law_file in law_files:
        law_name = get_law_name_from_path(law_file)
        logger.info(f"  - {law_name}: {law_file}")
    
    # Initialize and run pipeline
    try:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        
        logger.info(f"Starting pipeline from: {args.start_from}")
        if args.reset_db:
            logger.info("Resetting vector database")
        
        result = pipeline.run(
            laws=law_files,
            reset_db=args.reset_db,
            start_from=args.start_from
        )
        
        if result:
            logger.info("✅ Pipeline completed successfully!")
            logger.info(f"Processed {result['pipeline_info']['total_laws_processed']} laws")
            logger.info(f"Extracted {result['pipeline_info']['total_sections']} sections")
        else:
            logger.error("❌ Pipeline failed or no results generated")
            
    except Exception as e:
        logger.error(f"❌ Pipeline error: {e}")
        raise

if __name__ == "__main__":
    main() 